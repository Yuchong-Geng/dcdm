#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from scripts.eval.eval_utils import (
    LABEL_KEYS,
    ensure_bchw,
    load_datamodule,
    load_model_from_config,
    set_deterministic,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze class-wise grouped concept responsibility on a validation split."
    )
    parser.add_argument(
        "--ckpt",
        "--ckpt_path",
        dest="ckpt",
        type=Path,
        required=True,
        help="Path to Lightning checkpoint.",
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to model config YAML.")
    parser.add_argument(
        "--outdir",
        "--output_dir",
        dest="outdir",
        type=Path,
        required=True,
        help="Output directory.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=["val", "test"],
        help="Dataset split.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Optional dataloader num_workers override.",
    )
    parser.add_argument(
        "--num_images",
        type=int,
        default=0,
        help="Optional cap on the number of images to process.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=3,
        help="Number of top concepts to report per class and group.",
    )
    parser.add_argument(
        "--compute_similarity",
        action="store_true",
        help="Compute class-class cosine similarity per group.",
    )
    parser.add_argument(
        "--compute_full_signature",
        action="store_true",
        help="Compute concatenated full-signature analysis across all groups.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    return parser.parse_args()


def extract_images_and_labels(batch):
    images = None
    labels = None
    if isinstance(batch, dict):
        for image_key in ("image", "images", "x", "x_start"):
            if image_key in batch:
                images = batch[image_key]
                break
        for label_key in LABEL_KEYS:
            if label_key in batch:
                labels = batch[label_key]
                break
    elif isinstance(batch, (list, tuple)):
        if len(batch) > 0:
            images = batch[0]
        if len(batch) > 1:
            labels = batch[1]

    if images is None:
        raise KeyError("Batch does not contain images.")

    if not torch.is_tensor(images):
        images = torch.as_tensor(images)
    images = ensure_bchw(images.float())

    if labels is None:
        raise KeyError(f"Batch does not contain labels with keys {LABEL_KEYS}.")
    if not torch.is_tensor(labels):
        labels = torch.as_tensor(labels)

    return images, labels


def get_class_names(dataset):
    for current in (dataset, getattr(dataset, "dataset", None)):
        if current is None:
            continue
        for attr in ("classes", "class_names", "class_name"):
            values = getattr(current, attr, None)
            if values is not None:
                return [str(value) for value in values]

        class_to_idx = getattr(current, "class_to_idx", None)
        if isinstance(class_to_idx, dict):
            items = sorted(class_to_idx.items(), key=lambda item: item[1])
            return [str(name) for name, _ in items]

    return None


def get_class_name(class_id, class_names):
    if class_names is None:
        return ""
    if class_id < 0 or class_id >= len(class_names):
        return ""
    return str(class_names[class_id])


def format_class_label(class_id, class_names):
    class_name = get_class_name(class_id, class_names)
    if class_name:
        return f"{class_id}: {class_name}"
    return str(class_id)


@torch.no_grad()
def compute_grouped_dirichlet_mean(model, images):

    _, concept_params = model.concept_classifier(images)
    group_params = model._reshape_concept_groups(concept_params)
    alpha = model._posterior_alpha(group_params)

    return alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def compute_entropy(probs, dim=-1, eps=1e-12):
    probs = probs.clamp_min(0.0)
    return -(probs * probs.clamp_min(eps).log()).sum(dim=dim)


def flatten_grouped_signature(grouped_responsibility):
    if grouped_responsibility.dim() != 3:
        raise ValueError("Expected grouped_responsibility with shape [N, G, K].")
    return grouped_responsibility.reshape(grouped_responsibility.size(0), -1)


def make_full_dim_names(num_groups, concepts_per_group):
    return [f"g{group_idx}_c{concept_idx}" for group_idx in range(num_groups) for concept_idx in range(concepts_per_group)]


def aggregate_grouped_by_class(grouped_responsibility, labels, class_names, topk):
    if grouped_responsibility.dim() != 3:
        raise ValueError("Expected grouped_responsibility with shape [N, G, K].")
    if labels.dim() != 1:
        raise ValueError("Expected labels with shape [N].")
    if grouped_responsibility.size(0) != labels.size(0):
        raise ValueError("Grouped responsibilities and labels must have matching batch size.")

    class_ids, counts = torch.unique(labels, sorted=True, return_counts=True)
    if class_ids.numel() == 0:
        raise ValueError("No labeled samples were found.")

    concepts_per_group = grouped_responsibility.size(2)
    topk_eval = min(int(topk), concepts_per_group)

    class_means = []
    mean_sample_entropies = []
    aggregate_entropies = []
    effective_counts = []
    top_indices = []
    top_values = []
    class_id_list = []
    class_name_list = []
    class_label_list = []
    sample_count_list = []

    for class_id, count in zip(class_ids.tolist(), counts.tolist()):
        mask = labels == class_id
        class_resp = grouped_responsibility[mask]
        if class_resp.numel() == 0:
            continue

        class_mean = class_resp.mean(dim=0)
        sample_entropy = compute_entropy(class_resp, dim=-1).mean(dim=0)
        aggregate_entropy = compute_entropy(class_mean, dim=-1)
        effective_num_concepts = aggregate_entropy.exp()
        top_value, top_index = torch.topk(class_mean, k=topk_eval, dim=-1)

        class_means.append(class_mean)
        mean_sample_entropies.append(sample_entropy)
        aggregate_entropies.append(aggregate_entropy)
        effective_counts.append(effective_num_concepts)
        top_indices.append(top_index)
        top_values.append(top_value)
        class_id_list.append(int(class_id))
        class_name_list.append(get_class_name(int(class_id), class_names))
        class_label_list.append(format_class_label(int(class_id), class_names))
        sample_count_list.append(int(count))

    return {
        "class_ids": class_id_list,
        "class_names": class_name_list,
        "class_labels": class_label_list,
        "num_samples": torch.as_tensor(sample_count_list, dtype=torch.long),
        "class_means": torch.stack(class_means, dim=0),
        "mean_sample_entropy": torch.stack(mean_sample_entropies, dim=0),
        "aggregate_entropy": torch.stack(aggregate_entropies, dim=0),
        "effective_num_concepts": torch.stack(effective_counts, dim=0),
        "top_indices": torch.stack(top_indices, dim=0),
        "top_values": torch.stack(top_values, dim=0),
        "topk_requested": int(topk),
        "topk_evaluated": int(topk_eval),
    }


def write_csv(path, rows, fieldnames):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def get_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("Matplotlib is required for heatmap generation.") from exc
    return plt


def get_heatmap_limits(values):
    vmin = float(values.min().item())
    vmax = float(values.max().item())
    if abs(vmax - vmin) < 1e-12:
        pad = 1e-6 if abs(vmax) < 1e-6 else 0.05 * abs(vmax)
        vmin -= pad
        vmax += pad
    return vmin, vmax


def save_group_heatmap(out_path, group_scores, class_labels, title):
    plt = get_pyplot()
    num_classes, concepts_per_group = group_scores.shape
    width = max(6.0, 0.8 * concepts_per_group)
    height = max(4.0, 0.35 * num_classes)
    y_fontsize = 9 if num_classes <= 20 else 7 if num_classes <= 50 else 5
    x_fontsize = 10 if concepts_per_group <= 12 else 8
    vmin, vmax = get_heatmap_limits(group_scores)

    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(group_scores.numpy(), aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xlabel("concept within group")
    ax.set_ylabel("semantic class")
    ax.set_title(title)
    ax.set_xticks(range(concepts_per_group))
    ax.set_xticklabels(
        [f"concept_{idx}" for idx in range(concepts_per_group)],
        rotation=45,
        ha="right",
        fontsize=x_fontsize,
    )
    ax.set_yticks(range(num_classes))
    ax.set_yticklabels(class_labels, fontsize=y_fontsize)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def save_similarity_heatmap(out_path, similarity, class_labels, title):
    plt = get_pyplot()
    num_classes = similarity.size(0)
    size = max(6.0, 0.35 * num_classes)
    font_size = 9 if num_classes <= 20 else 7 if num_classes <= 50 else 5
    vmin, vmax = get_heatmap_limits(similarity)

    fig, ax = plt.subplots(figsize=(size, size))
    image = ax.imshow(similarity.numpy(), aspect="equal", cmap="magma", vmin=vmin, vmax=vmax)
    ax.set_xlabel("semantic class")
    ax.set_ylabel("semantic class")
    ax.set_title(title)
    ax.set_xticks(range(num_classes))
    ax.set_xticklabels(class_labels, rotation=90, fontsize=font_size)
    ax.set_yticks(range(num_classes))
    ax.set_yticklabels(class_labels, fontsize=font_size)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def save_group_summary_tables(outdir, group_idx, aggregated):
    class_means = aggregated["class_means"][:, group_idx]
    num_samples = aggregated["num_samples"]
    mean_sample_entropy = aggregated["mean_sample_entropy"][:, group_idx]
    aggregate_entropy = aggregated["aggregate_entropy"][:, group_idx]
    effective_num_concepts = aggregated["effective_num_concepts"][:, group_idx]
    top_indices = aggregated["top_indices"][:, group_idx]
    top_values = aggregated["top_values"][:, group_idx]

    topk_requested = aggregated["topk_requested"]
    topk_evaluated = aggregated["topk_evaluated"]
    concepts_per_group = class_means.size(1)

    responsibility_rows = []
    summary_rows = []
    for row_idx, class_id in enumerate(aggregated["class_ids"]):
        class_name = aggregated["class_names"][row_idx]
        row = {
            "class_id": int(class_id),
            "class_name": class_name,
            "num_samples": int(num_samples[row_idx].item()),
        }
        for concept_idx in range(concepts_per_group):
            row[f"concept_{concept_idx}"] = float(class_means[row_idx, concept_idx].item())
        responsibility_rows.append(row)

        summary = {
            "class_id": int(class_id),
            "class_name": class_name,
            "num_samples": int(num_samples[row_idx].item()),
            "mean_sample_entropy": float(mean_sample_entropy[row_idx].item()),
            "aggregate_entropy": float(aggregate_entropy[row_idx].item()),
            "effective_num_concepts": float(effective_num_concepts[row_idx].item()),
        }
        for top_idx in range(topk_requested):
            key = top_idx + 1
            if top_idx < topk_evaluated:
                summary[f"top{key}_concept"] = int(top_indices[row_idx, top_idx].item())
                summary[f"top{key}_weight"] = float(top_values[row_idx, top_idx].item())
            else:
                summary[f"top{key}_concept"] = ""
                summary[f"top{key}_weight"] = ""
        summary_rows.append(summary)

    responsibility_fields = ["class_id", "class_name", "num_samples"] + [
        f"concept_{idx}" for idx in range(concepts_per_group)
    ]
    summary_fields = [
        "class_id",
        "class_name",
        "num_samples",
        "mean_sample_entropy",
        "aggregate_entropy",
        "effective_num_concepts",
    ]
    for top_idx in range(topk_requested):
        key = top_idx + 1
        summary_fields.append(f"top{key}_concept")
        summary_fields.append(f"top{key}_weight")

    write_csv(
        outdir / f"group_{group_idx}_class_concept_responsibility.csv",
        responsibility_rows,
        responsibility_fields,
    )
    write_csv(
        outdir / f"group_{group_idx}_class_summary.csv",
        summary_rows,
        summary_fields,
    )


def compute_full_signature_similarity(class_full_means):
    normalized = F.normalize(class_full_means, p=2, dim=-1)
    return normalized @ normalized.transpose(0, 1)


def compute_within_class_mse(full_signature, labels, class_ids, class_full_means):
    within_class_mse = []
    for class_idx, class_id in enumerate(class_ids):
        class_mask = labels == int(class_id)
        class_signatures = full_signature[class_mask]
        class_mean = class_full_means[class_idx]
        mse = ((class_signatures - class_mean.unsqueeze(0)) ** 2).mean(dim=-1).mean()
        within_class_mse.append(mse)
    return torch.stack(within_class_mse, dim=0)


def save_full_signature_csv(outdir, aggregated, class_full_means, dim_names):
    rows = []
    for class_idx, class_id in enumerate(aggregated["class_ids"]):
        row = {
            "class_id": int(class_id),
            "class_name": aggregated["class_names"][class_idx],
            "num_samples": int(aggregated["num_samples"][class_idx].item()),
        }
        for dim_idx, dim_name in enumerate(dim_names):
            row[dim_name] = float(class_full_means[class_idx, dim_idx].item())
        rows.append(row)

    fieldnames = ["class_id", "class_name", "num_samples"] + list(dim_names)
    write_csv(outdir / "class_full_concept_signature.csv", rows, fieldnames)


def save_full_signature_heatmap(
    out_path,
    class_full_means,
    class_labels,
    dim_names,
    num_groups,
    concepts_per_group,
    title,
):
    plt = get_pyplot()
    num_classes, full_dim = class_full_means.shape
    width = max(8.0, 0.35 * full_dim)
    height = max(4.0, 0.35 * num_classes)
    y_fontsize = 9 if num_classes <= 20 else 7 if num_classes <= 50 else 5
    x_fontsize = 8 if full_dim <= 20 else 6
    vmin, vmax = get_heatmap_limits(class_full_means)

    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(class_full_means.numpy(), aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xlabel("concatenated concept dimension")
    ax.set_ylabel("semantic class")
    ax.set_title(title)
    ax.set_xticks(range(full_dim))
    ax.set_xticklabels(dim_names, rotation=90, fontsize=x_fontsize)
    ax.set_yticks(range(num_classes))
    ax.set_yticklabels(class_labels, fontsize=y_fontsize)
    for group_idx in range(1, num_groups):
        ax.axvline(group_idx * concepts_per_group - 0.5, color="white", linewidth=0.8, alpha=0.9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def save_class_heatmap(out_path, class_scores, title):
    plt = get_pyplot()
    num_groups, concepts_per_group = class_scores.shape
    width = max(6.0, 0.8 * concepts_per_group)
    height = max(4.0, 1.0 * num_groups)
    vmin, vmax = get_heatmap_limits(class_scores)

    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(class_scores.numpy(), aspect="auto", cmap="viridis", vmin=vmin, vmax=vmax)
    ax.set_xlabel("concept within group")
    ax.set_ylabel("group")
    ax.set_title(title)
    ax.set_xticks(range(concepts_per_group))
    ax.set_xticklabels(
        [f"concept_{idx}" for idx in range(concepts_per_group)],
        rotation=45,
        ha="right",
        fontsize=9,
    )
    ax.set_yticks(range(num_groups))
    ax.set_yticklabels([f"group_{idx}" for idx in range(num_groups)], fontsize=10)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def save_class_reports(outdir, aggregated):
    class_dir = outdir / "per_class"
    class_dir.mkdir(parents=True, exist_ok=True)

    num_groups = aggregated["class_means"].size(1)
    concepts_per_group = aggregated["class_means"].size(2)
    topk_requested = aggregated["topk_requested"]
    topk_evaluated = aggregated["topk_evaluated"]

    responsibility_fields = ["class_id", "class_name", "group", "num_samples"] + [
        f"concept_{idx}" for idx in range(concepts_per_group)
    ]
    summary_fields = [
        "class_id",
        "class_name",
        "group",
        "num_samples",
        "mean_sample_entropy",
        "aggregate_entropy",
        "effective_num_concepts",
    ]
    for top_idx in range(topk_requested):
        key = top_idx + 1
        summary_fields.append(f"top{key}_concept")
        summary_fields.append(f"top{key}_weight")

    for class_idx, class_id in enumerate(aggregated["class_ids"]):
        class_name = aggregated["class_names"][class_idx]
        class_label = aggregated["class_labels"][class_idx]
        class_scores = aggregated["class_means"][class_idx]
        mean_sample_entropy = aggregated["mean_sample_entropy"][class_idx]
        aggregate_entropy = aggregated["aggregate_entropy"][class_idx]
        effective_num_concepts = aggregated["effective_num_concepts"][class_idx]
        top_indices = aggregated["top_indices"][class_idx]
        top_values = aggregated["top_values"][class_idx]
        num_samples = int(aggregated["num_samples"][class_idx].item())

        responsibility_rows = []
        summary_rows = []
        for group_idx in range(num_groups):
            row = {
                "class_id": int(class_id),
                "class_name": class_name,
                "group": int(group_idx),
                "num_samples": num_samples,
            }
            for concept_idx in range(concepts_per_group):
                row[f"concept_{concept_idx}"] = float(class_scores[group_idx, concept_idx].item())
            responsibility_rows.append(row)

            summary = {
                "class_id": int(class_id),
                "class_name": class_name,
                "group": int(group_idx),
                "num_samples": num_samples,
                "mean_sample_entropy": float(mean_sample_entropy[group_idx].item()),
                "aggregate_entropy": float(aggregate_entropy[group_idx].item()),
                "effective_num_concepts": float(effective_num_concepts[group_idx].item()),
            }
            for top_idx in range(topk_requested):
                key = top_idx + 1
                if top_idx < topk_evaluated:
                    summary[f"top{key}_concept"] = int(top_indices[group_idx, top_idx].item())
                    summary[f"top{key}_weight"] = float(top_values[group_idx, top_idx].item())
                else:
                    summary[f"top{key}_concept"] = ""
                    summary[f"top{key}_weight"] = ""
            summary_rows.append(summary)

        class_prefix = f"class_{int(class_id)}"
        write_csv(
            class_dir / f"{class_prefix}_group_concept_responsibility.csv",
            responsibility_rows,
            responsibility_fields,
        )
        write_csv(
            class_dir / f"{class_prefix}_group_summary.csv",
            summary_rows,
            summary_fields,
        )
        save_class_heatmap(
            class_dir / f"{class_prefix}_group_concept_responsibility.png",
            class_scores,
            f"{class_label} grouped concept responsibility",
        )


def compute_group_similarity(class_means):
    group_vectors = class_means.permute(1, 0, 2)
    normalized = F.normalize(group_vectors, p=2, dim=-1)
    return normalized @ normalized.transpose(-1, -2)


def save_group_similarity_csv(outdir, group_idx, similarity, aggregated):
    fieldnames = ["class_id", "class_name"] + [
        f"class_{class_id}" for class_id in aggregated["class_ids"]
    ]
    rows = []
    for row_idx, class_id in enumerate(aggregated["class_ids"]):
        row = {
            "class_id": int(class_id),
            "class_name": aggregated["class_names"][row_idx],
        }
        for col_idx, target_id in enumerate(aggregated["class_ids"]):
            row[f"class_{target_id}"] = float(similarity[row_idx, col_idx].item())
        rows.append(row)
    write_csv(outdir / f"group_{group_idx}_class_similarity.csv", rows, fieldnames)


def save_full_signature_similarity_csv(outdir, similarity, aggregated):
    fieldnames = ["class_id", "class_name"] + [
        f"class_{class_id}" for class_id in aggregated["class_ids"]
    ]
    rows = []
    for row_idx, class_id in enumerate(aggregated["class_ids"]):
        row = {
            "class_id": int(class_id),
            "class_name": aggregated["class_names"][row_idx],
        }
        for col_idx, target_id in enumerate(aggregated["class_ids"]):
            row[f"class_{target_id}"] = float(similarity[row_idx, col_idx].item())
        rows.append(row)
    write_csv(outdir / "class_full_signature_similarity.csv", rows, fieldnames)


def save_full_signature_summary_csv(
    outdir,
    aggregated,
    within_class_mse,
    nearest_class_indices,
    nearest_class_similarity,
    class_full_means,
    dim_names,
    topk=5,
):
    topk_eval = min(int(topk), class_full_means.size(1))
    top_values, top_indices = torch.topk(class_full_means, k=topk_eval, dim=-1)

    rows = []
    for class_idx, class_id in enumerate(aggregated["class_ids"]):
        nearest_idx = int(nearest_class_indices[class_idx].item()) if nearest_class_indices[class_idx].item() >= 0 else -1
        row = {
            "class_id": int(class_id),
            "class_name": aggregated["class_names"][class_idx],
            "num_samples": int(aggregated["num_samples"][class_idx].item()),
            "within_class_mse": float(within_class_mse[class_idx].item()),
            "nearest_class_id": int(aggregated["class_ids"][nearest_idx]) if nearest_idx >= 0 else "",
            "nearest_class_name": aggregated["class_names"][nearest_idx] if nearest_idx >= 0 else "",
            "nearest_class_cosine_similarity": float(nearest_class_similarity[class_idx].item()) if nearest_idx >= 0 else "",
        }
        for top_idx in range(int(topk)):
            key = top_idx + 1
            if top_idx < topk_eval:
                row[f"top{key}_dim"] = dim_names[int(top_indices[class_idx, top_idx].item())]
                row[f"top{key}_weight"] = float(top_values[class_idx, top_idx].item())
            else:
                row[f"top{key}_dim"] = ""
                row[f"top{key}_weight"] = ""
        rows.append(row)

    fieldnames = [
        "class_id",
        "class_name",
        "num_samples",
        "within_class_mse",
        "nearest_class_id",
        "nearest_class_name",
        "nearest_class_cosine_similarity",
    ]
    for top_idx in range(int(topk)):
        key = top_idx + 1
        fieldnames.append(f"top{key}_dim")
        fieldnames.append(f"top{key}_weight")
    write_csv(outdir / "class_full_signature_summary.csv", rows, fieldnames)


def build_summary(args, aggregated, num_samples, num_groups, concepts_per_group):
    mean_sample_entropy = aggregated["mean_sample_entropy"]
    effective_num_concepts = aggregated["effective_num_concepts"]
    aggregate_entropy = aggregated["aggregate_entropy"]

    return {
        "ckpt": str(args.ckpt),
        "config": str(args.config),
        "split": args.split,
        "outdir": str(args.outdir),
        "num_samples": int(num_samples),
        "num_classes": int(len(aggregated["class_ids"])),
        "num_groups": int(num_groups),
        "concepts_per_group": int(concepts_per_group),
        "topk": int(args.topk),
        "compute_similarity": bool(args.compute_similarity),
        "compute_full_signature": bool(args.compute_full_signature),
        "average_mean_sample_entropy": float(mean_sample_entropy.mean().item()),
        "average_aggregate_entropy": float(aggregate_entropy.mean().item()),
        "average_effective_num_concepts": float(effective_num_concepts.mean().item()),
        "class_ids": [int(class_id) for class_id in aggregated["class_ids"]],
        "class_names": list(aggregated["class_names"]),
    }


@torch.no_grad()
def run_eval(args):
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_model_from_config(args.config, args.ckpt, device)
    dataset, dataloader = load_datamodule(args.config, args.split, num_workers=args.num_workers)
    class_names = get_class_names(dataset)

    grouped_batches = []
    label_batches = []
    seen_images = 0
    max_images = args.num_images if args.num_images and args.num_images > 0 else None

    for batch in tqdm(dataloader, desc=f"Evaluating {args.split}", leave=False):
        images, labels = extract_images_and_labels(batch)
        labels = labels.detach().cpu().reshape(-1).to(torch.long)
        if labels.numel() != images.size(0):
            raise ValueError("Expected one class id per sample.")

        if max_images is not None:
            remaining = max_images - seen_images
            if remaining <= 0:
                break
            if images.size(0) > remaining:
                images = images[:remaining]
                labels = labels[:remaining]

        images = images.to(device)
        grouped_mean = compute_grouped_dirichlet_mean(model, images).detach().cpu()
        grouped_batches.append(grouped_mean)
        label_batches.append(labels.cpu())
        seen_images += images.size(0)

    if not grouped_batches:
        raise RuntimeError("No samples were processed.")

    grouped_responsibility = torch.cat(grouped_batches, dim=0)
    labels = torch.cat(label_batches, dim=0)
    num_samples, num_groups, concepts_per_group = grouped_responsibility.shape

    raw_payload = {
        "grouped_responsibility": grouped_responsibility,
        "labels": labels,
        "class_names": class_names,
        "split": args.split,
        "ckpt": str(args.ckpt),
        "config": str(args.config),
    }
    torch.save(raw_payload, args.outdir / "raw_grouped_responsibility.pt")

    aggregated = aggregate_grouped_by_class(grouped_responsibility, labels, class_names, args.topk)

    for group_idx in range(num_groups):
        save_group_summary_tables(args.outdir, group_idx, aggregated)
        save_group_heatmap(
            args.outdir / f"group_{group_idx}_class_concept_responsibility.png",
            aggregated["class_means"][:, group_idx],
            aggregated["class_labels"],
            f"Group {group_idx} class concept responsibility",
        )

    save_class_reports(args.outdir, aggregated)

    if args.compute_similarity:
        similarity = compute_group_similarity(aggregated["class_means"])
        for group_idx in range(num_groups):
            save_group_similarity_csv(args.outdir, group_idx, similarity[group_idx], aggregated)
            save_similarity_heatmap(
                args.outdir / f"group_{group_idx}_class_similarity.png",
                similarity[group_idx],
                aggregated["class_labels"],
                f"Group {group_idx} class similarity",
            )

    summary = build_summary(args, aggregated, num_samples, num_groups, concepts_per_group)
    if args.compute_full_signature:
        full_signature = flatten_grouped_signature(grouped_responsibility)
        class_full_means = flatten_grouped_signature(aggregated["class_means"])
        dim_names = make_full_dim_names(num_groups, concepts_per_group)
        full_similarity = compute_full_signature_similarity(class_full_means)
        within_class_mse = compute_within_class_mse(
            full_signature,
            labels,
            aggregated["class_ids"],
            class_full_means,
        )
        masked_similarity = full_similarity.clone()
        masked_similarity.fill_diagonal_(-float("inf"))
        nearest_class_similarity, nearest_class_indices = masked_similarity.max(dim=-1)

        save_full_signature_csv(args.outdir, aggregated, class_full_means, dim_names)
        save_full_signature_heatmap(
            args.outdir / "class_full_concept_signature.png",
            class_full_means,
            aggregated["class_labels"],
            dim_names,
            num_groups,
            concepts_per_group,
            "Class full concept signature",
        )
        save_full_signature_similarity_csv(args.outdir, full_similarity, aggregated)
        save_similarity_heatmap(
            args.outdir / "class_full_signature_similarity.png",
            full_similarity,
            aggregated["class_labels"],
            "Class full-signature similarity",
        )
        save_full_signature_summary_csv(
            args.outdir,
            aggregated,
            within_class_mse,
            nearest_class_indices,
            nearest_class_similarity,
            class_full_means,
            dim_names,
            topk=5,
        )

        valid_nearest = nearest_class_similarity[torch.isfinite(nearest_class_similarity)]
        summary["full_signature_dim"] = int(class_full_means.size(1))
        summary["average_within_class_mse"] = float(within_class_mse.mean().item())
        summary["average_nearest_class_cosine_similarity"] = (
            float(valid_nearest.mean().item()) if valid_nearest.numel() > 0 else 0.0
        )

    with open(args.outdir / "grouped_concept_responsibility_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Processed {summary['num_samples']} samples from split={args.split}.")
    print(
        f"Found {summary['num_classes']} classes | groups={summary['num_groups']} | "
        f"concepts_per_group={summary['concepts_per_group']}"
    )
    print(f"Average mean-sample entropy: {summary['average_mean_sample_entropy']:.4f}")
    print(f"Average effective number of concepts: {summary['average_effective_num_concepts']:.4f}")
    if args.compute_full_signature:
        print(f"Average within-class full-signature MSE: {summary['average_within_class_mse']:.6f}")
        print(
            "Average nearest-class full-signature cosine similarity: "
            f"{summary['average_nearest_class_cosine_similarity']:.4f}"
        )
    print(f"Saved results to {args.outdir}")

    return summary


def main():
    args = parse_args()
    if args.topk <= 0:
        raise ValueError("topk must be > 0.")
    args.outdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)
    run_eval(args)


if __name__ == "__main__":
    main()
