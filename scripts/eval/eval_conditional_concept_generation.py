#!/usr/bin/env python3
import argparse
import csv
import json
import math
from pathlib import Path

import torch
from torchvision.utils import make_grid, save_image

from scripts.eval.eval_utils import (
    build_concept_activation_matrix,
    build_generation_conditioning,
    compute_concept_correlation_matrix,
    get_code_cache_posterior_mean,
    get_default_code_cache_path,
    make_flat_concept_labels,
    make_prefixed_artifact_path,
    load_or_build_concept_prediction_cache,
    parse_indices_arg,
    sample_codes_from_retrieval,
    save_retrieval_artifacts,
    save_matrix_csv,
    select_top_codes_from_retrieval,
    generate_from_concept_code,
    generate_from_concept_logits,
    get_model_device,
    load_datamodule,
    load_model_from_config,
    set_deterministic,
    unflatten_concept_index,
    validate_indices,
)

DEFAULT_NUM_REPRESENTATIVE_SAMPLES = 3
DEFAULT_TOPK_GALLERY_SIZE = 10
GLOBAL_CLUSTERING_LINKAGE = "average"
CLIP_NEGATIVE_CORRELATIONS_FOR_DISTANCE = True
HEATMAP_ANNOTATION_THRESHOLD = 16


def parse_args():
    parser = argparse.ArgumentParser(
        description="Conditional concept-code generation from cached split logits."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to model config YAML.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to Lightning checkpoint.")
    parser.add_argument(
        "--outdir",
        "--output_dir",
        dest="outdir",
        type=Path,
        required=True,
        help="Output directory.",
    )
    parser.add_argument(
        "--num_samples_per_concept",
        type=int,
        default=64,
        help="Number of samples to generate per target concept.",
    )
    parser.add_argument(
        "--num_top_source_distributions_per_concept",
        type=int,
        default=32,
        help=(
            "Number of highest-ranked retrieved source distributions to reuse for the main concept samples "
            "when retrieval_mode=topk. If num_samples_per_concept exceeds this value, the highest-ranked "
            "distributions receive the extra repeats first."
        ),
    )
    parser.add_argument(
        "--num_representative_samples",
        type=int,
        default=DEFAULT_NUM_REPRESENTATIVE_SAMPLES,
        help="Number of generated samples to save per concept for summary visualizations.",
    )
    parser.add_argument(
        "--topk_gallery_size",
        type=int,
        default=DEFAULT_TOPK_GALLERY_SIZE,
        help="Number of top retrieved concept codes to render per concept row gallery.",
    )
    parser.add_argument(
        "--topk_gallery_rank_start",
        type=int,
        default=0,
        help="Number of highest-ranked retrieved concept codes to skip before rendering the gallery.",
    )
    parser.add_argument(
        "--num_generated_samples_per_topk_code",
        type=int,
        default=1,
        help="Number of generated samples to produce per selected top-k code.",
    )
    parser.add_argument(
        "--skip_global_artifacts",
        action="store_true",
        help="Skip global clustering artifacts that require generated samples for every concept.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for generation and train-code caching.",
    )
    parser.add_argument(
        "--max_code_cache_batches",
        type=int,
        default=None,
        help="Optional cap on batches used to build the code cache.",
    )
    parser.add_argument(
        "--code_cache_path",
        type=Path,
        default=None,
        help="Optional path to save/load the cached split code logits.",
    )
    parser.add_argument(
        "--force_recompute_code_cache",
        action="store_true",
        help="Recompute the train soft-code cache even if one already exists.",
    )
    parser.add_argument(
        "--retrieval_mode",
        type=str,
        default="topk",
        choices=["topk", "softmax"],
        help="How to sample retrieved train codes for each target concept.",
    )
    parser.add_argument(
        "--topk_retrieval_size",
        type=int,
        default=512,
        help="Top-k candidate pool size used when retrieval_mode=topk.",
    )
    parser.add_argument(
        "--retrieval_temperature",
        type=float,
        default=10.0,
        help="Concentration multiplier used when retrieval_mode=softmax.",
    )
    parser.add_argument(
        "--boost_target_lambda",
        type=float,
        default=0.0,
        help="Interpolation weight toward one-hot on the target group only.",
    )
    parser.add_argument(
        "--use_argmax_group_filter",
        action="store_true",
        help="Restrict retrieval candidates to train codes whose target-group argmax matches the target concept.",
    )
    parser.add_argument(
        "--target_group_indices",
        type=str,
        default=None,
        help="Comma-separated target group indices. Defaults to all groups.",
    )
    parser.add_argument(
        "--target_concept_indices",
        type=str,
        default=None,
        help="Comma-separated target concept indices. Defaults to all concepts.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Optional dataloader num_workers override.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val"],
        help="Dataset split used for code caching, retrieval, and generation.",
    )
    parser.add_argument(
        "--use_ddim",
        action="store_true",
        help="Use DDIM sampling instead of the default DDPM schedule.",
    )
    parser.add_argument(
        "--num_ddim_steps",
        type=int,
        default=50,
        help="Number of DDIM steps to use when --use_ddim is enabled.",
    )
    parser.add_argument(
        "--ddim_eta",
        type=float,
        default=0.0,
        help="DDIM eta. Use 0.0 for deterministic sampling.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    return parser.parse_args()


def make_concept_output_prefix(group_idx, concept_idx):
    return f"group_{group_idx}_concept_{concept_idx}"


def get_concept_artifact_path(outdir, group_idx, concept_idx, artifact_group, filename):
    return make_prefixed_artifact_path(
        outdir,
        artifact_group,
        make_concept_output_prefix(group_idx, concept_idx),
        filename,
    )


def get_global_artifact_path(outdir, artifact_group, filename):
    path = outdir / str(artifact_group) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def compute_concept_distance_matrix(correlation_matrix, clip_negative=True):
    if correlation_matrix.dim() != 2 or correlation_matrix.size(0) != correlation_matrix.size(1):
        raise ValueError("Expected a square correlation_matrix.")

    correlation_matrix = correlation_matrix.float()
    similarity = 0.5 * (correlation_matrix + correlation_matrix.t())
    similarity = similarity.clamp(-1.0, 1.0)
    if clip_negative:
        similarity = similarity.clamp_min(0.0)

    distance_matrix = (1.0 - similarity).clamp_min(0.0)
    diag_indices = torch.arange(distance_matrix.size(0), device=distance_matrix.device)
    distance_matrix[diag_indices, diag_indices] = 0.0
    return distance_matrix.cpu()


def compute_signed_correlation_metric_distance_matrix(correlation_matrix):
    if correlation_matrix.dim() != 2 or correlation_matrix.size(0) != correlation_matrix.size(1):
        raise ValueError("Expected a square correlation_matrix.")

    correlation_matrix = correlation_matrix.float().clamp(-1.0, 1.0)
    distance_matrix = torch.sqrt(torch.clamp_min(2.0 * (1.0 - correlation_matrix), 0.0))
    diag_indices = torch.arange(distance_matrix.size(0), device=distance_matrix.device)
    distance_matrix[diag_indices, diag_indices] = 0.0
    return distance_matrix.cpu()


def compute_target_concept_correlation_matrix(soft_codes, target_group_idx, target_concept_idx):
    target = soft_codes[:, target_group_idx, target_concept_idx]
    target_centered = target - target.mean()
    flat_codes = soft_codes.reshape(soft_codes.size(0), -1)
    flat_centered = flat_codes - flat_codes.mean(dim=0, keepdim=True)

    numerator = (target_centered.unsqueeze(1) * flat_centered).sum(dim=0)
    denom_target = torch.sqrt((target_centered ** 2).sum())
    denom_flat = torch.sqrt((flat_centered ** 2).sum(dim=0))
    denom = denom_target * denom_flat

    corr_flat = torch.zeros_like(numerator)
    valid = denom > 1e-12
    corr_flat[valid] = numerator[valid] / denom[valid]
    return corr_flat.view(soft_codes.size(1), soft_codes.size(2))


def get_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("Matplotlib is required for plot generation.") from exc
    return plt


def get_scipy_cluster_tools():
    try:
        from scipy.cluster.hierarchy import dendrogram, linkage
        from scipy.spatial.distance import squareform
    except Exception as exc:
        raise RuntimeError("SciPy is required for concept clustering.") from exc
    return linkage, dendrogram, squareform


def save_correlation_heatmap(out_path, correlation_matrix, target_group_idx, target_concept_idx):
    plt = get_pyplot()
    import matplotlib.patches as patches

    num_groups, concepts_per_group = correlation_matrix.shape
    width = max(6.0, 1.2 * concepts_per_group)
    height = max(4.0, 1.0 * num_groups)

    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(correlation_matrix.numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_xlabel("concept index within group")
    ax.set_ylabel("group index")
    ax.set_title(f"Correlation with target (group={target_group_idx}, concept={target_concept_idx})")
    ax.set_xticks(range(concepts_per_group))
    ax.set_yticks(range(num_groups))
    ax.set_xticklabels([f"concept_{idx}" for idx in range(concepts_per_group)])
    ax.set_yticklabels([f"group_{idx}" for idx in range(num_groups)])

    for group_idx in range(num_groups):
        for concept_idx in range(concepts_per_group):
            ax.text(
                concept_idx,
                group_idx,
                f"{correlation_matrix[group_idx, concept_idx].item():.2f}",
                ha="center",
                va="center",
                fontsize=9,
                color="black",
            )

    ax.add_patch(
        patches.Rectangle(
            (target_concept_idx - 0.5, target_group_idx - 0.5),
            1.0,
            1.0,
            fill=False,
            edgecolor="red",
            linewidth=2.0,
        )
    )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def save_square_matrix_csv(path, matrix, labels, row_name="concept"):
    matrix = matrix.detach().cpu()
    if matrix.dim() != 2 or matrix.size(0) != matrix.size(1):
        raise ValueError("Expected a square matrix.")
    if len(labels) != matrix.size(0):
        raise ValueError("Label count must match square matrix size.")

    fieldnames = [row_name] + list(labels)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row_idx, label in enumerate(labels):
            row = {row_name: label}
            for col_idx, col_label in enumerate(labels):
                row[col_label] = float(matrix[row_idx, col_idx].item())
            writer.writerow(row)


def save_mean_target_activation_heatmap(out_path, mean_codes):
    plt = get_pyplot()
    num_groups, concepts_per_group = mean_codes.shape
    width = max(6.0, 1.2 * concepts_per_group)
    height = max(4.0, 1.0 * num_groups)
    vmin = float(mean_codes.min().item())
    vmax = float(mean_codes.max().item())
    if abs(vmax - vmin) < 1e-12:
        vmax = vmin + 1e-6

    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(mean_codes.numpy(), cmap="viridis", vmin=vmin, vmax=vmax, aspect="auto")
    ax.set_xlabel("concept index within group")
    ax.set_ylabel("group index")
    ax.set_title("Mean target activation by group and concept")
    ax.set_xticks(range(concepts_per_group))
    ax.set_yticks(range(num_groups))
    ax.set_xticklabels([f"concept_{idx}" for idx in range(concepts_per_group)])
    ax.set_yticklabels([f"group_{idx}" for idx in range(num_groups)])
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def run_concept_agglomerative_clustering(distance_matrix, linkage="average"):
    linkage_fn, _, squareform_fn = get_scipy_cluster_tools()
    if distance_matrix.dim() != 2 or distance_matrix.size(0) != distance_matrix.size(1):
        raise ValueError("Expected a square distance_matrix.")
    if distance_matrix.size(0) < 2:
        raise ValueError("Need at least two concepts for agglomerative clustering.")

    distance_array = distance_matrix.detach().cpu().numpy().astype("float64", copy=True)
    distance_array = 0.5 * (distance_array + distance_array.T)
    distance_array[range(distance_array.shape[0]), range(distance_array.shape[0])] = 0.0
    condensed_distance = squareform_fn(distance_array, checks=False)
    return linkage_fn(condensed_distance, method=linkage)


def make_representative_overview_image(representative_samples, num_representatives):
    if representative_samples.dim() != 4:
        raise ValueError("Expected representative_samples with shape [B, C, H, W].")
    if representative_samples.size(0) == 0:
        raise ValueError("Expected at least one representative sample.")

    samples = representative_samples[:num_representatives].detach().cpu().float().clamp(0.0, 1.0)
    if samples.size(0) <= 3:
        images_per_row = samples.size(0)
    else:
        images_per_row = min(3, int(math.ceil(math.sqrt(samples.size(0)))))
    overview = make_grid(samples, nrow=images_per_row, padding=2, pad_value=1.0)
    return tensor_to_display_image(overview)


def get_dendrogram_y_limits(linkage_matrix):
    merge_distances = torch.as_tensor(linkage_matrix[:, 2], dtype=torch.float32)
    min_distance = float(merge_distances.min().item())
    max_distance = float(merge_distances.max().item())
    span = max(max_distance - min_distance, 1e-6)
    padding = 0.15 * span
    lower = max(0.0, min_distance - padding)
    upper = max_distance + padding
    return lower, upper


def save_concept_dendrogram(
    out_path,
    linkage_matrix,
    concept_labels,
    outdir,
    concepts_per_group,
    num_representatives,
):
    plt = get_pyplot()
    _, dendrogram_fn, _ = get_scipy_cluster_tools()
    from matplotlib.offsetbox import AnnotationBbox, OffsetImage

    num_concepts = len(concept_labels)
    width = max(14.0, 1.35 * num_concepts)
    fig, (ax_tree, ax_strip) = plt.subplots(
        2,
        1,
        figsize=(width, 9.0),
        sharex=True,
        gridspec_kw={"height_ratios": [5.4, 2.0], "hspace": 0.04},
    )
    dendrogram_info = dendrogram_fn(linkage_matrix, labels=concept_labels, ax=ax_tree, leaf_rotation=90)
    tree_ymin, tree_ymax = get_dendrogram_y_limits(linkage_matrix)
    ax_tree.set_ylim(tree_ymin, tree_ymax)
    ax_tree.set_title("Agglomerative clustering of learned concepts")
    ax_tree.set_ylabel("Distance")
    ax_tree.tick_params(axis="x", labelbottom=False)

    leaf_labels = dendrogram_info["ivl"]
    leaf_positions = ax_tree.get_xticks()
    if len(leaf_positions) != len(leaf_labels):
        raise RuntimeError("Unexpected dendrogram tick layout while placing representative images.")

    ax_strip.set_xlim(ax_tree.get_xlim())
    ax_strip.set_ylim(0.0, 1.0)
    ax_strip.set_yticks([])
    ax_strip.set_xticks(leaf_positions)
    ax_strip.set_xticklabels(leaf_labels, rotation=90)
    ax_strip.set_xlabel("Concept")
    ax_strip.tick_params(axis="x", length=0, pad=6)
    ax_strip.patch.set_alpha(0.0)
    for spine in ax_strip.spines.values():
        spine.set_visible(False)

    label_to_flat_idx = {label: idx for idx, label in enumerate(concept_labels)}
    thumbnail_zoom = max(0.25, min(0.9, 14.0 / float(max(num_concepts, 1))))
    for x_pos, leaf_label in zip(leaf_positions, leaf_labels):
        flat_idx = label_to_flat_idx[leaf_label]
        group_idx, concept_idx = unflatten_concept_index(flat_idx, concepts_per_group)
        representative_samples = load_representative_samples(outdir, group_idx, concept_idx)
        overview_image, imshow_kwargs = make_representative_overview_image(
            representative_samples,
            num_representatives,
        )
        image_box = OffsetImage(
            overview_image,
            zoom=thumbnail_zoom,
            interpolation="nearest",
            resample=True,
            **imshow_kwargs,
        )
        annotation = AnnotationBbox(
            image_box,
            (x_pos, 0.72),
            xycoords=ax_strip.get_xaxis_transform(),
            box_alignment=(0.5, 0.5),
            frameon=False,
            pad=0.0,
        )
        ax_strip.add_artist(annotation)

    fig.subplots_adjust(left=0.05, right=0.995, top=0.92, bottom=0.18, hspace=0.04)
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def save_reordered_concept_heatmap(out_path, correlation_matrix, ordered_indices, concept_labels):
    plt = get_pyplot()

    ordered_labels = [concept_labels[idx] for idx in ordered_indices]
    reordered_matrix = correlation_matrix.detach().cpu()[ordered_indices][:, ordered_indices]

    width = max(8.0, 0.55 * len(ordered_labels))
    height = max(6.0, 0.55 * len(ordered_labels))
    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(reordered_matrix.numpy(), cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
    ax.set_title("Reordered concept correlation matrix")
    ax.set_xticks(range(len(ordered_labels)))
    ax.set_yticks(range(len(ordered_labels)))
    ax.set_xticklabels(ordered_labels, rotation=90)
    ax.set_yticklabels(ordered_labels)

    if len(ordered_labels) <= HEATMAP_ANNOTATION_THRESHOLD:
        for row_idx in range(len(ordered_labels)):
            for col_idx in range(len(ordered_labels)):
                ax.text(
                    col_idx,
                    row_idx,
                    f"{reordered_matrix[row_idx, col_idx].item():.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="black",
                )

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def load_representative_samples(outdir, group_idx, concept_idx):
    return load_saved_concept_samples(
        outdir,
        group_idx,
        concept_idx,
        "topk_gallery_samples.pt",
        "top-k gallery samples",
    )


def load_saved_concept_samples(outdir, group_idx, concept_idx, filename, description):
    sample_path = get_concept_artifact_path(
        outdir,
        group_idx,
        concept_idx,
        "tensors",
        filename,
    )
    if not sample_path.exists():
        raise FileNotFoundError(
            f"Missing {description} for group={group_idx}, concept={concept_idx} "
            f"at {sample_path}."
        )

    samples = torch.load(sample_path, map_location="cpu")
    if not torch.is_tensor(samples):
        raise ValueError(f"{description.capitalize()} at {sample_path} must be a tensor.")
    if samples.dim() != 4:
        raise ValueError(f"{description.capitalize()} at {sample_path} must have shape [B, C, H, W].")
    return samples


def tensor_to_display_image(image):
    if image.dim() != 3:
        raise ValueError("Expected an image tensor with shape [C, H, W].")
    image = image.detach().cpu().float().clamp(0.0, 1.0)
    if image.size(0) == 1:
        return image.squeeze(0).numpy(), {"cmap": "gray", "vmin": 0.0, "vmax": 1.0}
    if image.size(0) == 3:
        return image.permute(1, 2, 0).numpy(), {}
    raise ValueError(f"Unsupported representative image channel count: {image.size(0)}")


def save_clustered_concept_gallery(
    out_path,
    ordered_indices,
    outdir,
    concepts_per_group,
    concept_labels,
    num_representatives,
):
    plt = get_pyplot()

    num_concepts = len(ordered_indices)
    if num_concepts == 0:
        raise ValueError("ordered_indices must contain at least one concept.")

    width = max(8.0, 2.2 * (num_representatives + 1))
    height = max(4.0, 1.8 * num_concepts)
    fig, axes = plt.subplots(
        num_concepts,
        num_representatives + 1,
        figsize=(width, height),
        squeeze=False,
        gridspec_kw={"width_ratios": [1.4] + [1.0] * num_representatives},
    )

    axes[0, 0].set_title("Concept")
    for rep_idx in range(num_representatives):
        axes[0, rep_idx + 1].set_title(f"Sample {rep_idx + 1}")

    for row_idx, flat_idx in enumerate(ordered_indices):
        group_idx, concept_idx = unflatten_concept_index(flat_idx, concepts_per_group)
        representative_samples = load_representative_samples(outdir, group_idx, concept_idx)

        label_ax = axes[row_idx, 0]
        label_ax.axis("off")
        label_ax.text(0.98, 0.5, concept_labels[flat_idx], ha="right", va="center", fontsize=10)

        for rep_idx in range(num_representatives):
            image_ax = axes[row_idx, rep_idx + 1]
            image_ax.axis("off")
            if rep_idx >= representative_samples.size(0):
                continue
            image, imshow_kwargs = tensor_to_display_image(representative_samples[rep_idx])
            image_ax.imshow(image, **imshow_kwargs)

    fig.tight_layout()
    fig.savefig(out_path, dpi=250)
    plt.close(fig)


def save_topk_concept_row_gallery(out_path, concept_rows, topk_gallery_size):
    if not concept_rows:
        raise ValueError("concept_rows must contain at least one concept row.")

    normalized_rows = []
    for row_samples in concept_rows:
        if not torch.is_tensor(row_samples):
            raise ValueError("Each concept row must be a tensor.")
        if row_samples.dim() != 4:
            raise ValueError("Each concept row must have shape [B, C, H, W].")
        row_samples = row_samples.detach().cpu().float().clamp(0.0, 1.0)
        if row_samples.size(0) > int(topk_gallery_size):
            row_samples = row_samples[:topk_gallery_size]
        if row_samples.size(0) < int(topk_gallery_size):
            pad = torch.zeros(
                int(topk_gallery_size) - row_samples.size(0),
                row_samples.size(1),
                row_samples.size(2),
                row_samples.size(3),
                dtype=row_samples.dtype,
            )
            row_samples = torch.cat([row_samples, pad], dim=0)
        normalized_rows.append(row_samples)

    gallery = make_grid(torch.cat(normalized_rows, dim=0), nrow=int(topk_gallery_size), padding=2, pad_value=1.0)
    save_image(gallery, out_path)


def split_batched_tensor(tensor, sizes):
    outputs = []
    start = 0
    for size in sizes:
        size = int(size)
        end = start + size
        outputs.append(tensor[start:end])
        start = end

    if start != tensor.size(0):
        raise ValueError(
            f"split sizes consumed {start} entries, but tensor has batch size {tensor.size(0)}."
        )
    return outputs


def batch_generate_code_groups(
    model,
    logit_groups,
    batch_size,
    use_ddim=False,
    num_ddim_steps=50,
    ddim_eta=0.0,
):
    if not logit_groups:
        return []

    normalized_groups = []
    group_sizes = []
    for logits in logit_groups:
        if not torch.is_tensor(logits):
            raise ValueError("Each logit group must be a tensor.")
        if logits.dim() != 3:
            raise ValueError("Each logit group must have shape [B, G, K].")
        normalized_groups.append(logits.detach().cpu())
        group_sizes.append(int(logits.size(0)))

    batched_logits = torch.cat(normalized_groups, dim=0)
    batched_samples = generate_from_concept_logits(
        model,
        batched_logits,
        num_samples=None,
        batch_size=batch_size,
        use_ddim=use_ddim,
        num_ddim_steps=num_ddim_steps,
        ddim_eta=ddim_eta,
    )
    return split_batched_tensor(batched_samples, group_sizes)


def save_target_outputs(
    outdir,
    target_group_idx,
    target_concept_idx,
    samples,
    topk_gallery_samples,
    topk_generated_samples,
    topk_generated_metadata,
    retrieved_indices,
    retrieval_scores,
    generation_codes,
    sampled_group_logits,
    retrieval_mode,
    topk_retrieval_size,
    retrieval_temperature,
    boost_target_lambda,
    use_argmax_group_filter,
    candidate_pool_size,
    cache_path,
    correlation_matrix,
):
    artifact_prefix = make_concept_output_prefix(target_group_idx, target_concept_idx)
    samples = samples.detach().cpu()
    topk_gallery_samples = topk_gallery_samples.detach().cpu()
    topk_generated_samples = topk_generated_samples.detach().cpu()

    sample_grid = make_grid(samples, nrow=min(8, samples.size(0)))
    save_image(
        sample_grid,
        get_concept_artifact_path(outdir, target_group_idx, target_concept_idx, "images", "samples.png"),
    )

    topk_gallery_grid = make_grid(
        topk_gallery_samples,
        nrow=min(8, topk_gallery_samples.size(0)),
    )
    save_image(
        topk_gallery_grid,
        get_concept_artifact_path(
            outdir,
            target_group_idx,
            target_concept_idx,
            "images",
            "topk_gallery.png",
        ),
    )

    preview_count = min(64, int(topk_generated_samples.size(0)))
    topk_generated_grid = make_grid(
        topk_generated_samples[:preview_count],
        nrow=min(8, preview_count),
    )
    save_image(
        topk_generated_grid,
        get_concept_artifact_path(
            outdir,
            target_group_idx,
            target_concept_idx,
            "images",
            "topk_generated_samples_preview.png",
        ),
    )

    save_retrieval_artifacts(
        outdir,
        artifact_prefix,
        generation_codes,
        sampled_group_logits,
        retrieved_indices,
        retrieval_scores,
    )

    torch.save(
        correlation_matrix,
        get_concept_artifact_path(
            outdir,
            target_group_idx,
            target_concept_idx,
            "tensors",
            "concept_correlation_matrix.pt",
        ),
    )
    save_matrix_csv(
        get_concept_artifact_path(
            outdir,
            target_group_idx,
            target_concept_idx,
            "csv",
            "concept_correlation_matrix.csv",
        ),
        correlation_matrix,
        "group_idx",
    )
    save_correlation_heatmap(
        get_concept_artifact_path(
            outdir,
            target_group_idx,
            target_concept_idx,
            "images",
            "concept_correlation_heatmap.png",
        ),
        correlation_matrix,
        target_group_idx,
        target_concept_idx,
    )

    torch.save(
        topk_generated_samples,
        get_concept_artifact_path(
            outdir,
            target_group_idx,
            target_concept_idx,
            "tensors",
            "topk_generated_samples.pt",
        ),
    )
    torch.save(
        topk_generated_metadata,
        get_concept_artifact_path(
            outdir,
            target_group_idx,
            target_concept_idx,
            "tensors",
            "topk_generated_metadata.pt",
        ),
    )

    metadata_rows = []
    source_rank = topk_generated_metadata["source_rank"].view(-1)
    source_cache_index = topk_generated_metadata["source_cache_index"].view(-1)
    source_dataset_index = topk_generated_metadata["source_dataset_index"].view(-1)
    source_score = topk_generated_metadata["source_score"].view(-1)
    for generated_index in range(int(source_rank.numel())):
        metadata_rows.append(
            {
                "generated_index": int(generated_index),
                "source_rank": int(source_rank[generated_index].item()),
                "source_cache_index": int(source_cache_index[generated_index].item()),
                "source_dataset_index": int(source_dataset_index[generated_index].item()),
                "source_score": float(source_score[generated_index].item()),
            }
        )
    with open(
        get_concept_artifact_path(
            outdir,
            target_group_idx,
            target_concept_idx,
            "csv",
            "topk_generated_metadata.csv",
        ),
        "w",
        newline="",
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "generated_index",
                "source_rank",
                "source_cache_index",
                "source_dataset_index",
                "source_score",
            ],
        )
        writer.writeheader()
        for row in metadata_rows:
            writer.writerow(row)

    summary = {
        "target_group": int(target_group_idx),
        "target_concept": int(target_concept_idx),
        "num_samples": int(samples.size(0)),
        "num_topk_generated_samples": int(topk_generated_samples.size(0)),
        "retrieval_mode": retrieval_mode,
        "topk_retrieval_size": int(topk_retrieval_size),
        "retrieval_temperature": float(retrieval_temperature),
        "boost_target_lambda": float(boost_target_lambda),
        "use_argmax_group_filter": bool(use_argmax_group_filter),
        "candidate_pool_size": int(candidate_pool_size),
        "cache_path": str(cache_path),
        "artifact_prefix": artifact_prefix,
    }
    with open(
        get_concept_artifact_path(outdir, target_group_idx, target_concept_idx, "summaries", "summary.json"),
        "w",
    ) as f:
        json.dump(summary, f, indent=2)


@torch.no_grad()
def run_eval(args):
    if args.num_samples_per_concept <= 0:
        raise ValueError("num_samples_per_concept must be > 0.")
    if args.num_representative_samples <= 0:
        raise ValueError("num_representative_samples must be > 0.")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be > 0.")
    if args.topk_retrieval_size <= 0:
        raise ValueError("topk_retrieval_size must be > 0.")
    if args.topk_gallery_size <= 0:
        raise ValueError("topk_gallery_size must be > 0.")
    if args.topk_gallery_rank_start < 0:
        raise ValueError("topk_gallery_rank_start must be >= 0.")
    if args.num_generated_samples_per_topk_code <= 0:
        raise ValueError("num_generated_samples_per_topk_code must be > 0.")
    if not 0.0 <= args.boost_target_lambda <= 1.0:
        raise ValueError("boost_target_lambda must be in [0, 1].")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_model_from_config(args.config, args.ckpt, device)

    num_groups = int(model.num_concept_groups)
    concepts_per_group = int(model.concepts_per_group)
    target_group_indices = validate_indices(
        parse_indices_arg(args.target_group_indices),
        num_groups,
        "target_group_indices",
    )
    target_concept_indices = validate_indices(
        parse_indices_arg(args.target_concept_indices),
        concepts_per_group,
        "target_concept_indices",
    )

    cache_path = (
        Path(args.code_cache_path)
        if args.code_cache_path is not None
        else get_default_code_cache_path(args.outdir, args.split)
    )
    code_cache = None
    if cache_path.exists() and not args.force_recompute_code_cache:
        try:
            code_cache, cache_path = load_or_build_concept_prediction_cache(
                model,
                None,
                cache_path=cache_path,
                split_name=args.split,
                max_batches=args.max_code_cache_batches,
                force_recompute=False,
                device=get_model_device(model),
            )
        except ValueError as exc:
            print(f"Existing code cache is not reusable ({exc}); rebuilding from datamodule.")

    if code_cache is None:
        _, code_loader = load_datamodule(
            args.config,
            args.split,
            num_workers=args.num_workers,
            batch_size=args.batch_size,
            shuffle_override=False,
        )
        code_cache, cache_path = load_or_build_concept_prediction_cache(
            model,
            code_loader,
            cache_path=cache_path,
            split_name=args.split,
            max_batches=args.max_code_cache_batches,
            force_recompute=args.force_recompute_code_cache,
            device=get_model_device(model),
        )
    posterior_mean_codes = get_code_cache_posterior_mean(code_cache)

    config_payload = {
        "ckpt": str(args.ckpt),
        "config": str(args.config),
        "outdir": str(args.outdir),
        "split": str(args.split),
        "device": str(device),
        "num_samples_per_concept": int(args.num_samples_per_concept),
        "num_top_source_distributions_per_concept": int(args.num_top_source_distributions_per_concept),
        "batch_size": int(args.batch_size),
        "max_code_cache_batches": args.max_code_cache_batches,
        "retrieval_mode": args.retrieval_mode,
        "topk_retrieval_size": int(args.topk_retrieval_size),
        "retrieval_temperature": float(args.retrieval_temperature),
        "boost_target_lambda": float(args.boost_target_lambda),
        "use_argmax_group_filter": bool(args.use_argmax_group_filter),
        "code_cache_path": str(cache_path),
        "force_recompute_code_cache": bool(args.force_recompute_code_cache),
        "target_group_indices": target_group_indices,
        "target_concept_indices": target_concept_indices,
        "num_groups": num_groups,
        "concepts_per_group": concepts_per_group,
        "cached_num_samples": int(code_cache["num_samples"]),
        "global_clustering_linkage": GLOBAL_CLUSTERING_LINKAGE,
        "num_representative_samples": int(args.num_representative_samples),
        "topk_gallery_size": int(args.topk_gallery_size),
        "topk_gallery_rank_start": int(args.topk_gallery_rank_start),
        "num_generated_samples_per_topk_code": int(args.num_generated_samples_per_topk_code),
        "skip_global_artifacts": bool(args.skip_global_artifacts),
        "use_ddim": bool(args.use_ddim),
        "num_ddim_steps": int(args.num_ddim_steps),
        "ddim_eta": float(args.ddim_eta),
        "cross_concept_batched_generation": True,
        "clip_negative_correlations_for_distance": CLIP_NEGATIVE_CORRELATIONS_FOR_DISTANCE,
    }
    with open(
        get_global_artifact_path(args.outdir, "summaries", "concept_generation_config.json"),
        "w",
    ) as f:
        json.dump(config_payload, f, indent=2)

    mean_codes = posterior_mean_codes.mean(dim=0)
    save_matrix_csv(
        get_global_artifact_path(args.outdir, "csv", "mean_target_activation_by_group_concept.csv"),
        mean_codes,
        "group_idx",
    )
    save_mean_target_activation_heatmap(
        get_global_artifact_path(args.outdir, "images", "mean_target_activation_heatmap.png"),
        mean_codes,
    )

    total_targets = len(target_group_indices) * len(target_concept_indices)
    target_records = []
    for target_group_idx in target_group_indices:
        for target_concept_idx in target_concept_indices:
            concept_codes, sampled_group_logits, retrieved_indices, retrieval_scores, candidate_pool_size = sample_codes_from_retrieval(
                code_cache,
                target_group_idx,
                target_concept_idx,
                args.num_samples_per_concept,
                args.num_top_source_distributions_per_concept,
                args.retrieval_mode,
                args.topk_retrieval_size,
                args.retrieval_temperature,
                args.boost_target_lambda,
                args.use_argmax_group_filter,
                device=device,
            )
            (
                topk_gallery_codes,
                topk_gallery_group_logits,
                topk_retrieved_indices,
                topk_retrieval_scores,
            ) = select_top_codes_from_retrieval(
                code_cache,
                target_group_idx,
                target_concept_idx,
                args.topk_gallery_size,
                args.boost_target_lambda,
                args.use_argmax_group_filter,
                device=device,
                topk_offset=args.topk_gallery_rank_start,
            )
            topk_generated_codes = topk_gallery_codes.repeat_interleave(
                int(args.num_generated_samples_per_topk_code),
                dim=0,
            )
            topk_generated_group_logits = topk_gallery_group_logits.repeat_interleave(
                int(args.num_generated_samples_per_topk_code),
                dim=0,
            )
            topk_generated_source_rank = (
                torch.arange(
                    int(topk_gallery_codes.size(0)),
                    dtype=torch.long,
                )
                + int(args.topk_gallery_rank_start)
            ).repeat_interleave(int(args.num_generated_samples_per_topk_code))
            topk_generated_source_cache_index = topk_retrieved_indices.repeat_interleave(
                int(args.num_generated_samples_per_topk_code)
            )
            topk_generated_source_dataset_index = code_cache["dataset_indices"][
                topk_retrieved_indices
            ].repeat_interleave(int(args.num_generated_samples_per_topk_code))
            topk_generated_source_score = topk_retrieval_scores.repeat_interleave(
                int(args.num_generated_samples_per_topk_code)
            )
            correlation_matrix = compute_target_concept_correlation_matrix(
                posterior_mean_codes,
                target_group_idx,
                target_concept_idx,
            )
            target_records.append(
                {
                    "target_group_idx": int(target_group_idx),
                    "target_concept_idx": int(target_concept_idx),
                    "concept_codes": concept_codes.detach().cpu(),
                    "sampled_group_logits": sampled_group_logits.detach().cpu(),
                    "retrieved_indices": retrieved_indices,
                    "retrieval_scores": retrieval_scores,
                    "candidate_pool_size": int(candidate_pool_size),
                    "topk_gallery_codes": topk_gallery_codes.detach().cpu(),
                    "topk_generated_codes": topk_generated_codes.detach().cpu(),
                    "topk_generated_group_logits": topk_generated_group_logits.detach().cpu(),
                    "topk_generated_metadata": {
                        "source_rank": topk_generated_source_rank.detach().cpu(),
                        "source_cache_index": topk_generated_source_cache_index.detach().cpu(),
                        "source_dataset_index": topk_generated_source_dataset_index.detach().cpu(),
                        "source_score": topk_generated_source_score.detach().cpu(),
                    },
                    "correlation_matrix": correlation_matrix,
                }
            )

    batched_samples = batch_generate_code_groups(
        model,
        [record["sampled_group_logits"] for record in target_records],
        batch_size=args.batch_size,
        use_ddim=args.use_ddim,
        num_ddim_steps=args.num_ddim_steps,
        ddim_eta=args.ddim_eta,
    )
    batched_topk_generated_samples = batch_generate_code_groups(
        model,
        [record["topk_generated_group_logits"] for record in target_records],
        batch_size=args.batch_size,
        use_ddim=args.use_ddim,
        num_ddim_steps=args.num_ddim_steps,
        ddim_eta=args.ddim_eta,
    )

    topk_concept_rows = []
    for target_counter, (record, samples, topk_generated_samples) in enumerate(
        zip(target_records, batched_samples, batched_topk_generated_samples),
        start=1,
    ):
        topk_generated_samples = topk_generated_samples.detach().cpu()
        topk_gallery_samples = topk_generated_samples.reshape(
            int(record["topk_gallery_codes"].size(0)),
            int(args.num_generated_samples_per_topk_code),
            *topk_generated_samples.shape[1:],
        )[:, 0]
        topk_concept_rows.append(topk_gallery_samples)
        torch.save(
            topk_gallery_samples,
            get_concept_artifact_path(
                args.outdir,
                record["target_group_idx"],
                record["target_concept_idx"],
                "tensors",
                "topk_gallery_samples.pt",
            ),
        )

        save_target_outputs(
            args.outdir,
            record["target_group_idx"],
            record["target_concept_idx"],
            samples,
            topk_gallery_samples,
            topk_generated_samples,
            record["topk_generated_metadata"],
            record["retrieved_indices"],
            record["retrieval_scores"],
            record["concept_codes"],
            record["sampled_group_logits"],
            args.retrieval_mode,
            args.topk_retrieval_size,
            args.retrieval_temperature,
            args.boost_target_lambda,
            args.use_argmax_group_filter,
            record["candidate_pool_size"],
            cache_path,
            record["correlation_matrix"],
        )
        print(
            f"[{target_counter}/{total_targets}] Saved concept generation for "
            f"group={record['target_group_idx']}, concept={record['target_concept_idx']}"
        )

    save_topk_concept_row_gallery(
        get_global_artifact_path(args.outdir, "images", "global_concept_topk_gallery.png"),
        topk_concept_rows,
        args.topk_gallery_size,
    )
    if args.skip_global_artifacts:
        return

    activation_matrix = build_concept_activation_matrix(posterior_mean_codes)
    concept_labels = make_flat_concept_labels(num_groups, concepts_per_group)
    correlation_matrix = compute_concept_correlation_matrix(activation_matrix)
    distance_matrix = compute_concept_distance_matrix(
        correlation_matrix,
        clip_negative=CLIP_NEGATIVE_CORRELATIONS_FOR_DISTANCE,
    )
    signed_metric_distance_matrix = compute_signed_correlation_metric_distance_matrix(correlation_matrix)
    linkage_matrix = run_concept_agglomerative_clustering(
        distance_matrix,
        linkage=GLOBAL_CLUSTERING_LINKAGE,
    )
    _, dendrogram_fn, _ = get_scipy_cluster_tools()
    ordered_indices = dendrogram_fn(linkage_matrix, no_plot=True)["leaves"]

    torch.save(
        correlation_matrix,
        get_global_artifact_path(args.outdir, "tensors", "global_concept_correlation_matrix.pt"),
    )
    save_square_matrix_csv(
        get_global_artifact_path(args.outdir, "csv", "global_concept_correlation_matrix.csv"),
        correlation_matrix,
        concept_labels,
        row_name="concept",
    )
    torch.save(
        distance_matrix,
        get_global_artifact_path(args.outdir, "tensors", "global_concept_distance_matrix.pt"),
    )
    save_square_matrix_csv(
        get_global_artifact_path(args.outdir, "csv", "global_concept_distance_matrix.csv"),
        distance_matrix,
        concept_labels,
        row_name="concept",
    )
    torch.save(
        signed_metric_distance_matrix,
        get_global_artifact_path(
            args.outdir,
            "tensors",
            "global_concept_metric_signed_corr_distance_matrix.pt",
        ),
    )
    save_square_matrix_csv(
        get_global_artifact_path(
            args.outdir,
            "csv",
            "global_concept_metric_signed_corr_distance_matrix.csv",
        ),
        signed_metric_distance_matrix,
        concept_labels,
        row_name="concept",
    )
    save_concept_dendrogram(
        get_global_artifact_path(args.outdir, "images", "global_concept_dendrogram.png"),
        linkage_matrix,
        concept_labels,
        args.outdir,
        concepts_per_group,
        args.num_representative_samples,
    )
    save_reordered_concept_heatmap(
        get_global_artifact_path(args.outdir, "images", "global_concept_correlation_heatmap_reordered.png"),
        correlation_matrix,
        ordered_indices,
        concept_labels,
    )
    save_clustered_concept_gallery(
        get_global_artifact_path(args.outdir, "images", "global_concept_clustered_gallery.png"),
        ordered_indices,
        args.outdir,
        concepts_per_group,
        concept_labels,
        args.num_representative_samples,
    )


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)
    run_eval(args)


if __name__ == "__main__":
    main()
