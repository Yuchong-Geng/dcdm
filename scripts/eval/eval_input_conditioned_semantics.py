#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torchvision.utils import make_grid, save_image

from scripts.eval.eval_utils import (
    LABEL_KEYS,
    compute_lpips_batch,
    encode_images_with_clip,
    ensure_bchw,
    get_eval_ema_scope,
    load_clip_model,
    load_datamodule,
    load_lpips_metric,
    load_model_from_config,
    set_deterministic,
    to_unit_range,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Input-conditioned semantic reconstruction evaluation."
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to Lightning checkpoint.")
    parser.add_argument("--config", type=Path, required=True, help="Path to model config YAML.")
    parser.add_argument("--outdir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Dataset split.")
    parser.add_argument("--num_images", type=int, default=0, help="Optional cap on number of images.")
    parser.add_argument(
        "--num_samples_per_image",
        type=int,
        default=16,
        help="Samples per input image (>=16 recommended for stability).",
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for generation/scoring.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--clip_model_name",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="Hugging Face CLIP model name.",
    )
    parser.add_argument("--save_example_grids", action="store_true", help="Save example grids.")
    parser.add_argument("--num_example_grids", type=int, default=16, help="Example grids to save.")
    parser.add_argument(
        "--code_mode",
        type=str,
        default="all",
        choices=["soft", "hard", "smoothed", "all"],
        help="Code mode to evaluate.",
    )
    parser.add_argument(
        "--smooth_lambda",
        type=float,
        default=0.5,
        help="Interpolation weight for smoothed codes.",
    )
    return parser.parse_args()


def extract_images_and_labels(batch):
    images = None
    labels = None
    if isinstance(batch, dict):
        if "image" in batch:
            images = batch["image"]
        elif "images" in batch:
            images = batch["images"]
        elif "x" in batch:
            images = batch["x"]
        for key in LABEL_KEYS:
            if key in batch:
                labels = batch[key]
                break
    elif isinstance(batch, (list, tuple)):
        if len(batch) > 0:
            images = batch[0]
        if len(batch) > 1:
            labels = batch[1]
    if images is None:
        raise KeyError("Batch does not contain images.")
    images = ensure_bchw(images.float())
    if labels is not None and torch.is_tensor(labels):
        labels = labels.detach().cpu()
    return images, labels


def get_class_names(dataset):
    if hasattr(dataset, "classes"):
        return list(dataset.classes)
    if hasattr(dataset, "class_names"):
        return list(dataset.class_names)
    if hasattr(dataset, "class_to_idx"):
        items = sorted(dataset.class_to_idx.items(), key=lambda x: x[1])
        return [name for name, _ in items]
    return None


def get_code_modes(code_mode):
    if code_mode == "all":
        return ["soft", "hard", "smoothed"]
    return [code_mode]


@torch.no_grad()
def infer_concept_dist(model, images):
    _, concept_logits = model.concept_classifier(images)
    group_logits = model._reshape_concept_groups(concept_logits)
    alpha = model._posterior_alpha(group_logits)
    return alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def harden_group_codes(group_probs):
    hard_idx = group_probs.argmax(dim=-1)
    return F.one_hot(hard_idx, num_classes=group_probs.size(-1)).float()


def smooth_group_codes(group_probs, group_hard, smooth_lambda):
    smooth_lambda = float(max(0.0, min(1.0, smooth_lambda)))
    smoothed = (1.0 - smooth_lambda) * group_probs + smooth_lambda * group_hard
    denom = smoothed.sum(dim=-1, keepdim=True)
    if not torch.allclose(denom, torch.ones_like(denom), atol=1e-4):
        smoothed = smoothed / denom.clamp_min(1e-8)
    return smoothed


def to_lpips_range(images):
    images = images.float()
    if images.min() >= 0:
        images = images * 2.0 - 1.0
    return images.clamp(-1.0, 1.0)


@torch.no_grad()
def evaluate_batch_mode(
    model,
    clip_model,
    clip_processor,
    lpips_metric,
    images,
    concept_codes,
    ref_features,
    ref_lpips,
    num_samples,
    batch_size,
    device,
    return_samples=False,
):
    batch_size = max(1, int(batch_size))
    num_images = images.size(0)
    total_samples = num_images * num_samples

    clip_sum = torch.zeros(num_images, device=device)
    clip_sumsq = torch.zeros(num_images, device=device)
    clip_min = torch.full((num_images,), float("inf"), device=device)
    clip_max = torch.full((num_images,), float("-inf"), device=device)

    lpips_sum = torch.zeros(num_images, device=device)
    lpips_sumsq = torch.zeros(num_images, device=device)
    lpips_min = torch.full((num_images,), float("inf"), device=device)
    lpips_max = torch.full((num_images,), float("-inf"), device=device)

    sample_store = None

    with get_eval_ema_scope(model):
        for start in tqdm(
            range(0, total_samples, batch_size),
            desc=f"Batched Generation (bs={batch_size})",
            leave=False,
        ):
            end = min(start + batch_size, total_samples)
            sample_indices = torch.arange(start, end, device=device)
            image_indices = sample_indices // num_samples
            sample_positions = sample_indices % num_samples

            code_batch = concept_codes[image_indices]
            raw_samples = model.sample_from_concept_code(code_batch, return_intermediates=False)
            raw_samples = raw_samples.float()
            unit_samples = to_unit_range(raw_samples)

            sample_feats = encode_images_with_clip(
                clip_model, clip_processor, unit_samples, device, batch_size=batch_size
            )
            clip_sims = (sample_feats * ref_features[image_indices]).sum(dim=-1)

            ref_lpips_batch = ref_lpips[image_indices]
            lpips_scores = compute_lpips_batch(
                lpips_metric, to_lpips_range(raw_samples), ref_lpips_batch, batch_size=batch_size
            )

            clip_sum.index_add_(0, image_indices, clip_sims)
            clip_sumsq.index_add_(0, image_indices, clip_sims * clip_sims)
            lpips_sum.index_add_(0, image_indices, lpips_scores)
            lpips_sumsq.index_add_(0, image_indices, lpips_scores * lpips_scores)

            for img_idx in image_indices.unique().tolist():
                mask = image_indices == img_idx
                clip_min[img_idx] = torch.minimum(clip_min[img_idx], clip_sims[mask].min())
                clip_max[img_idx] = torch.maximum(clip_max[img_idx], clip_sims[mask].max())
                lpips_min[img_idx] = torch.minimum(lpips_min[img_idx], lpips_scores[mask].min())
                lpips_max[img_idx] = torch.maximum(lpips_max[img_idx], lpips_scores[mask].max())

            if return_samples:
                unit_samples_cpu = unit_samples.detach().cpu()
                if sample_store is None:
                    sample_store = torch.empty(
                        (num_images, num_samples, *unit_samples_cpu.shape[1:]),
                        dtype=unit_samples_cpu.dtype,
                    )
                sample_store[image_indices.cpu(), sample_positions.cpu()] = unit_samples_cpu

    clip_mean = clip_sum / num_samples
    clip_var = (clip_sumsq / num_samples) - (clip_mean * clip_mean)
    clip_std = torch.sqrt(torch.clamp(clip_var, min=0.0))

    lpips_mean = lpips_sum / num_samples
    lpips_var = (lpips_sumsq / num_samples) - (lpips_mean * lpips_mean)
    lpips_std = torch.sqrt(torch.clamp(lpips_var, min=0.0))

    metrics_list = []
    for idx in range(num_images):
        metrics_list.append(
            {
                "clip_sim_mean": float(clip_mean[idx].item()),
                "clip_sim_std": float(clip_std[idx].item()),
                "clip_sim_max": float(clip_max[idx].item()),
                "clip_sim_min": float(clip_min[idx].item()),
                "lpips_mean": float(lpips_mean[idx].item()),
                "lpips_std": float(lpips_std[idx].item()),
                "lpips_max": float(lpips_max[idx].item()),
                "lpips_min": float(lpips_min[idx].item()),
            }
        )

    if return_samples and sample_store is not None:
        return metrics_list, sample_store
    return metrics_list, None


def summarize_metrics(metric_list):
    if not metric_list:
        return None
    return {
        "num_images": len(metric_list),
        "clip_sim_mean_mean": float(np.mean([m["clip_sim_mean"] for m in metric_list])),
        "clip_sim_mean_std": float(np.std([m["clip_sim_mean"] for m in metric_list])),
        "clip_sim_max_mean": float(np.mean([m["clip_sim_max"] for m in metric_list])),
        "clip_sim_min_mean": float(np.mean([m["clip_sim_min"] for m in metric_list])),
        "lpips_mean_mean": float(np.mean([m["lpips_mean"] for m in metric_list])),
        "lpips_mean_std": float(np.std([m["lpips_mean"] for m in metric_list])),
        "lpips_min_mean": float(np.mean([m["lpips_min"] for m in metric_list])),
        "lpips_max_mean": float(np.mean([m["lpips_max"] for m in metric_list])),
    }


def aggregate_results_by_class(per_class_metrics, class_names, code_mode):
    rows = []
    for class_idx, metrics in sorted(per_class_metrics.items()):
        summary = summarize_metrics(metrics)
        if summary is None:
            continue
        class_name = str(class_idx)
        if class_names is not None and class_idx < len(class_names):
            class_name = str(class_names[class_idx])
        row = {
            "class_index": int(class_idx),
            "class_name": class_name,
            "code_mode": code_mode,
        }
        row.update(summary)
        rows.append(row)
    return rows


def save_example_grid(outdir, image_idx, input_image, mode_samples, num_samples):
    grid_images = []
    row_len = 1 + num_samples
    input_unit = to_unit_range(input_image).detach().cpu()
    for mode, samples in mode_samples.items():
        row = [input_unit] + list(samples[:num_samples])
        grid_images.extend(row)
    grid = make_grid(grid_images, nrow=row_len)
    save_image(grid, outdir / f"example_{image_idx:05d}.png")


def write_csv(path, rows, fieldnames):
    if not rows:
        return
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_model_from_config(args.config, args.ckpt, device)
    dataset, dataloader = load_datamodule(args.config, args.split)
    class_names = get_class_names(dataset)

    clip_model, clip_processor = load_clip_model(args.clip_model_name, device)
    lpips_metric = load_lpips_metric(device)

    modes = get_code_modes(args.code_mode)
    per_mode_metrics = {mode: [] for mode in modes}
    per_mode_class = {mode: {} for mode in modes}

    max_images = args.num_images if args.num_images and args.num_images > 0 else None
    example_dir = args.outdir / "grids"
    if args.save_example_grids:
        example_dir.mkdir(parents=True, exist_ok=True)
    example_count = 0
    seen_images = 0

    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        images, labels = extract_images_and_labels(batch)
        if max_images is not None:
            remaining = max_images - seen_images
            if remaining <= 0:
                break
            if images.size(0) > remaining:
                images = images[:remaining]
                if labels is not None:
                    labels = labels[:remaining]
        images = images.to(device)
        concept_dist = infer_concept_dist(model, images)
        group_hard = harden_group_codes(concept_dist)
        group_smoothed = smooth_group_codes(concept_dist, group_hard, args.smooth_lambda)

        ref_unit = to_unit_range(images)
        ref_features = encode_images_with_clip(
            clip_model, clip_processor, ref_unit, device, batch_size=args.batch_size
        )
        ref_lpips = to_lpips_range(images)

        code_map = {
            "soft": concept_dist,
            "hard": group_hard,
            "smoothed": group_smoothed,
        }

        need_samples = args.save_example_grids and example_count < args.num_example_grids
        batch_samples = {}
        for mode in modes:
            metrics_list, samples_unit = evaluate_batch_mode(
                model,
                clip_model,
                clip_processor,
                lpips_metric,
                images,
                code_map[mode],
                ref_features,
                ref_lpips,
                args.num_samples_per_image,
                args.batch_size,
                device,
                return_samples=need_samples,
            )
            per_mode_metrics[mode].extend(metrics_list)
            if labels is not None:
                for idx, metrics in enumerate(metrics_list):
                    label_value = labels[idx]
                    if torch.is_tensor(label_value):
                        label = int(label_value.item())
                    else:
                        label = int(label_value)
                    per_mode_class[mode].setdefault(label, []).append(metrics)
            if need_samples:
                batch_samples[mode] = samples_unit

        if need_samples:
            grid_samples = min(args.num_samples_per_image, 8)
            for idx in range(images.size(0)):
                if example_count >= args.num_example_grids:
                    break
                mode_samples = {mode: batch_samples[mode][idx] for mode in modes}
                save_example_grid(
                    example_dir,
                    seen_images + idx,
                    images[idx],
                    mode_samples,
                    grid_samples,
                )
                example_count += 1

        seen_images += images.size(0)

    summary = {
        "ckpt": str(args.ckpt),
        "config": str(args.config),
        "split": args.split,
        "num_images": seen_images,
        "num_samples_per_image": args.num_samples_per_image,
        "batch_size": args.batch_size,
        "code_mode": args.code_mode,
        "smooth_lambda": args.smooth_lambda,
        "modes": {},
    }

    for mode in modes:
        dataset_summary = summarize_metrics(per_mode_metrics[mode]) or {}
        summary["modes"][mode] = dataset_summary

        if per_mode_class[mode] and class_names is not None:
            rows = aggregate_results_by_class(per_mode_class[mode], class_names, mode)
        elif per_mode_class[mode]:
            rows = aggregate_results_by_class(per_mode_class[mode], None, mode)
        else:
            rows = []

        if rows:
            csv_path = args.outdir / f"input_conditioned_semantics_{mode}_by_class.csv"
            fields = [
                "class_index",
                "class_name",
                "code_mode",
                "num_images",
                "clip_sim_mean_mean",
                "clip_sim_mean_std",
                "clip_sim_max_mean",
                "clip_sim_min_mean",
                "lpips_mean_mean",
                "lpips_mean_std",
                "lpips_min_mean",
                "lpips_max_mean",
            ]
            write_csv(csv_path, rows, fields)

    with open(args.outdir / "input_conditioned_semantics_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
