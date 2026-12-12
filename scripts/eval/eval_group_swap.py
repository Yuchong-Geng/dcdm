#!/usr/bin/env python3
import argparse
import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm
from torchvision.utils import make_grid, save_image

from scripts.eval.eval_utils import (
    LABEL_KEYS,
    compute_lpips_batch,
    encode_images_with_clip,
    ensure_bchw,
    generate_from_concept_code,
    load_clip_model,
    load_datamodule,
    load_lpips_metric,
    load_model_from_config,
    set_deterministic,
    to_unit_range,
)


@dataclass
class MetricBackends:
    lpips_model: object
    clip_model: object
    clip_processor: object


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate concept-code swapping between validation image pairs."
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to Lightning checkpoint.")
    parser.add_argument("--config", type=Path, required=True, help="Path to model config YAML.")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Dataset split.")
    parser.add_argument("--outdir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")
    parser.add_argument("--num_pairs", type=int, default=32, help="Number of pairs to evaluate.")
    parser.add_argument("--batch_size", type=int, default=4, help="Pairs per batch for code inference.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--code_mode",
        type=str,
        default="both",
        choices=["soft", "hard", "both"],
        help="Use soft codes, hard codes, or both.",
    )
    parser.add_argument(
        "--pair_mode",
        type=str,
        default="random",
        choices=["random", "same_class", "different_class"],
        help="Pair selection strategy.",
    )
    parser.add_argument(
        "--save_individual_images",
        action="store_true",
        help="Save per-image outputs in addition to grids.",
    )
    parser.add_argument(
        "--compute_metrics",
        action="store_true",
        help="Compute LPIPS/CLIP metrics if available.",
    )
    return parser.parse_args()


def extract_label(item):
    for key in LABEL_KEYS:
        if key in item:
            value = item[key]
            if torch.is_tensor(value):
                return int(value.item())
            return int(value)
    raise KeyError(f"Could not find label in item; expected keys {LABEL_KEYS}.")


def extract_image(item):
    if "image" not in item:
        raise KeyError("Dataset item missing 'image' key.")
    image = item["image"]
    if not torch.is_tensor(image):
        image = torch.tensor(image)
    return image.float()


def get_label_list(dataset):
    labels = []
    if hasattr(dataset, "dataset"):
        base = dataset.dataset
        if hasattr(base, "column_names"):
            for key in LABEL_KEYS:
                if key in base.column_names:
                    values = list(base[key])
                    return [int(v) for v in values]
    for idx in range(len(dataset)):
        labels.append(extract_label(dataset[idx]))
    return labels


def select_pairs(labels, num_pairs, pair_mode, seed):
    rng = random.Random(seed)
    indices = list(range(len(labels)))
    label_to_indices = {}
    for idx, label in enumerate(labels):
        label_to_indices.setdefault(label, []).append(idx)

    pairs = []
    if pair_mode == "random":
        for _ in range(num_pairs):
            a, b = rng.sample(indices, 2)
            pairs.append((a, b))
        return pairs

    eligible_labels = [k for k, v in label_to_indices.items() if len(v) >= 2]
    if pair_mode == "same_class":
        if not eligible_labels:
            raise ValueError("No labels with at least two samples for same_class pairing.")
        for _ in range(num_pairs):
            label = rng.choice(eligible_labels)
            a, b = rng.sample(label_to_indices[label], 2)
            pairs.append((a, b))
        return pairs

    if pair_mode == "different_class":
        if len(label_to_indices) < 2:
            raise ValueError("Need at least two classes for different_class pairing.")
        label_list = list(label_to_indices.keys())
        for _ in range(num_pairs):
            label_a, label_b = rng.sample(label_list, 2)
            a = rng.choice(label_to_indices[label_a])
            b = rng.choice(label_to_indices[label_b])
            pairs.append((a, b))
        return pairs

    raise ValueError(f"Unknown pair_mode: {pair_mode}")


@torch.no_grad()
def infer_posterior_mean_codes(model, images):
    device = getattr(model, "device", None)
    if device is None:
        device = next(model.parameters()).device
    images = ensure_bchw(images).to(device)
    _, concept_logits = model.concept_classifier(images)
    group_logits = model._reshape_concept_groups(concept_logits)
    alpha = model._posterior_alpha(group_logits)
    return alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def harden_group_codes(group_codes):
    hard_idx = group_codes.argmax(dim=-1)
    return F.one_hot(hard_idx, num_classes=group_codes.size(-1)).float()


def swap_group(code_a, code_b, group_idx):
    swapped_a = code_a.clone()
    swapped_b = code_b.clone()
    swapped_a[group_idx] = code_b[group_idx]
    swapped_b[group_idx] = code_a[group_idx]
    return swapped_a, swapped_b


def build_swap_rows(item_a, item_b):
    num_groups = item_a.size(0)
    row_a = [item_a]
    row_b = [item_b]
    for g in range(num_groups):
        swapped_a, swapped_b = swap_group(item_a, item_b, g)
        row_a.append(swapped_a)
        row_b.append(swapped_b)
    return row_a, row_b


def make_swap_grid(input_a, input_b, recon_a, recon_b, swaps_a, swaps_b):
    row_a = [input_a, recon_a] + swaps_a
    row_b = [input_b, recon_b] + swaps_b
    grid = make_grid(row_a + row_b, nrow=len(row_a))
    return grid


def setup_metrics(device, enabled):
    if not enabled:
        return None

    lpips_model = None
    try:
        lpips_model = load_lpips_metric(device)
    except Exception:
        lpips_model = None

    clip_model = None
    processor = None
    try:
        clip_model, processor = load_clip_model("openai/clip-vit-base-patch32", device)
    except Exception:
        clip_model = None
        processor = None

    if lpips_model is None and clip_model is None:
        return None

    return MetricBackends(
        lpips_model=lpips_model,
        clip_model=clip_model,
        clip_processor=processor,
    )


@torch.no_grad()
def compute_clip_similarity(metrics, images, ref_images):
    device = next(metrics.clip_model.parameters()).device
    image_features = encode_images_with_clip(
        metrics.clip_model, metrics.clip_processor, images, device, batch_size=images.size(0)
    )
    ref_features = encode_images_with_clip(
        metrics.clip_model, metrics.clip_processor, ref_images, device, batch_size=ref_images.size(0)
    )
    return (image_features * ref_features).sum(dim=-1)


@torch.no_grad()
def compute_lpips(metrics, images, ref_images):
    if metrics.lpips_model is None:
        return None
    return compute_lpips_batch(metrics.lpips_model, images, ref_images, batch_size=images.size(0)).view(-1)


def write_metrics_csv(path, rows):
    if not rows:
        return
    fieldnames = []
    for row in rows:
        for key in row.keys():
            if key not in fieldnames:
                fieldnames.append(key)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            full_row = {key: row.get(key, "") for key in fieldnames}
            writer.writerow(full_row)


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_model_from_config(args.config, args.ckpt, device)

    dataset, _ = load_datamodule(args.config, args.split)
    labels = get_label_list(dataset)
    pairs = select_pairs(labels, args.num_pairs, args.pair_mode, args.seed)

    code_modes = ["soft", "hard"] if args.code_mode == "both" else [args.code_mode]

    metrics = setup_metrics(device, args.compute_metrics)
    if args.compute_metrics and metrics is None:
        print("Metrics requested, but LPIPS/CLIP backends are unavailable. Skipping metrics.")
    metrics_rows = []
    pair_records = []

    grids_dir = args.outdir / "grids"
    grids_dir.mkdir(parents=True, exist_ok=True)

    pair_id = 0
    for start in tqdm(range(0, len(pairs), args.batch_size), desc="Processing pairs"):
        batch_pairs = pairs[start:start + args.batch_size]
        items_a = [dataset[i] for i, _ in batch_pairs]
        items_b = [dataset[j] for _, j in batch_pairs]
        images_a = torch.stack([extract_image(item) for item in items_a], dim=0)
        images_b = torch.stack([extract_image(item) for item in items_b], dim=0)

        posterior_mean_a = infer_posterior_mean_codes(model, images_a)
        posterior_mean_b = infer_posterior_mean_codes(model, images_b)
        hard_a = harden_group_codes(posterior_mean_a)
        hard_b = harden_group_codes(posterior_mean_b)

        for idx, (index_a, index_b) in enumerate(batch_pairs):
            input_a = ensure_bchw(images_a[idx:idx + 1]).squeeze(0).to(device)
            input_b = ensure_bchw(images_b[idx:idx + 1]).squeeze(0).to(device)
            input_a_unit = to_unit_range(input_a)
            input_b_unit = to_unit_range(input_b)

            hard_code_a = hard_a[idx].detach().cpu().tolist()
            hard_code_b = hard_b[idx].detach().cpu().tolist()

            pair_records.append(
                {
                    "pair_id": pair_id,
                    "index_a": int(index_a),
                    "index_b": int(index_b),
                    "label_a": int(labels[index_a]),
                    "label_b": int(labels[index_b]),
                    "hard_code_a": hard_code_a,
                    "hard_code_b": hard_code_b,
                }
            )

            for mode in code_modes:
                codes_a = posterior_mean_a[idx]
                codes_b = posterior_mean_b[idx]
                row_a, row_b = build_swap_rows(codes_a, codes_b)
                row_codes = torch.stack(row_a + row_b, dim=0)
                if mode == "soft":
                    codes = row_codes
                else:
                    codes = harden_group_codes(row_codes)
                samples_raw, samples_unit = generate_from_concept_code(
                    model,
                    codes,
                    return_raw=True,
                )

                num_groups = model.num_concept_groups
                recon_a = samples_unit[0]
                recon_b = samples_unit[num_groups + 1]
                swaps_a = [samples_unit[1 + g] for g in range(num_groups)]
                swaps_b = [samples_unit[num_groups + 2 + g] for g in range(num_groups)]
                grid = make_swap_grid(input_a_unit, input_b_unit, recon_a, recon_b, swaps_a, swaps_b)

                mode_dir = grids_dir / mode
                mode_dir.mkdir(parents=True, exist_ok=True)
                grid_path = mode_dir / f"pair_{pair_id:05d}.png"
                save_image(grid.cpu(), grid_path)

                if args.save_individual_images:
                    indiv_dir = args.outdir / "individuals" / mode / f"pair_{pair_id:05d}"
                    indiv_dir.mkdir(parents=True, exist_ok=True)
                    save_image(input_a_unit.cpu(), indiv_dir / "input_a.png")
                    save_image(input_b_unit.cpu(), indiv_dir / "input_b.png")
                    save_image(recon_a.cpu(), indiv_dir / "recon_a.png")
                    save_image(recon_b.cpu(), indiv_dir / "recon_b.png")
                    for g in range(num_groups):
                        save_image(swaps_a[g].cpu(), indiv_dir / f"swap_a_g{g}.png")
                        save_image(swaps_b[g].cpu(), indiv_dir / f"swap_b_g{g}.png")

                if metrics is not None:
                    samples_raw = samples_raw.to(device)
                    input_a_raw = input_a.unsqueeze(0)
                    input_b_raw = input_b.unsqueeze(0)

                    baseline = {}
                    if metrics.clip_model is not None:
                        clip_recon_a = compute_clip_similarity(
                            metrics, samples_raw[0:1], input_a_raw
                        ).item()
                        clip_recon_a_to_b = compute_clip_similarity(
                            metrics, samples_raw[0:1], input_b_raw
                        ).item()
                        clip_recon_b = compute_clip_similarity(
                            metrics, samples_raw[num_groups + 1:num_groups + 2], input_b_raw
                        ).item()
                        clip_recon_b_to_a = compute_clip_similarity(
                            metrics, samples_raw[num_groups + 1:num_groups + 2], input_a_raw
                        ).item()
                        baseline["clip_a"] = clip_recon_a
                        baseline["clip_a_to_b"] = clip_recon_a_to_b
                        baseline["clip_b"] = clip_recon_b
                        baseline["clip_b_to_a"] = clip_recon_b_to_a

                    if metrics.lpips_model is not None:
                        lpips_recon_a = compute_lpips(
                            metrics, samples_raw[0:1], input_a_raw
                        ).item()
                        lpips_recon_a_to_b = compute_lpips(
                            metrics, samples_raw[0:1], input_b_raw
                        ).item()
                        lpips_recon_b = compute_lpips(
                            metrics, samples_raw[num_groups + 1:num_groups + 2], input_b_raw
                        ).item()
                        lpips_recon_b_to_a = compute_lpips(
                            metrics, samples_raw[num_groups + 1:num_groups + 2], input_a_raw
                        ).item()
                        baseline["lpips_a"] = lpips_recon_a
                        baseline["lpips_a_to_b"] = lpips_recon_a_to_b
                        baseline["lpips_b"] = lpips_recon_b
                        baseline["lpips_b_to_a"] = lpips_recon_b_to_a

                    total_outputs = samples_raw.size(0)
                    for out_idx in range(total_outputs):
                        if out_idx == 0:
                            source = "a"
                            group_idx = -1
                            role = "recon"
                        elif out_idx <= num_groups:
                            source = "a"
                            group_idx = out_idx - 1
                            role = "swap"
                        elif out_idx == num_groups + 1:
                            source = "b"
                            group_idx = -1
                            role = "recon"
                        else:
                            source = "b"
                            group_idx = out_idx - (num_groups + 2)
                            role = "swap"

                        entry = {
                            "pair_id": pair_id,
                            "code_mode": mode,
                            "pair_mode": args.pair_mode,
                            "source": source,
                            "role": role,
                            "group_idx": group_idx,
                            "label_a": int(labels[index_a]),
                            "label_b": int(labels[index_b]),
                        }
                        image = samples_raw[out_idx:out_idx + 1]
                        if metrics.clip_model is not None:
                            clip_a = compute_clip_similarity(metrics, image, input_a_raw).item()
                            clip_b = compute_clip_similarity(metrics, image, input_b_raw).item()
                            entry["clip_sim_to_a"] = clip_a
                            entry["clip_sim_to_b"] = clip_b
                            if role == "swap":
                                if source == "a":
                                    entry["delta_clip_source"] = clip_a - baseline["clip_a"]
                                    entry["delta_clip_donor"] = clip_b - baseline["clip_a_to_b"]
                                else:
                                    entry["delta_clip_source"] = clip_b - baseline["clip_b"]
                                    entry["delta_clip_donor"] = clip_a - baseline["clip_b_to_a"]
                        if metrics.lpips_model is not None:
                            lpips_a = compute_lpips(metrics, image, input_a_raw).item()
                            lpips_b = compute_lpips(metrics, image, input_b_raw).item()
                            entry["lpips_to_a"] = lpips_a
                            entry["lpips_to_b"] = lpips_b
                            if role == "swap":
                                if source == "a":
                                    entry["delta_lpips_source"] = lpips_a - baseline["lpips_a"]
                                    entry["delta_lpips_donor"] = lpips_b - baseline["lpips_a_to_b"]
                                else:
                                    entry["delta_lpips_source"] = lpips_b - baseline["lpips_b"]
                                    entry["delta_lpips_donor"] = lpips_a - baseline["lpips_b_to_a"]
                        metrics_rows.append(entry)

            pair_id += 1

    metadata = {
        "ckpt": str(args.ckpt),
        "config": str(args.config),
        "split": args.split,
        "pair_mode": args.pair_mode,
        "code_mode": args.code_mode,
        "num_pairs": args.num_pairs,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "save_individual_images": args.save_individual_images,
        "compute_metrics": args.compute_metrics,
        "num_concept_groups": int(model.num_concept_groups),
        "concepts_per_group": int(model.concepts_per_group),
        "pairs": pair_records,
    }
    with open(args.outdir / "swap_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    if metrics_rows:
        write_metrics_csv(args.outdir / "swap_metrics.csv", metrics_rows)


if __name__ == "__main__":
    main()
