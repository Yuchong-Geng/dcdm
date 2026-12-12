#!/usr/bin/env python3
"""Concept-code interpolation between two real images.

For each pair (x_a, x_b) of train images, infer their inferred posterior-mean
concept codes c_a = q(c|x_a), c_b = q(c|x_b), and generate a sequence of images
G(z, c(t)) at code c(t) = (1-t)*c_a + t*c_b for t in linspace(0,1,num_steps).
Noise z is held fixed within a row so the morph is purely concept-driven.

Output: indexed grid (rows=pairs, cols=interpolation steps) + reference real
A|B grid + manifest with config/ckpt/seed/dataset_indices/sampling args.
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.eval_utils import (
    build_generation_conditioning,
    generate_from_concept_code,
    load_datamodule,
    load_model_from_config,
    set_deterministic,
    to_unit_range,
)


def parse_args():
    p = argparse.ArgumentParser(description="Concept-code interpolation between two real images.")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--ckpt", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    p.add_argument("--data_root", type=Path, default=None)
    p.add_argument("--num_pairs", type=int, default=8)
    p.add_argument("--num_steps", type=int, default=9, help="Interpolation steps including endpoints.")
    p.add_argument("--candidate_pool", type=int, default=32, help="Train images to draw from when pair indices not given.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--encode_batch_size", type=int, default=4)
    p.add_argument("--num_ddim_steps", type=int, default=30)
    p.add_argument("--ddim_eta", type=float, default=0.0)
    p.add_argument("--tile_px", type=int, default=192)
    p.add_argument("--pair_indices_a", type=str, default=None,
                   help="CSV of candidate-pool indices for image A in each pair (overrides default sequential pairing).")
    p.add_argument("--pair_indices_b", type=str, default=None,
                   help="CSV of candidate-pool indices for image B in each pair (overrides default sequential pairing).")
    p.add_argument("--no_ema", action="store_true")
    return p.parse_args()


def ensure_bchw(image):
    if torch.is_tensor(image):
        tensor = image.float()
    else:
        tensor = torch.as_tensor(image).float()
    if tensor.dim() != 3:
        raise ValueError("Expected image with shape [H, W, C] or [C, H, W].")
    if tensor.shape[0] in (1, 3):
        return tensor
    if tensor.shape[-1] in (1, 3):
        return tensor.permute(2, 0, 1).contiguous()
    raise ValueError(f"Could not infer channel dimension from shape {tuple(tensor.shape)}.")


def tensor_to_pil(image, tile_px):
    unit = to_unit_range(image.detach().cpu()).clamp(0.0, 1.0)
    if unit.dim() == 4:
        unit = unit[0]
    if unit.size(0) == 1:
        unit = unit.repeat(3, 1, 1)
    array = (unit.permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)
    pil = Image.fromarray(array, mode="RGB")
    if pil.size != (tile_px, tile_px):
        resampling = getattr(Image, "Resampling", Image).LANCZOS
        pil = pil.resize((tile_px, tile_px), resampling)
    return pil


@torch.no_grad()
def infer_concept_probs(model, images, batch_size, device):
    probs = []
    for start in tqdm(range(0, images.size(0), batch_size), desc="Inferring concept codes"):
        batch = images[start : start + batch_size].to(device)
        _, concept_logits = model.concept_classifier(batch)
        group_logits = model._reshape_concept_groups(concept_logits)
        if hasattr(model, "_grouped_posterior_mean"):
            group_probs = model._grouped_posterior_mean(group_logits)
        else:
            alpha = model._posterior_alpha(group_logits)
            group_probs = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        probs.append(group_probs.detach().cpu())
    return torch.cat(probs, dim=0)


def parse_csv_indices(value):
    if value is None:
        return None
    out = []
    for piece in str(value).split(","):
        piece = piece.strip()
        if piece:
            out.append(int(piece))
    return out


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)

    data_overrides = {}
    if args.data_root is not None:
        data_overrides["root"] = str(args.data_root)
    dataset, _ = load_datamodule(
        args.config,
        split=args.split,
        num_workers=0,
        batch_size=1,
        shuffle_override=False,
        data_overrides=data_overrides or None,
        max_samples=args.candidate_pool,
        subset_seed=args.seed,
    )

    images = []
    records = []
    for local_idx in tqdm(range(len(dataset)), desc="Caching candidate images"):
        item = dataset[local_idx]
        image = ensure_bchw(item["image"])
        images.append(image)
        target = item.get("target", -1)
        if torch.is_tensor(target):
            target = int(target.item())
        elif isinstance(target, np.ndarray):
            target = int(target.item())
        else:
            target = int(target)
        records.append({
            "candidate_index": int(local_idx),
            "dataset_index": int(item.get("index", local_idx)),
            "target": target,
        })
    images = torch.stack(images, dim=0).float()

    a_indices = parse_csv_indices(args.pair_indices_a)
    b_indices = parse_csv_indices(args.pair_indices_b)
    if a_indices is None or b_indices is None:
        a_indices = [2 * i for i in range(args.num_pairs)]
        b_indices = [2 * i + 1 for i in range(args.num_pairs)]
    if len(a_indices) != len(b_indices):
        raise ValueError("--pair_indices_a and --pair_indices_b must have equal length.")
    for idx in (*a_indices, *b_indices):
        if not 0 <= idx < len(records):
            raise ValueError(f"Pair index {idx} out of range 0..{len(records)-1}.")
    num_pairs = len(a_indices)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_model_from_config(args.config, args.ckpt, device)

    concept_probs = infer_concept_probs(model, images, args.encode_batch_size, device)

    ts = torch.linspace(0.0, 1.0, args.num_steps, dtype=torch.float32)
    pair_records = []
    generated_per_pair = []
    use_ema = not args.no_ema

    for pair_idx, (a, b) in enumerate(tqdm(list(zip(a_indices, b_indices)), desc="Pairs")):
        c_a = concept_probs[a]
        c_b = concept_probs[b]
        codes_p = []
        for t in ts:
            codes_p.append((1.0 - float(t)) * c_a + float(t) * c_b)
        codes_p = torch.stack(codes_p, dim=0).float()  # (num_steps, num_groups, cpg)

        noise_seed = int(args.seed) + 50000 + pair_idx * 1000

        per_step = []
        for step_idx in range(args.num_steps):
            set_deterministic(noise_seed)  # reset → same noise tensor produced for each step
            c_step = codes_p[step_idx : step_idx + 1].to(device)
            cond_step = build_generation_conditioning(model, c_step).detach()
            gen = generate_from_concept_code(
                model,
                c_step.cpu(),
                batch_size=1,
                return_raw=False,
                concept_cond=cond_step.cpu(),
                use_ddim=True,
                num_ddim_steps=args.num_ddim_steps,
                ddim_eta=args.ddim_eta,
                use_ema=use_ema,
            ).detach().cpu()
            per_step.append(gen)
        generated_per_pair.append(torch.cat(per_step, dim=0))

        pair_records.append({
            "pair_idx": pair_idx,
            "candidate_a": int(a),
            "candidate_b": int(b),
            "dataset_index_a": records[a]["dataset_index"],
            "dataset_index_b": records[b]["dataset_index"],
            "noise_seed": int(noise_seed),
        })

    generated_stack = torch.stack(generated_per_pair, dim=0)  # (num_pairs, num_steps, C, H, W)

    tensor_dir = args.outdir / "tensors"
    tensor_dir.mkdir(parents=True, exist_ok=True)
    torch.save(images.cpu(), tensor_dir / "candidate_images.pt")
    torch.save(concept_probs.cpu(), tensor_dir / "concept_probs.pt")
    torch.save(generated_stack, tensor_dir / "interpolation_grid.pt")

    with open(args.outdir / "candidate_records.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["candidate_index", "dataset_index", "target"])
        writer.writeheader()
        for row in records:
            writer.writerow(row)
    with open(args.outdir / "pair_records.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pair_idx", "candidate_a", "candidate_b", "dataset_index_a", "dataset_index_b", "noise_seed"])
        writer.writeheader()
        for row in pair_records:
            writer.writerow(row)

    # Render: rows = pairs, columns = steps. Plus a reference column showing real A and real B.
    sep_width = 2
    sep_color = (220, 220, 220)
    margin = 8
    label_w = 96
    title_h = 28
    cols = args.num_steps + 2  # +2 for real_A reference at start, real_B at end
    rows = num_pairs
    grid_w = cols * args.tile_px + max(0, cols - 1) * sep_width
    grid_h = rows * args.tile_px + max(0, rows - 1) * sep_width
    width = label_w + grid_w + 2 * margin
    height = title_h + grid_h + 2 * margin
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (margin, 7),
        f"concept-code interpolation: real-A | gen[t=0..1, {args.num_steps} steps] | real-B",
        fill=(0, 0, 0),
        font=font,
    )

    grid_x0 = label_w + margin
    grid_y0 = title_h + margin
    # Gray background for the tile area so inter-tile gaps render as thin gray separators.
    draw.rectangle([grid_x0, grid_y0, grid_x0 + grid_w, grid_y0 + grid_h], fill=sep_color)

    for row_idx in range(rows):
        y = grid_y0 + row_idx * (args.tile_px + sep_width)
        a, b = a_indices[row_idx], b_indices[row_idx]
        text = f"r{row_idx}\nA c{a} d{records[a]['dataset_index']}\nB c{b} d{records[b]['dataset_index']}"
        draw.text((margin, y + 4), text, fill=(0, 0, 0), font=font)
        # real A at column 0
        canvas.paste(tensor_to_pil(images[a], args.tile_px), (grid_x0, y))
        # generated steps
        for step_idx in range(args.num_steps):
            x = grid_x0 + (1 + step_idx) * (args.tile_px + sep_width)
            canvas.paste(tensor_to_pil(generated_per_pair[row_idx][step_idx], args.tile_px), (x, y))
        # real B at last column
        x_last = grid_x0 + (1 + args.num_steps) * (args.tile_px + sep_width)
        canvas.paste(tensor_to_pil(images[b], args.tile_px), (x_last, y))

    canvas.save(args.outdir / "interpolation_grid.png")

    # Manifest
    summary = {
        "run_started": datetime.now().isoformat(timespec="seconds"),
        "config": str(args.config),
        "ckpt": str(args.ckpt),
        "split": args.split,
        "candidate_pool": int(args.candidate_pool),
        "num_pairs": int(num_pairs),
        "num_steps": int(args.num_steps),
        "interpolation_ts": [float(t) for t in ts.tolist()],
        "seed": int(args.seed),
        "num_ddim_steps": int(args.num_ddim_steps),
        "ddim_eta": float(args.ddim_eta),
        "use_ema": bool(use_ema),
        "use_ddim": True,
        "code_mode": "posterior_mean",
        "interp_mode": "linear_in_probability",
        "pair_records": pair_records,
        "outputs": {
            "interpolation_grid_png": "interpolation_grid.png",
            "tensors_dir": "tensors/",
            "pair_records_csv": "pair_records.csv",
            "candidate_records_csv": "candidate_records.csv",
        },
    }
    with open(args.outdir / "interpolation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"DONE: {args.outdir}")


if __name__ == "__main__":
    main()
