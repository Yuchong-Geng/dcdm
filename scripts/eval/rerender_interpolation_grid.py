#!/usr/bin/env python3
"""Re-render a concept-code interpolation grid from its saved tensors and pair
records, with 2-px light-gray separators between tiles. Overwrites
interpolation_grid.png by default.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.eval_utils import to_unit_range


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--indir", type=Path, required=True, help="Output directory of eval_concept_code_interpolation.py.")
    p.add_argument("--out", type=Path, default=None, help="Output PNG path (default: <indir>/interpolation_grid.png)")
    p.add_argument("--tile_px", type=int, default=None, help="Override tile_px (default: read from manifest if available, else 192)")
    p.add_argument("--sep_width", type=int, default=2)
    p.add_argument("--sep_color", type=str, default="220,220,220")
    return p.parse_args()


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


def main():
    args = parse_args()
    indir = args.indir
    summary_path = indir / "interpolation_summary.json"
    summary = json.loads(summary_path.read_text())
    num_steps = int(summary["num_steps"])
    num_pairs = int(summary["num_pairs"])
    tile_px = args.tile_px
    if tile_px is None:
        tile_px = 192
    sep_width = int(args.sep_width)
    sep_color = tuple(int(c) for c in args.sep_color.split(","))

    candidate_images = torch.load(indir / "tensors" / "candidate_images.pt", map_location="cpu")
    interp_grid = torch.load(indir / "tensors" / "interpolation_grid.pt", map_location="cpu")
    # interp_grid: (num_pairs, num_steps, C, H, W)
    pair_records = []
    with open(indir / "pair_records.csv") as f:
        for row in csv.DictReader(f):
            pair_records.append({k: int(v) if v.lstrip("-").isdigit() else v for k, v in row.items()})
    candidate_records = []
    with open(indir / "candidate_records.csv") as f:
        for row in csv.DictReader(f):
            candidate_records.append({k: int(v) if v.lstrip("-").isdigit() else v for k, v in row.items()})

    margin = 8
    label_w = 96
    title_h = 28
    cols = num_steps + 2
    rows = num_pairs
    grid_w = cols * tile_px + max(0, cols - 1) * sep_width
    grid_h = rows * tile_px + max(0, rows - 1) * sep_width
    width = label_w + grid_w + 2 * margin
    height = title_h + grid_h + 2 * margin
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.text(
        (margin, 7),
        f"concept-code interpolation: real-A | gen[t=0..1, {num_steps} steps] | real-B",
        fill=(0, 0, 0),
        font=font,
    )

    grid_x0 = label_w + margin
    grid_y0 = title_h + margin
    draw.rectangle([grid_x0, grid_y0, grid_x0 + grid_w, grid_y0 + grid_h], fill=sep_color)

    for row_idx in range(rows):
        y = grid_y0 + row_idx * (tile_px + sep_width)
        rec = pair_records[row_idx]
        a, b = int(rec["candidate_a"]), int(rec["candidate_b"])
        text = f"r{row_idx}\nA c{a} d{rec['dataset_index_a']}\nB c{b} d{rec['dataset_index_b']}"
        draw.text((margin, y + 4), text, fill=(0, 0, 0), font=font)
        canvas.paste(tensor_to_pil(candidate_images[a], tile_px), (grid_x0, y))
        for step_idx in range(num_steps):
            x = grid_x0 + (1 + step_idx) * (tile_px + sep_width)
            canvas.paste(tensor_to_pil(interp_grid[row_idx, step_idx], tile_px), (x, y))
        x_last = grid_x0 + (1 + num_steps) * (tile_px + sep_width)
        canvas.paste(tensor_to_pil(candidate_images[b], tile_px), (x_last, y))

    out = args.out if args.out is not None else (indir / "interpolation_grid.png")
    canvas.save(out)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
