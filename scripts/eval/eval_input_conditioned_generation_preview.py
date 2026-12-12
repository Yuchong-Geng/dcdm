#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path
import sys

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
    parser = argparse.ArgumentParser(
        description="Generate indexed input-conditioned samples for choosing qualitative examples."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--input-cache", type=Path, default=None)
    parser.add_argument("--save-input-cache-only", action="store_true")
    parser.add_argument("--num-images", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--num-ddim-steps", type=int, default=30)
    parser.add_argument("--ddim-eta", type=float, default=0.0)
    parser.add_argument("--tile-px", type=int, default=112)
    parser.add_argument("--grid-cols", type=int, default=10)
    return parser.parse_args()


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


def build_input_cache(args):
    data_overrides = {}
    if args.data_root is not None:
        data_overrides["root"] = str(args.data_root)
    dataset, _ = load_datamodule(
        args.config,
        split=args.split,
        num_workers=args.num_workers,
        batch_size=1,
        shuffle_override=False,
        data_overrides=data_overrides or None,
        max_samples=args.num_images,
        subset_seed=args.seed,
    )

    images = []
    records = []
    for local_idx in tqdm(range(len(dataset)), desc="Caching input images"):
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
        records.append(
            {
                "candidate_index": int(local_idx),
                "dataset_index": int(item.get("index", local_idx)),
                "target": target,
            }
        )

    return {
        "images": torch.stack(images, dim=0).float(),
        "records": records,
        "config": str(args.config),
        "split": args.split,
        "data_root": str(args.data_root) if args.data_root is not None else None,
        "seed": int(args.seed),
        "num_images": int(len(images)),
    }


def load_or_create_input_cache(args):
    if args.input_cache is not None and args.input_cache.is_file():
        return torch.load(args.input_cache, map_location="cpu")

    cache = build_input_cache(args)
    if args.input_cache is not None:
        args.input_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, args.input_cache)
    return cache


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


def draw_index(image, text):
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), text, font=font)
    pad = 3
    rect = (0, 0, bbox[2] + 2 * pad, bbox[3] + 2 * pad)
    draw.rectangle(rect, fill=(255, 255, 255))
    draw.text((pad, pad), text, fill=(0, 0, 0), font=font)


def save_grid(images, records, out_path, tile_px, cols):
    rows = int(np.ceil(len(images) / cols))
    canvas = Image.new("RGB", (cols * tile_px, rows * tile_px), (255, 255, 255))
    for idx, image in enumerate(images):
        tile = tensor_to_pil(image, tile_px)
        draw_index(tile, str(records[idx]["candidate_index"]))
        x = (idx % cols) * tile_px
        y = (idx // cols) * tile_px
        canvas.paste(tile, (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def save_pair_grid(inputs, outputs, records, out_path, tile_px, cols):
    pair_width = tile_px * 2
    rows = int(np.ceil(len(outputs) / cols))
    canvas = Image.new("RGB", (cols * pair_width, rows * tile_px), (255, 255, 255))
    for idx, output in enumerate(outputs):
        ref_tile = tensor_to_pil(inputs[idx], tile_px)
        gen_tile = tensor_to_pil(output, tile_px)
        draw_index(gen_tile, str(records[idx]["candidate_index"]))
        x = (idx % cols) * pair_width
        y = (idx // cols) * tile_px
        canvas.paste(ref_tile, (x, y))
        canvas.paste(gen_tile, (x + tile_px, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def write_records(out_path, records):
    fields = ["candidate_index", "dataset_index", "target"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({field: row.get(field, "") for field in fields})


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)

    cache = load_or_create_input_cache(args)
    images = cache["images"].float()
    records = list(cache["records"])
    if args.save_input_cache_only:
        with open(args.outdir / "input_cache_summary.json", "w") as f:
            json.dump({k: v for k, v in cache.items() if k != "images"}, f, indent=2)
        return

    if args.ckpt is None:
        raise ValueError("--ckpt is required unless --save-input-cache-only is set.")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_model_from_config(args.config, args.ckpt, device)
    concept_probs = infer_concept_probs(model, images, args.batch_size, device)
    concept_cond = build_generation_conditioning(model, concept_probs.to(device)).detach().cpu()

    generated = generate_from_concept_code(
        model,
        concept_probs,
        batch_size=args.batch_size,
        return_raw=False,
        concept_cond=concept_cond,
        use_ddim=True,
        num_ddim_steps=args.num_ddim_steps,
        ddim_eta=args.ddim_eta,
        use_ema=True,
    ).detach().cpu()

    tensor_dir = args.outdir / "tensors"
    tensor_dir.mkdir(parents=True, exist_ok=True)
    torch.save(images.cpu(), tensor_dir / "input_images.pt")
    torch.save(generated, tensor_dir / "generated_images.pt")
    torch.save(concept_probs.cpu(), tensor_dir / "concept_probs.pt")
    write_records(args.outdir / "candidate_records.csv", records)

    save_grid(
        generated,
        records,
        args.outdir / "generated_indexed_grid.png",
        tile_px=args.tile_px,
        cols=args.grid_cols,
    )
    save_pair_grid(
        images,
        generated,
        records,
        args.outdir / "paired_reference_generated_indexed_grid.png",
        tile_px=args.tile_px,
        cols=max(1, args.grid_cols // 2),
    )

    with open(args.outdir / "preview_summary.json", "w") as f:
        json.dump(
            {
                "config": str(args.config),
                "ckpt": str(args.ckpt),
                "input_cache": str(args.input_cache) if args.input_cache is not None else None,
                "num_images": int(images.size(0)),
                "seed": int(args.seed),
                "num_ddim_steps": int(args.num_ddim_steps),
                "ddim_eta": float(args.ddim_eta),
                "batch_size": int(args.batch_size),
                "records": records,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    main()
