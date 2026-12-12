#!/usr/bin/env python3
"""Render sample_w_concept-style ICOA visual cues.

Each strip shows one real train image followed by stochastic generations from
the concept distribution inferred from that image. The generation path mirrors
training-time ``sample_w_concept``: concept logits from ``concept_classifier``
are passed to ``model.sample_from_concept_logits``.
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.eval_utils import (  # noqa: E402
    ensure_bchw,
    get_eval_ema_scope,
    get_model_device,
    load_datamodule,
    set_deterministic,
    to_unit_range,
)
from dcdm.utils import instantiate_from_config  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate ICOA/sample_w_concept visual cue strips."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument("--num_bases", type=int, default=32)
    parser.add_argument("--selection_mode", type=str, default="random", choices=["random", "first"])
    parser.add_argument(
        "--target_dataset_indices",
        type=str,
        default=None,
        help="Comma-separated dataset indices. Overrides --num_bases and --selection_mode.",
    )
    parser.add_argument("--num_samples_per_image", type=int, default=8)
    parser.add_argument("--generation_batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--image_batch_size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--tile_px", type=int, default=64)
    parser.add_argument(
        "--native_tile",
        action="store_true",
        help="Do not resize tiles before rendering. Otherwise tiles are resized to --tile_px.",
    )
    parser.add_argument("--input_gap_px", type=int, default=24)
    parser.add_argument("--sep_width", type=int, default=1)
    parser.add_argument("--sep_color", type=str, default="235,235,235")
    parser.add_argument("--use_ddim", action="store_true")
    parser.add_argument("--num_ddim_steps", type=int, default=50)
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument("--no_ema", action="store_true")
    parser.add_argument(
        "--disable_config_unet_ckpt",
        action="store_true",
        help="Set model.params.unet_ckpt_path=None before instantiation. Use when loading a full checkpoint whose logged warm-start path is stale.",
    )
    parser.add_argument("--save_tensors", action="store_true")
    parser.add_argument("--skip_grid", action="store_true")
    return parser.parse_args()


def parse_rgb(value):
    parts = [int(part.strip()) for part in str(value).split(",") if part.strip()]
    if len(parts) != 3:
        raise ValueError("--sep_color must have three comma-separated integers.")
    if any(part < 0 or part > 255 for part in parts):
        raise ValueError("--sep_color values must be in 0..255.")
    return tuple(parts)


def parse_dataset_indices(value):
    if value is None or not str(value).strip():
        return None
    indices = []
    for item in str(value).split(","):
        item = item.strip()
        if item:
            indices.append(int(item))
    if not indices:
        return None
    return indices


def compute_strip_width(tile_px, num_generated, input_gap_px, sep_width):
    return int(tile_px) + int(input_gap_px) + int(num_generated) * int(tile_px) + (
        max(0, int(num_generated) - 1) * int(sep_width)
    )


def choose_dataset_indices(dataset_size, args):
    explicit = parse_dataset_indices(args.target_dataset_indices)
    if explicit is not None:
        missing = [idx for idx in explicit if idx < 0 or idx >= int(dataset_size)]
        if missing:
            raise ValueError(f"target_dataset_indices out of range for dataset size {dataset_size}: {missing}")
        return explicit

    num_bases = min(int(args.num_bases), int(dataset_size))
    if args.selection_mode == "first":
        return list(range(num_bases))

    rng = np.random.default_rng(int(args.seed))
    return rng.choice(int(dataset_size), size=num_bases, replace=False).astype(np.int64).tolist()


def extract_image(sample):
    if isinstance(sample, dict):
        for key in ("image", "images", "x", "x_start"):
            if key in sample:
                return sample[key]
    if isinstance(sample, (tuple, list)) and sample:
        return sample[0]
    if torch.is_tensor(sample):
        return sample
    raise KeyError("Sample does not contain an image tensor.")


def extract_label(sample):
    if isinstance(sample, dict):
        for key in ("target", "label", "class_label", "y"):
            if key in sample:
                value = sample[key]
                if torch.is_tensor(value):
                    return int(value.detach().cpu().view(-1)[0].item())
                return int(value)
    if isinstance(sample, (tuple, list)) and len(sample) > 1:
        value = sample[1]
        if torch.is_tensor(value):
            return int(value.detach().cpu().view(-1)[0].item())
        return int(value)
    return None


def image_to_chw(image):
    normalize_range = False
    prefer_hwc = False
    if isinstance(image, Image.Image):
        image = torch.from_numpy(np.array(image.convert("RGB"), copy=True))
        normalize_range = True
        prefer_hwc = True
    elif isinstance(image, np.ndarray):
        image = torch.from_numpy(np.array(image, copy=True))
        normalize_range = True
        prefer_hwc = True
    elif not torch.is_tensor(image):
        raise TypeError("Expected image tensor, PIL image, or numpy array.")
    image = image.detach().float()
    if image.dim() == 3:
        if prefer_hwc and image.shape[-1] in (1, 3):
            chw = image.permute(2, 0, 1)
        elif image.shape[0] in (1, 3):
            chw = image
        elif image.shape[-1] in (1, 3):
            chw = image.permute(2, 0, 1)
        else:
            raise ValueError(f"Cannot infer image channel dimension from shape {tuple(image.shape)}.")
    elif image.dim() == 4 and image.size(0) == 1:
        return image_to_chw(image[0])
    else:
        raise ValueError(f"Expected single image tensor, got shape {tuple(image.shape)}.")
    if chw.size(0) == 1:
        chw = chw.repeat(3, 1, 1)
    if normalize_range:
        min_value = float(chw.min().item())
        max_value = float(chw.max().item())
        if max_value > 2.0:
            chw = chw.div(127.5).sub(1.0)
        elif min_value >= 0.0:
            chw = chw.mul(2.0).sub(1.0)
    return chw


def tensor_to_pil(image, tile_px=None):
    image = image_to_chw(image)
    image = to_unit_range(image).clamp(0, 1)
    array = (image.mul(255).round().byte().permute(1, 2, 0).cpu().numpy())
    pil = Image.fromarray(array, mode="RGB")
    if tile_px is not None and int(tile_px) > 0 and pil.size != (int(tile_px), int(tile_px)):
        pil = pil.resize((int(tile_px), int(tile_px)), Image.Resampling.BICUBIC)
    return pil


def render_input_conditioned_strip(
    real_image,
    generated_images,
    input_gap_px=24,
    sep_width=1,
    sep_color=(235, 235, 235),
):
    if not generated_images:
        raise ValueError("Expected at least one generated image.")
    tile_w, tile_h = real_image.size
    for image in generated_images:
        if image.size != (tile_w, tile_h):
            raise ValueError("All strip images must have the same size.")
    width = compute_strip_width(tile_w, len(generated_images), input_gap_px, sep_width)
    canvas = Image.new("RGB", (width, tile_h), (255, 255, 255))
    canvas.paste(real_image, (0, 0))
    x = tile_w + int(input_gap_px)
    draw = ImageDraw.Draw(canvas)
    for idx, image in enumerate(generated_images):
        if idx > 0 and int(sep_width) > 0:
            draw.rectangle((x, 0, x + int(sep_width) - 1, tile_h - 1), fill=sep_color)
            x += int(sep_width)
        canvas.paste(image, (x, 0))
        x += tile_w
    return canvas


def render_indexed_grid(rows, out_path, input_gap_px, sep_width, sep_color):
    if not rows:
        return None
    font = ImageFont.load_default()
    label_w = 176
    header_h = 28
    row_gap = 8
    strip_w, strip_h = rows[0]["strip"].size
    canvas = Image.new(
        "RGB",
        (label_w + strip_w, header_h + len(rows) * strip_h + (len(rows) - 1) * row_gap),
        (255, 255, 255),
    )
    draw = ImageDraw.Draw(canvas)
    draw.text((label_w + 2, 6), "real", fill=(0, 0, 0), font=font)
    gen_x0 = label_w + strip_h + int(input_gap_px)
    for idx in range(rows[0]["num_generated"]):
        x = gen_x0 + idx * (strip_h + int(sep_width))
        draw.text((x + 2, 6), f"g{idx:02d}", fill=(0, 0, 0), font=font)
    y = header_h
    for row in rows:
        draw.text(
            (4, y + max(0, strip_h // 2 - 9)),
            f"r{row['row_idx']:02d} di{row['dataset_index']}",
            fill=(0, 0, 0),
            font=font,
        )
        canvas.paste(row["strip"], (label_w, y))
        y += strip_h + row_gap
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


@torch.no_grad()
def infer_group_logits(model, images, device):
    images = ensure_bchw(images).to(device)
    _, concept_logits = model.concept_classifier(images)
    return model._reshape_concept_groups(concept_logits).detach()


def load_visual_model_from_config(config_path, ckpt_path, device, disable_config_unet_ckpt=False):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    model_cfg = cfg["model"]
    target = model_cfg.get("target") or model_cfg.get("class_path")
    params = dict(model_cfg.get("params", model_cfg.get("init_args", {})))
    if disable_config_unet_ckpt:
        params["unet_ckpt_path"] = None
    model = instantiate_from_config({"target": target, "params": params})
    model.init_from_ckpt(str(ckpt_path))
    return model.to(device).eval()


@torch.no_grad()
def generate_sample_w_concept(model, group_logits, args):
    device = get_model_device(model)
    samples_per_image = int(args.num_samples_per_image)
    source_batch_size = max(1, int(args.generation_batch_size) // samples_per_image)
    generated_batches = []
    with get_eval_ema_scope(model, use_ema=not args.no_ema):
        for start in tqdm(
            range(0, group_logits.size(0), source_batch_size),
            desc=f"sample_w_concept src_bs={source_batch_size}",
            leave=False,
        ):
            logits = group_logits[start:start + source_batch_size].to(device)
            samples = model.sample_from_concept_logits(
                logits,
                samples_per_code=samples_per_image,
                return_intermediates=False,
                use_ddim=bool(args.use_ddim),
                num_ddim_steps=int(args.num_ddim_steps),
                ddim_eta=float(args.ddim_eta),
            )
            samples = to_unit_range(samples.float()).detach().cpu()
            generated_batches.append(samples)
    generated = torch.cat(generated_batches, dim=0)
    return generated.view(group_logits.size(0), samples_per_image, *generated.shape[1:])


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_notes(args, num_rows, native_size, rendered_size):
    notes = [
        f"# ICOA visual cue: {args.run_name}",
        "",
        "## Semantics",
        "- Each row shows a real dataset image and stochastic generations from the inferred concept logits.",
        "- Generation calls `model.sample_from_concept_logits(group_logits, samples_per_code=N)`.",
        "- This matches the training-time `sample_w_concept` visual path.",
        "",
        "## Inputs",
        f"- config: `{args.config}`",
        f"- checkpoint: `{args.ckpt}`",
        f"- split: `{args.split}`",
        f"- rows: `{num_rows}`",
        f"- generated samples per row: `{args.num_samples_per_image}`",
        f"- selection mode: `{args.selection_mode}`",
        f"- target dataset indices: `{args.target_dataset_indices}`",
        "",
        "## Sampling",
        f"- EMA weights: `{not args.no_ema}`",
        f"- sampler: `{'DDIM' if args.use_ddim else 'full DDPM'}`",
        f"- DDIM steps: `{args.num_ddim_steps}`",
        f"- DDIM eta: `{args.ddim_eta}`",
        f"- generation batch size cap: `{args.generation_batch_size}`",
        "",
        "## Rendering",
        f"- native generated tile size: `{native_size}`",
        f"- rendered tile size: `{rendered_size}`",
        f"- input gap px: `{args.input_gap_px}`",
        f"- sep width px: `{args.sep_width}`",
        f"- sep color: `{args.sep_color}`",
    ]
    with (args.outdir / "notes.md").open("w") as f:
        f.write("\n".join(notes) + "\n")


def main():
    args = parse_args()
    if args.run_name is None:
        args.run_name = f"{args.config.stem}_icoa_visual_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if args.num_bases <= 0:
        raise ValueError("--num_bases must be > 0.")
    if args.num_samples_per_image <= 0:
        raise ValueError("--num_samples_per_image must be > 0.")
    if args.generation_batch_size <= 0:
        raise ValueError("--generation_batch_size must be > 0.")
    args.outdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)
    sep_color = parse_rgb(args.sep_color)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_visual_model_from_config(
        args.config,
        args.ckpt,
        device,
        disable_config_unet_ckpt=bool(args.disable_config_unet_ckpt),
    )
    dataset, _ = load_datamodule(
        args.config,
        args.split,
        num_workers=args.num_workers,
        batch_size=args.image_batch_size,
        shuffle_override=False,
    )
    dataset_indices = choose_dataset_indices(len(dataset), args)

    real_images = []
    labels = []
    for dataset_index in dataset_indices:
        sample = dataset[int(dataset_index)]
        real_images.append(image_to_chw(extract_image(sample)))
        labels.append(extract_label(sample))
    real_images_t = torch.stack(real_images, dim=0).float()

    group_logits = infer_group_logits(model, real_images_t, device)
    generated = generate_sample_w_concept(model, group_logits, args)

    tile_px = None if args.native_tile else int(args.tile_px)
    strip_rows = []
    selected_rows = []
    strips_dir = args.outdir / "strips"
    strips_dir.mkdir(parents=True, exist_ok=True)
    native_size = tuple(int(x) for x in generated.shape[-2:])
    rendered_size = None
    for row_idx, dataset_index in enumerate(dataset_indices):
        real_pil = tensor_to_pil(real_images_t[row_idx], tile_px=tile_px)
        gen_pils = [tensor_to_pil(generated[row_idx, sample_idx], tile_px=tile_px) for sample_idx in range(generated.size(1))]
        strip = render_input_conditioned_strip(
            real_pil,
            gen_pils,
            input_gap_px=args.input_gap_px,
            sep_width=args.sep_width,
            sep_color=sep_color,
        )
        rendered_size = real_pil.size
        strip_path = strips_dir / f"r{row_idx:02d}_di{int(dataset_index)}.png"
        strip.save(strip_path)
        selected_rows.append(
            {
                "row_idx": row_idx,
                "dataset_index": int(dataset_index),
                "label": "" if labels[row_idx] is None else int(labels[row_idx]),
                "strip_path": str(strip_path),
            }
        )
        strip_rows.append(
            {
                "row_idx": row_idx,
                "dataset_index": int(dataset_index),
                "num_generated": int(generated.size(1)),
                "strip": strip,
            }
        )

    if not args.skip_grid:
        render_indexed_grid(
            strip_rows,
            args.outdir / "indexed_grid.png",
            input_gap_px=args.input_gap_px,
            sep_width=args.sep_width,
            sep_color=sep_color,
        )

    write_csv(
        args.outdir / "selected_bases.csv",
        selected_rows,
        ["row_idx", "dataset_index", "label", "strip_path"],
    )
    summary = {
        "run_name": args.run_name,
        "config": str(args.config),
        "ckpt": str(args.ckpt),
        "split": args.split,
        "num_rows": int(len(dataset_indices)),
        "num_samples_per_image": int(args.num_samples_per_image),
        "dataset_indices": [int(x) for x in dataset_indices],
        "native_tile_hw": list(native_size),
        "rendered_tile_wh": list(rendered_size) if rendered_size is not None else None,
        "strip_width": int(strip_rows[0]["strip"].size[0]) if strip_rows else None,
        "strip_height": int(strip_rows[0]["strip"].size[1]) if strip_rows else None,
        "sampler": "ddim" if args.use_ddim else "full_ddpm",
        "use_ema": not args.no_ema,
    }
    with (args.outdir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    write_notes(args, len(dataset_indices), native_size, rendered_size)

    if args.save_tensors:
        tensor_dir = args.outdir / "tensors"
        tensor_dir.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "real_images": to_unit_range(real_images_t.detach().cpu()),
                "generated_images": generated.detach().cpu(),
                "group_logits": group_logits.detach().cpu(),
                "dataset_indices": torch.as_tensor(dataset_indices, dtype=torch.long),
                "labels": labels,
                "summary": summary,
            },
            tensor_dir / "icoa_visual_samples.pt",
        )

    print(f"Wrote ICOA visual outputs to {args.outdir}")


if __name__ == "__main__":
    main()
