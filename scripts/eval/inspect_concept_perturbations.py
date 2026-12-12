#!/usr/bin/env python3
import argparse
import csv
import json
from datetime import datetime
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
    get_code_cache_posterior_mean,
    get_model_device,
    load_model_from_config,
    posterior_mean_from_group_logits,
    set_deterministic,
    to_unit_range,
    validate_concept_prediction_cache,
)


MED_PERTURBATIONS = [
    ("base", 0.0, "add"),
    ("+0.5", 0.5, "add"),
    ("+1.0", 1.0, "add"),
    ("+2.0", 2.0, "add"),
]

CAC_PERTURBATIONS = [
    ("base", 0.0, "add"),
    ("-0.5", -0.5, "add"),
    ("-2.0", -2.0, "add"),
    ("ablate", -20.0, "set"),
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate visual MED/CAC-style concept perturbation grids."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--code_cache_path", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--group_idx", type=int, default=0)
    parser.add_argument("--concept_indices", type=str, required=True)
    parser.add_argument("--num_bases", type=int, default=8)
    parser.add_argument("--base_pool_size", type=int, default=128)
    parser.add_argument("--base_pool_offset", type=int, default=0)
    parser.add_argument("--rank_by", type=str, choices=["posterior", "raw_logit"], default="posterior")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generation_batch_size", type=int, default=8)
    parser.add_argument("--num_ddim_steps", type=int, default=50)
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument("--tile_px", type=int, default=112)
    parser.add_argument("--no_ema", action="store_true")
    return parser.parse_args()


def parse_int_list(value):
    items = []
    for item in str(value).split(","):
        item = item.strip()
        if item:
            items.append(int(item))
    if not items:
        raise ValueError("Expected at least one concept index.")
    return items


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


def draw_text(draw, xy, text, fill=(0, 0, 0), font=None):
    draw.text(xy, text, fill=fill, font=font or ImageFont.load_default())


def save_labeled_grid(columns, row_records, title, column_labels, out_path, tile_px):
    font = ImageFont.load_default()
    label_width = 150
    title_height = 28
    header_height = 26
    pad = 8
    rows = len(row_records)
    cols = len(columns)
    width = label_width + cols * tile_px + (cols + 1) * pad
    height = title_height + header_height + rows * tile_px + (rows + 1) * pad
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)

    draw_text(draw, (pad, 7), title, font=font)
    header_y = title_height
    for col_idx, label in enumerate(column_labels):
        x = label_width + pad + col_idx * (tile_px + pad)
        draw_text(draw, (x, header_y + 6), label, font=font)

    for row_idx, record in enumerate(row_records):
        y = title_height + header_height + pad + row_idx * (tile_px + pad)
        row_label = (
            f"r{row_idx} rank {record['pool_rank']}\n"
            f"cache {record['cache_index']}\n"
            f"p {record['posterior_score']:.3f}"
        )
        draw_text(draw, (pad, y + 4), row_label, font=font)
        for col_idx, images in enumerate(columns):
            x = label_width + pad + col_idx * (tile_px + pad)
            tile = tensor_to_pil(images[row_idx], tile_px)
            canvas.paste(tile, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def select_base_indices(concept_cache, posterior, group_idx, concept_idx, args):
    raw_logits = concept_cache["group_logits"].float()
    scores = raw_logits[:, group_idx, concept_idx] if args.rank_by == "raw_logit" else posterior[:, group_idx, concept_idx]
    offset = int(args.base_pool_offset)
    if offset >= int(scores.numel()):
        raise ValueError(f"base_pool_offset={offset} leaves no candidates.")
    candidate_count = min(offset + int(args.base_pool_size), int(scores.numel()))
    pool_count = candidate_count - offset
    selected_count = min(int(args.num_bases), pool_count)
    ranked_scores, ranked_indices = torch.topk(scores, k=candidate_count, sorted=True)
    pool_scores = ranked_scores[offset:]
    pool_indices = ranked_indices[offset:]
    if selected_count < pool_count:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(args.seed) + group_idx * 1000 + concept_idx)
        sampled_offsets = torch.randperm(pool_count, generator=generator)[:selected_count]
        sampled_offsets, _ = sampled_offsets.sort()
    else:
        sampled_offsets = torch.arange(selected_count, dtype=torch.long)

    selected_indices = pool_indices[sampled_offsets].long()
    pool_ranks = sampled_offsets.long() + offset
    dataset_indices = concept_cache["dataset_indices"][selected_indices].long()
    raw_scores = raw_logits[selected_indices, group_idx, concept_idx]
    posterior_scores = posterior[selected_indices, group_idx, concept_idx]

    records = []
    for row_idx in range(selected_count):
        records.append(
            {
                "row": int(row_idx),
                "group_idx": int(group_idx),
                "concept_idx": int(concept_idx),
                "pool_rank": int(pool_ranks[row_idx].item()),
                "cache_index": int(selected_indices[row_idx].item()),
                "dataset_index": int(dataset_indices[row_idx].item()),
                "rank_score": float(pool_scores[sampled_offsets[row_idx]].item()),
                "posterior_score": float(posterior_scores[row_idx].item()),
                "raw_logit": float(raw_scores[row_idx].item()),
            }
        )
    return selected_indices, records


def apply_perturbation(base_logits, group_idx, concept_idx, value, mode):
    logits = base_logits.clone()
    if mode == "add":
        logits[:, group_idx, concept_idx] = logits[:, group_idx, concept_idx] + float(value)
    elif mode == "set":
        logits[:, group_idx, concept_idx] = float(value)
    else:
        raise ValueError(f"Unsupported perturbation mode: {mode}")
    return logits


@torch.no_grad()
def generate_columns(model, base_logits, posterior_config, group_idx, concept_idx, perturbations, args, noise_seed):
    columns = []
    model_device = get_model_device(model)
    for _, value, mode in perturbations:
        perturbed_logits = apply_perturbation(base_logits, group_idx, concept_idx, value, mode)
        codes = posterior_mean_from_group_logits(perturbed_logits, posterior_config).float()
        concept_cond = build_generation_conditioning(model, codes.to(model_device))
        set_deterministic(noise_seed)
        generated = generate_from_concept_code(
            model,
            codes,
            batch_size=args.generation_batch_size,
            return_raw=False,
            concept_cond=concept_cond,
            use_ddim=True,
            num_ddim_steps=args.num_ddim_steps,
            ddim_eta=args.ddim_eta,
            use_ema=not args.no_ema,
        )
        columns.append(generated.detach().cpu())
    return columns


def write_records(path, records):
    fields = [
        "run_name",
        "grid_type",
        "group_idx",
        "concept_idx",
        "row",
        "pool_rank",
        "cache_index",
        "dataset_index",
        "rank_score",
        "posterior_score",
        "raw_logit",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_notes(args, concept_indices, out_paths):
    notes = [
        f"# MED/CAC perturbation inspection: {args.run_name}",
        "",
        "## Inputs",
        f"- config: `{args.config}`",
        f"- checkpoint: `{args.ckpt}`",
        f"- code cache: `{args.code_cache_path}`",
        f"- group: `{args.group_idx}`",
        f"- concepts: `{', '.join(str(c) for c in concept_indices)}`",
        f"- num bases per concept: `{args.num_bases}`",
        f"- base selection: sample from top `{args.base_pool_size}` by `{args.rank_by}` after offset `{args.base_pool_offset}`",
        "",
        "## Randomness and generation",
        "- Code semantics: deterministic Dirichlet posterior mean decoded from cached group logits.",
        "- Pairing: each perturbation column resets the same RNG seed, so rows share DDIM noise across columns.",
        f"- DDIM: `{args.num_ddim_steps}` steps, eta `{args.ddim_eta}`.",
        f"- EMA weights: `{not args.no_ema}`.",
        "",
        "## Perturbations",
        "- MED columns: base, +0.5, +1.0, +2.0 on the selected concept logit.",
        "- CAC columns: base, -0.5, -2.0, logit set to -20 for ablation.",
        "",
        "## Visual inspection checklist",
        "- Check whether column 1 looks like a reasonable in-distribution sample.",
        "- Check where stronger perturbations begin to produce broken images.",
        "- Check whether any concept is fragile at low perturbation strengths.",
        "- For CAC, compare base vs ablate to see whether the concept visibly contributes.",
        "",
        "## Generated files",
    ]
    for path in out_paths:
        notes.append(f"- `{path.name}`")
    notes.extend(
        [
            "",
            "## Runtime notes",
            "- No embeddings, distances, or quantitative metrics were computed.",
            "- No automated visual anomaly judgment was applied.",
        ]
    )
    with open(args.outdir / "notes.md", "w") as f:
        f.write("\n".join(notes) + "\n")


def main():
    args = parse_args()
    if args.num_bases <= 0:
        raise ValueError("--num_bases must be > 0.")
    if args.base_pool_size <= 0:
        raise ValueError("--base_pool_size must be > 0.")
    if args.base_pool_offset < 0:
        raise ValueError("--base_pool_offset must be >= 0.")
    if args.generation_batch_size <= 0:
        raise ValueError("--generation_batch_size must be > 0.")
    if args.run_name is None:
        args.run_name = f"{args.config.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    args.outdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)

    concept_indices = parse_int_list(args.concept_indices)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_model_from_config(args.config, args.ckpt, device)
    concept_cache = torch.load(args.code_cache_path, map_location="cpu")
    validate_concept_prediction_cache(
        concept_cache,
        int(model.num_concept_groups),
        int(model.concepts_per_group),
    )
    if not 0 <= args.group_idx < int(concept_cache["num_groups"]):
        raise ValueError(f"group_idx={args.group_idx} is out of range.")
    for concept_idx in concept_indices:
        if not 0 <= concept_idx < int(concept_cache["concepts_per_group"]):
            raise ValueError(f"concept_idx={concept_idx} is out of range.")

    posterior = get_code_cache_posterior_mean(concept_cache).float()
    posterior_config = concept_cache["posterior_config"]
    all_records = []
    out_paths = []

    for concept_idx in tqdm(concept_indices, desc="Concept grids"):
        selected_indices, row_records = select_base_indices(
            concept_cache,
            posterior,
            args.group_idx,
            concept_idx,
            args,
        )
        base_logits = concept_cache["group_logits"][selected_indices].float()
        med_seed = int(args.seed) + 10000 + args.group_idx * 1000 + concept_idx
        cac_seed = int(args.seed) + 20000 + args.group_idx * 1000 + concept_idx

        med_columns = generate_columns(
            model,
            base_logits,
            posterior_config,
            args.group_idx,
            concept_idx,
            MED_PERTURBATIONS,
            args,
            med_seed,
        )
        med_path = args.outdir / f"med_concept_{concept_idx:02d}.png"
        save_labeled_grid(
            med_columns,
            row_records,
            f"{args.run_name} g{args.group_idx} c{concept_idx} MED",
            [label for label, _, _ in MED_PERTURBATIONS],
            med_path,
            args.tile_px,
        )
        out_paths.append(med_path)

        cac_columns = generate_columns(
            model,
            base_logits,
            posterior_config,
            args.group_idx,
            concept_idx,
            CAC_PERTURBATIONS,
            args,
            cac_seed,
        )
        cac_path = args.outdir / f"cac_concept_{concept_idx:02d}.png"
        save_labeled_grid(
            cac_columns,
            row_records,
            f"{args.run_name} g{args.group_idx} c{concept_idx} CAC",
            [label for label, _, _ in CAC_PERTURBATIONS],
            cac_path,
            args.tile_px,
        )
        out_paths.append(cac_path)

        for grid_type in ("med", "cac"):
            for record in row_records:
                all_records.append(
                    {
                        "run_name": args.run_name,
                        "grid_type": grid_type,
                        **record,
                    }
                )

    write_records(args.outdir / "selected_bases.csv", all_records)
    with open(args.outdir / "summary.json", "w") as f:
        json.dump(
            {
                "run_name": args.run_name,
                "config": str(args.config),
                "ckpt": str(args.ckpt),
                "code_cache_path": str(args.code_cache_path),
                "group_idx": int(args.group_idx),
                "concept_indices": [int(c) for c in concept_indices],
                "num_bases": int(args.num_bases),
                "base_pool_size": int(args.base_pool_size),
                "base_pool_offset": int(args.base_pool_offset),
                "rank_by": args.rank_by,
                "seed": int(args.seed),
                "num_ddim_steps": int(args.num_ddim_steps),
                "ddim_eta": float(args.ddim_eta),
                "use_ema": not args.no_ema,
                "files": [str(path) for path in out_paths],
            },
            f,
            indent=2,
        )
    write_notes(args, concept_indices, out_paths)


if __name__ == "__main__":
    main()
