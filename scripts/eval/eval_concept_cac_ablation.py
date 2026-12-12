#!/usr/bin/env python3
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.eval_utils import (
    build_generation_conditioning,
    encode_images_with_clip,
    generate_from_concept_code,
    get_code_cache_posterior_mean,
    get_model_device,
    load_clip_model,
    load_model_from_config,
    posterior_alpha_from_group_logits,
    set_deterministic,
    to_unit_range,
    validate_concept_prediction_cache,
)


def _make_half_key(m):
    s = f"{float(m):g}".replace('.', 'p').replace('-', 'n')
    return f"half_{s}"


def resolve_cac_columns(args):
    include_control = not getattr(args, "no_control_column", False)
    csv = getattr(args, "half_multipliers", None)
    if csv is not None and str(csv).strip():
        multipliers = []
        for piece in str(csv).split(","):
            piece = piece.strip()
            if piece:
                multipliers.append(float(piece))
        cols = [("base", "base")]
        for m in multipliers:
            cols.append((f"x{m:g}", _make_half_key(m)))
        cols.append(("zero", "zero"))
        if include_control:
            cols.append(("ctrl-zero", "control_zero"))
        return cols, multipliers, include_control, False
    # Single-half mode: base, half and zero columns.
    cols = [("base", "base"), ("half", "half"), ("zero", "zero")]
    if include_control:
        cols.append(("ctrl-zero", "control_zero"))
    return cols, [float(getattr(args, "half_multiplier", 0.5))], include_control, True


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate CAC concept-ablation consistency with DINOv2 features."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--code_cache_path", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--target_group_indices", type=str, default=None)
    parser.add_argument("--target_concept_indices", type=str, default=None)
    parser.add_argument("--num_bases", type=int, default=8)
    parser.add_argument("--base_pool_size", type=int, default=128)
    parser.add_argument("--base_pool_offset", type=int, default=0)
    parser.add_argument("--rank_by", type=str, choices=["posterior", "raw_logit"], default="posterior")
    parser.add_argument(
        "--code_mode",
        type=str,
        choices=["posterior_mean", "dirichlet_sample"],
        default="posterior_mean",
        help="Use deterministic posterior means or one sampled code per selected posterior.",
    )
    parser.add_argument(
        "--control_pool_size",
        type=int,
        default=2,
        help="Sample the control concept from this many lowest-mass non-target concepts.",
    )
    parser.add_argument(
        "--half_multiplier",
        type=float,
        default=0.5,
        help="Multiplier for the single 'half' column (default 0.5). Ignored when --half_multipliers is set.",
    )
    parser.add_argument(
        "--half_multipliers",
        type=str,
        default=None,
        help="Comma-separated multipliers for a sweep of partial-ablation columns. When given, replaces 'half' with one column per multiplier (keys 'half_<m>'). E.g. '0.5,0.25,0.1'.",
    )
    parser.add_argument(
        "--no_control_column",
        action="store_true",
        help="Drop the ctrl-zero column from rendering and metrics.",
    )
    parser.add_argument(
        "--fixed_noise",
        action="store_true",
        help="Use a single noise seed (--seed) for every (group, concept) target so that the same base image is rendered across all (g, c) rows. Useful for single-image multi-concept inspection.",
    )
    parser.add_argument(
        "--target_dataset_indices",
        type=str,
        default=None,
        help="Comma-separated explicit dataset_index values to use as bases (overrides posterior-rank selection). All listed indices must exist in the code cache. Order is preserved.",
    )
    parser.add_argument(
        "--strip_per_base",
        action="store_true",
        help="Save one bare-strip PNG per base (no labels) into a 'strips/' subdir, in addition to the composite grid. Use --no_composite_grid to skip the composite.",
    )
    parser.add_argument(
        "--no_composite_grid",
        action="store_true",
        help="Skip the multi-row composite grid PNG (useful with --strip_per_base).",
    )
    parser.add_argument(
        "--ctrl_gap_px",
        type=int,
        default=0,
        help="When >0, insert this many pixels of WHITE gap (instead of the gray sep_width) immediately before the ctrl-zero column in strip outputs. Visually separates the negative control from the sweep.",
    )
    parser.add_argument("--sep_width", type=int, default=2)
    parser.add_argument("--sep_color", type=str, default="220,220,220")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generation_batch_size", type=int, default=8)
    parser.add_argument("--num_ddim_steps", type=int, default=50)
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument("--tile_px", type=int, default=112)
    parser.add_argument("--no_ema", action="store_true")
    parser.add_argument("--skip_grids", action="store_true")
    parser.add_argument("--save_tensors", action="store_true")
    parser.add_argument(
        "--encoders",
        type=str,
        default="dinov2",
        help="Comma-separated image encoders to report: dinov2,clip.",
    )
    parser.add_argument(
        "--dinov2_model_name",
        type=str,
        default="facebook/dinov2-base",
        help="Hugging Face DINOv2 model name.",
    )
    parser.add_argument("--dinov2_batch_size", type=int, default=64)
    parser.add_argument(
        "--clip_model_name",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="Hugging Face CLIP model name or local alias.",
    )
    parser.add_argument("--clip_batch_size", type=int, default=128)
    parser.add_argument(
        "--allow_encoder_downloads",
        action="store_true",
        help="Allow Hugging Face downloads if DINOv2 or CLIP is not cached.",
    )
    return parser.parse_args()


def parse_optional_indices(value, upper_bound):
    if value is None:
        return list(range(int(upper_bound)))
    indices = []
    for item in str(value).split(","):
        item = item.strip()
        if item:
            idx = int(item)
            if not 0 <= idx < int(upper_bound):
                raise ValueError(f"Index {idx} is out of range 0..{int(upper_bound) - 1}.")
            indices.append(idx)
    if not indices:
        raise ValueError("Expected at least one index.")
    return indices


def parse_encoder_list(value):
    encoders = []
    for item in str(value).split(","):
        encoder = item.strip().lower()
        if not encoder:
            continue
        if encoder not in {"dinov2", "clip"}:
            raise ValueError(f"Unsupported encoder: {encoder}")
        if encoder not in encoders:
            encoders.append(encoder)
    if not encoders:
        raise ValueError("Expected at least one encoder.")
    return encoders


def as_row_indices(concept_indices, batch_size, device):
    indices = torch.as_tensor(concept_indices, dtype=torch.long, device=device)
    if indices.dim() == 0:
        indices = indices.repeat(int(batch_size))
    indices = indices.view(-1)
    if indices.numel() != int(batch_size):
        raise ValueError("concept_indices must be scalar or match batch size.")
    return indices


def apply_probability_intervention(codes, group_idx, concept_indices, multiplier):
    edited = codes.clone().float()
    batch_size = int(edited.size(0))
    row_indices = torch.arange(batch_size, device=edited.device)
    concept_indices = as_row_indices(concept_indices, batch_size, edited.device)
    edited[row_indices, int(group_idx), concept_indices] *= float(multiplier)
    group = edited[:, int(group_idx), :]
    group_sums = group.sum(dim=-1, keepdim=True)
    if bool((group_sums <= 1e-8).any()):
        raise ValueError("Probability intervention collapsed a group to zero mass.")
    edited[:, int(group_idx), :] = group / group_sums
    return edited


def cosine_direction_consistency(directions):
    directions = torch.as_tensor(directions, dtype=torch.float32)
    if directions.size(0) <= 1:
        return None
    directions = F.normalize(directions, dim=-1)
    sims = directions.matmul(directions.t())
    upper = sims[torch.triu(torch.ones_like(sims, dtype=torch.bool), diagonal=1)]
    return float(upper.mean().item())


def sample_posterior_codes_from_logits(group_logits, posterior_config, seed):
    alpha = posterior_alpha_from_group_logits(group_logits, posterior_config).float()
    flat_alpha = alpha.reshape(-1, alpha.size(-1))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        sampled = torch.distributions.Dirichlet(flat_alpha).sample()
    return sampled.view_as(alpha).float()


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


def save_strip_per_base(columns, column_keys, ctrl_key, row_records, out_dir, file_prefix, tile_px,
                        sep_width=2, sep_color=(220, 220, 220), ctrl_gap_px=0):
    """Save one bare-strip PNG per base.

    columns:      list of [N, C, H, W] tensors aligned with column_keys
    column_keys:  list of intervention key strings ("base", "half_*", "zero", "control_zero")
    ctrl_key:     intervention key that should be visually separated (typically "control_zero")
    row_records:  metadata per base; index into columns is row_idx
    out_dir:      directory to write strips into
    file_prefix:  filename prefix; full filename becomes "<prefix>_di<dataset_index>.png"
    sep_width:    gray separator width within sweep section
    ctrl_gap_px:  WHITE gap inserted before the ctrl column. 0 means use sep_width like the others.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    n_cols = len(columns)
    if n_cols == 0:
        return
    ctrl_idx = None
    if ctrl_gap_px and ctrl_gap_px > 0 and ctrl_key in column_keys:
        ctrl_idx = column_keys.index(ctrl_key)
    use_gap = ctrl_idx is not None and 0 < ctrl_idx < n_cols
    if use_gap:
        sweep_n = ctrl_idx
        ctrl_n = n_cols - ctrl_idx
        w_sweep = sweep_n * tile_px + max(0, sweep_n - 1) * sep_width
        w_ctrl = ctrl_n * tile_px + max(0, ctrl_n - 1) * sep_width
        width = w_sweep + ctrl_gap_px + w_ctrl
    else:
        width = n_cols * tile_px + max(0, n_cols - 1) * sep_width
        sweep_n = n_cols
        w_sweep = width
    height = tile_px

    n_rows = len(row_records)
    for row_idx in range(n_rows):
        canvas = Image.new("RGB", (width, height), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        # Fill sweep area with separator color so 2px sweep gaps render gray.
        if w_sweep > 0:
            draw.rectangle([0, 0, w_sweep - 1, height - 1], fill=sep_color)
        if use_gap:
            ctrl_x_start = w_sweep + ctrl_gap_px
            ctrl_x_end = ctrl_x_start + (n_cols - ctrl_idx) * tile_px + max(0, n_cols - ctrl_idx - 1) * sep_width
            draw.rectangle([ctrl_x_start, 0, ctrl_x_end - 1, height - 1], fill=sep_color)
        x = 0
        for col_idx, column_images in enumerate(columns):
            if use_gap and col_idx == ctrl_idx:
                x = w_sweep + ctrl_gap_px
            canvas.paste(tensor_to_pil(column_images[row_idx], tile_px), (x, 0))
            x += tile_px + sep_width
        ds_idx = row_records[row_idx].get("dataset_index", row_idx)
        out_path = out_dir / f"{file_prefix}_di{ds_idx}_row{row_idx}.png"
        canvas.save(out_path)


def save_labeled_grid(columns, row_records, title, column_labels, out_path, tile_px,
                      sep_width=2, sep_color=(220, 220, 220)):
    font = ImageFont.load_default()
    label_width = 168
    title_height = 28
    header_height = 26
    margin = 8
    rows = len(row_records)
    cols = len(columns)
    grid_w = cols * tile_px + max(0, cols - 1) * sep_width
    grid_h = rows * tile_px + max(0, rows - 1) * sep_width
    width = label_width + grid_w + 2 * margin
    height = title_height + header_height + grid_h + 2 * margin
    canvas = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((margin, 7), title, fill=(0, 0, 0), font=font)

    grid_x0 = label_width + margin
    grid_y0 = title_height + header_height + margin

    for col_idx, label in enumerate(column_labels):
        x = grid_x0 + col_idx * (tile_px + sep_width)
        draw.text((x, title_height + 6), label, fill=(0, 0, 0), font=font)

    # Fill the tile-area background with the separator color so the gaps between
    # tiles render as thin gray lines.
    draw.rectangle([grid_x0, grid_y0, grid_x0 + grid_w, grid_y0 + grid_h], fill=sep_color)

    for row_idx, record in enumerate(row_records):
        y = grid_y0 + row_idx * (tile_px + sep_width)
        label = (
            f"r{row_idx} rank {record['pool_rank']}\n"
            f"p {record['posterior_score']:.3f}\n"
            f"ctrl c{record['control_concept_idx']} p {record['control_code_score']:.3f}"
        )
        draw.text((margin, y + 4), label, fill=(0, 0, 0), font=font)
        for col_idx, images in enumerate(columns):
            x = grid_x0 + col_idx * (tile_px + sep_width)
            canvas.paste(tensor_to_pil(images[row_idx], tile_px), (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def load_dinov2_model(model_name, device, local_files_only=True):
    try:
        from transformers import AutoImageProcessor, AutoModel
    except Exception as exc:
        raise RuntimeError("Transformers DINOv2 support is required but could not be imported.") from exc
    try:
        processor = AutoImageProcessor.from_pretrained(model_name, local_files_only=local_files_only)
        model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only)
    except Exception as exc:
        source = "local Hugging Face cache" if local_files_only else "Hugging Face"
        raise RuntimeError(f"Could not load DINOv2 model {model_name!r} from {source}.") from exc
    return model.eval().to(device).float(), processor


def preprocess_for_dinov2(processor, images):
    images = to_unit_range(images).detach().cpu()
    if images.size(1) == 1:
        images = images.repeat(1, 3, 1, 1)
    inputs = processor(images=list(images), return_tensors="pt", do_rescale=False)
    return inputs["pixel_values"]


@torch.no_grad()
def encode_images_with_dinov2(model, processor, images, device, batch_size):
    features = []
    for start in range(0, images.size(0), int(batch_size)):
        batch = images[start : start + int(batch_size)]
        pixel_values = preprocess_for_dinov2(processor, batch).to(device=device, dtype=torch.float32)
        outputs = model(pixel_values=pixel_values)
        feats = outputs.last_hidden_state[:, 0].float()
        features.append(F.normalize(feats, dim=-1))
    return torch.cat(features, dim=0)


def load_encoders(args, device):
    encoders = {}
    encoder_names = parse_encoder_list(args.encoders)
    if "dinov2" in encoder_names:
        model, processor = load_dinov2_model(
            args.dinov2_model_name,
            device,
            local_files_only=not bool(args.allow_encoder_downloads),
        )
        encoders["dinov2"] = {
            "model": model,
            "processor": processor,
            "batch_size": int(args.dinov2_batch_size),
        }
    if "clip" in encoder_names:
        model, processor = load_clip_model(
            args.clip_model_name,
            device,
            local_files_only=not bool(args.allow_encoder_downloads),
        )
        encoders["clip"] = {
            "model": model,
            "processor": processor,
            "batch_size": int(args.clip_batch_size),
        }
    return encoders


@torch.no_grad()
def encode_with_named_encoder(encoder_name, encoder_payload, images, device):
    if encoder_name == "dinov2":
        return encode_images_with_dinov2(
            encoder_payload["model"],
            encoder_payload["processor"],
            images,
            device,
            batch_size=encoder_payload["batch_size"],
        ).detach().cpu()
    if encoder_name == "clip":
        return encode_images_with_clip(
            encoder_payload["model"],
            encoder_payload["processor"],
            images,
            device,
            batch_size=encoder_payload["batch_size"],
        ).detach().cpu()
    raise ValueError(f"Unsupported encoder: {encoder_name}")


def select_base_indices(concept_cache, posterior, group_idx, concept_idx, args):
    raw_logits = concept_cache["group_logits"].float()
    # Explicit override path: use the specified dataset_indices verbatim, in order.
    target_csv = getattr(args, "target_dataset_indices", None)
    if target_csv is not None and str(target_csv).strip():
        target_dis = [int(x) for x in str(target_csv).split(",") if x.strip()]
        cache_ds = concept_cache["dataset_indices"]
        ds_to_cache = {int(d.item()): i for i, d in enumerate(cache_ds)}
        missing = [d for d in target_dis if d not in ds_to_cache]
        if missing:
            raise ValueError(f"target_dataset_indices not found in code cache: {missing}")
        selected_indices = torch.tensor([ds_to_cache[d] for d in target_dis], dtype=torch.long)
        rows = []
        for row_idx, (cache_idx, ds_idx) in enumerate(zip(selected_indices.tolist(), target_dis)):
            rows.append(
                {
                    "row": int(row_idx),
                    "group_idx": int(group_idx),
                    "concept_idx": int(concept_idx),
                    "pool_rank": -1,
                    "cache_index": int(cache_idx),
                    "dataset_index": int(ds_idx),
                    "rank_score": float(posterior[cache_idx, group_idx, concept_idx].item()),
                    "posterior_score": float(posterior[cache_idx, group_idx, concept_idx].item()),
                    "raw_logit": float(raw_logits[cache_idx, group_idx, concept_idx].item()),
                }
            )
        return selected_indices, rows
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
    posterior_scores = posterior[selected_indices, group_idx, concept_idx]
    raw_scores = raw_logits[selected_indices, group_idx, concept_idx]
    rows = []
    for row_idx in range(selected_count):
        rows.append(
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
    return selected_indices, rows


def build_base_codes(concept_cache, posterior, selected_indices, group_idx, concept_idx, args):
    if args.code_mode == "posterior_mean":
        return posterior[selected_indices].float()
    if args.code_mode == "dirichlet_sample":
        group_logits = concept_cache["group_logits"][selected_indices].float()
        return sample_posterior_codes_from_logits(
            group_logits,
            concept_cache["posterior_config"],
            seed=int(args.seed) + 40000 + int(group_idx) * 1000 + int(concept_idx),
        )
    raise ValueError(f"Unsupported code_mode: {args.code_mode}")


def choose_control_concepts(base_codes, group_idx, target_concept_idx, control_pool_size, seed):
    group = base_codes[:, int(group_idx), :].float()
    batch_size, concepts_per_group = group.shape
    adjusted = group.clone()
    adjusted[:, int(target_concept_idx)] = float("inf")
    pool_size = min(max(1, int(control_pool_size)), concepts_per_group - 1)
    bottom = torch.topk(adjusted, k=pool_size, dim=-1, largest=False, sorted=True).indices
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    choices = torch.randint(0, pool_size, (batch_size,), generator=generator)
    return bottom[torch.arange(batch_size), choices].long()


def choose_second_high_control_concepts(base_codes, group_idx, target_concept_idx):
    group = base_codes[:, int(group_idx), :].float()
    _, concepts_per_group = group.shape
    if concepts_per_group <= 1:
        raise ValueError("second-high control requires at least two concepts in the group.")
    adjusted = group.clone()
    adjusted[:, int(target_concept_idx)] = float("-inf")
    return adjusted.argmax(dim=-1).long()


def build_intervention_codes(base_codes, group_idx, concept_idx, control_indices, multipliers, include_control, legacy_single_half=False):
    batch_size = int(base_codes.size(0))
    target = torch.full((batch_size,), int(concept_idx), dtype=torch.long)
    interventions = {"base": base_codes.clone().float()}
    if legacy_single_half and len(multipliers) == 1:
        interventions["half"] = apply_probability_intervention(base_codes, group_idx, target, multiplier=float(multipliers[0]))
    else:
        for m in multipliers:
            interventions[_make_half_key(m)] = apply_probability_intervention(base_codes, group_idx, target, multiplier=float(m))
    interventions["zero"] = apply_probability_intervention(base_codes, group_idx, target, multiplier=0.0)
    if include_control:
        interventions["control_zero"] = apply_probability_intervention(base_codes, group_idx, control_indices, multiplier=0.0)
    return interventions


@torch.no_grad()
def generate_for_codes(model, codes, args, noise_seed):
    set_deterministic(noise_seed)
    model_device = get_model_device(model)
    concept_cond = build_generation_conditioning(model, codes.to(model_device))
    return generate_from_concept_code(
        model,
        codes,
        batch_size=args.generation_batch_size,
        return_raw=False,
        concept_cond=concept_cond,
        use_ddim=True,
        num_ddim_steps=args.num_ddim_steps,
        ddim_eta=args.ddim_eta,
        use_ema=not args.no_ema,
    ).detach().cpu()


def summarize_ablation(base_features, edited_features, eps=1e-8):
    diffs = base_features.float() - edited_features.float()
    magnitudes = torch.linalg.norm(diffs, dim=-1)
    valid = magnitudes > float(eps)
    directions = diffs[valid] / magnitudes[valid, None].clamp_min(float(eps))
    consistency = cosine_direction_consistency(directions) if int(valid.sum().item()) > 1 else None
    return {
        "valid_count": int(valid.sum().item()),
        "mean_magnitude": normalize_float(magnitudes.mean().item()),
        "median_magnitude": normalize_float(magnitudes.median().item()),
        "std_magnitude": normalize_float(magnitudes.std(unbiased=False).item()),
        "direction_consistency": normalize_float(consistency),
    }


def normalize_float(value):
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_notes(args, group_indices, concept_indices, num_pngs):
    notes = [
        f"# CAC ablation evaluation: {args.run_name}",
        "",
        "## Inputs",
        f"- config: `{args.config}`",
        f"- checkpoint: `{args.ckpt}`",
        f"- code cache: `{args.code_cache_path}`",
        f"- groups: `{', '.join(str(x) for x in group_indices)}`",
        f"- concepts per group: `{', '.join(str(x) for x in concept_indices)}`",
        f"- bases per concept: `{args.num_bases}`",
        f"- base selection: sample from top `{args.base_pool_size}` by `{args.rank_by}` after offset `{args.base_pool_offset}`",
        f"- code mode: `{args.code_mode}`",
        "",
        "## Intervention",
        "- Probability-space group-simplex edits, not logit edits.",
        "- Columns: base, halve target concept probability, zero target concept probability, zero a sampled low-mass non-target concept.",
        f"- Control concept sampled from bottom `{args.control_pool_size}` non-target probabilities per row.",
        "- Each column resets the same RNG seed, so rows share DDIM noise across columns.",
        f"- DDIM: `{args.num_ddim_steps}` steps, eta `{args.ddim_eta}`.",
        f"- EMA weights: `{not args.no_ema}`.",
        "",
        "## Metrics",
        f"- Encoders: `{args.encoders}`.",
        "- DINOv2 features are L2-normalized CLS embeddings; CLIP features are L2-normalized image embeddings.",
        "- Direction is `f(base) - f(edited)`.",
        "- Direction consistency is mean off-diagonal cosine among per-row directions for a concept.",
        "- Magnitude is mean L2 distance between base and edited features.",
        "",
        "## Outputs",
        f"- PNG grids: `{num_pngs}`",
        "- `per_concept_metrics.csv`",
        "- `selected_bases.csv`",
        "- `summary.json`",
    ]
    with open(args.outdir / "notes.md", "w") as f:
        f.write("\n".join(notes) + "\n")


def summarize_overall(metric_rows, group_indices):
    summary = {}
    encoder_names = sorted({row["encoder"] for row in metric_rows})
    for encoder_name in encoder_names:
        summary[encoder_name] = summarize_overall_for_encoder(
            [row for row in metric_rows if row["encoder"] == encoder_name],
            group_indices,
        )
    return summary


def summarize_overall_for_encoder(metric_rows, group_indices):
    summary = {}
    interventions_present = []
    seen = set()
    for row in metric_rows:
        name = row["intervention"]
        if name not in seen:
            seen.add(name)
            interventions_present.append(name)
    for intervention in interventions_present:
        rows = [row for row in metric_rows if row["intervention"] == intervention]
        summary[intervention] = {
            "mean_direction_consistency": normalize_float(np.mean([row["direction_consistency"] for row in rows if row["direction_consistency"] is not None]) if any(row["direction_consistency"] is not None for row in rows) else None),
            "mean_magnitude": normalize_float(np.mean([row["mean_magnitude"] for row in rows])),
            "median_magnitude": normalize_float(np.median([row["mean_magnitude"] for row in rows])),
        }
        per_group = {}
        for group_idx in group_indices:
            group_rows = [row for row in rows if row["group_idx"] == int(group_idx)]
            if not group_rows:
                continue
            per_group[str(group_idx)] = {
                "mean_direction_consistency": normalize_float(np.mean([row["direction_consistency"] for row in group_rows if row["direction_consistency"] is not None]) if any(row["direction_consistency"] is not None for row in group_rows) else None),
                "mean_magnitude": normalize_float(np.mean([row["mean_magnitude"] for row in group_rows])),
            }
        summary[intervention]["per_group"] = per_group
    if "zero" in summary and "control_zero" in summary:
        summary["zero_minus_control_mean_magnitude"] = normalize_float(
            summary["zero"]["mean_magnitude"] - summary["control_zero"]["mean_magnitude"]
        )
    return summary


def main():
    args = parse_args()
    if args.run_name is None:
        args.run_name = f"{args.config.stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if args.num_bases <= 0:
        raise ValueError("--num_bases must be > 0.")
    if args.base_pool_size <= 0:
        raise ValueError("--base_pool_size must be > 0.")
    if args.control_pool_size <= 0:
        raise ValueError("--control_pool_size must be > 0.")
    args.outdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)

    cac_columns, cac_multipliers, cac_include_control, cac_legacy_single_half = resolve_cac_columns(args)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_model_from_config(args.config, args.ckpt, device)
    concept_cache = torch.load(args.code_cache_path, map_location="cpu")
    validate_concept_prediction_cache(
        concept_cache,
        int(model.num_concept_groups),
        int(model.concepts_per_group),
    )
    num_groups = int(concept_cache["num_groups"])
    concepts_per_group = int(concept_cache["concepts_per_group"])
    group_indices = parse_optional_indices(args.target_group_indices, num_groups)
    concept_indices = parse_optional_indices(args.target_concept_indices, concepts_per_group)
    posterior = get_code_cache_posterior_mean(concept_cache).float()

    encoders = load_encoders(args, device)

    metric_rows = []
    selected_rows = []
    tensor_payload = {}
    png_count = 0

    for group_idx in tqdm(group_indices, desc="Groups"):
        for concept_idx in tqdm(concept_indices, desc=f"Group {group_idx} concepts", leave=False):
            selected_indices, row_records = select_base_indices(
                concept_cache,
                posterior,
                group_idx,
                concept_idx,
                args,
            )
            base_codes = build_base_codes(
                concept_cache,
                posterior,
                selected_indices,
                group_idx,
                concept_idx,
                args,
            )
            control_indices = choose_control_concepts(
                base_codes,
                group_idx,
                concept_idx,
                args.control_pool_size,
                seed=int(args.seed) + 30000 + group_idx * 1000 + concept_idx,
            )
            for row_idx, control_idx in enumerate(control_indices.tolist()):
                row_records[row_idx]["base_code_score"] = float(
                    base_codes[row_idx, group_idx, concept_idx].item()
                )
                row_records[row_idx]["control_concept_idx"] = int(control_idx)
                row_records[row_idx]["control_code_score"] = float(
                    base_codes[row_idx, group_idx, control_idx].item()
                )

            intervention_codes = build_intervention_codes(
                base_codes,
                group_idx,
                concept_idx,
                control_indices,
                multipliers=cac_multipliers,
                include_control=cac_include_control,
                legacy_single_half=cac_legacy_single_half,
            )
            if args.fixed_noise:
                noise_seed = int(args.seed)
            else:
                noise_seed = int(args.seed) + 50000 + group_idx * 1000 + concept_idx
            generated = {}
            for _, key in cac_columns:
                generated[key] = generate_for_codes(model, intervention_codes[key], args, noise_seed)

            ordered_images = torch.cat([generated[key] for _, key in cac_columns], dim=0)
            selected_count = int(base_codes.size(0))
            split_features_by_encoder = {}
            for encoder_name, encoder_payload in encoders.items():
                features = encode_with_named_encoder(
                    encoder_name,
                    encoder_payload,
                    ordered_images,
                    device,
                )
                split_features = {}
                offset = 0
                for _, key in cac_columns:
                    split_features[key] = features[offset : offset + selected_count]
                    offset += selected_count
                split_features_by_encoder[encoder_name] = split_features

                for _, key in cac_columns:
                    if key == "base":
                        continue
                    summary = summarize_ablation(split_features["base"], split_features[key])
                    metric_rows.append(
                        {
                            "encoder": encoder_name,
                            "group_idx": int(group_idx),
                            "concept_idx": int(concept_idx),
                            "flat_concept_id": int(group_idx) * concepts_per_group + int(concept_idx),
                            "intervention": key,
                            **summary,
                        }
                    )

            for record in row_records:
                selected_rows.append(
                    {
                        "group_idx": int(group_idx),
                        "concept_idx": int(concept_idx),
                        **record,
                    }
                )

            if not args.skip_grids and not args.no_composite_grid:
                grid_path = args.outdir / f"cac_g{group_idx:02d}_c{concept_idx:02d}.png"
                save_labeled_grid(
                    [generated[key] for _, key in cac_columns],
                    row_records,
                    f"{args.run_name} g{group_idx} c{concept_idx} CAC",
                    [label for label, _ in cac_columns],
                    grid_path,
                    args.tile_px,
                )
                png_count += 1

            if args.strip_per_base and not args.skip_grids:
                strip_dir = args.outdir / "strips"
                sep_color = tuple(int(x.strip()) for x in args.sep_color.split(","))
                save_strip_per_base(
                    [generated[key] for _, key in cac_columns],
                    [key for _, key in cac_columns],
                    "control_zero",
                    row_records,
                    strip_dir,
                    f"g{group_idx:02d}_c{concept_idx:02d}",
                    args.tile_px,
                    sep_width=int(args.sep_width),
                    sep_color=sep_color,
                    ctrl_gap_px=int(args.ctrl_gap_px),
                )

            if args.save_tensors:
                tensor_payload[f"g{group_idx:02d}_c{concept_idx:02d}"] = {
                    "selected_cache_indices": selected_indices.cpu(),
                    "base_codes": base_codes.cpu(),
                    "control_indices": control_indices.cpu(),
                    "generated_images": {
                        key: generated[key].cpu()
                        for _, key in cac_columns
                    },
                    "features": {
                        encoder_name: {
                            key: value.cpu()
                            for key, value in split_features.items()
                        }
                        for encoder_name, split_features in split_features_by_encoder.items()
                    },
                }

    metric_fields = [
        "encoder",
        "group_idx",
        "concept_idx",
        "flat_concept_id",
        "intervention",
        "valid_count",
        "mean_magnitude",
        "median_magnitude",
        "std_magnitude",
        "direction_consistency",
    ]
    write_csv(args.outdir / "per_concept_metrics.csv", metric_rows, metric_fields)
    selected_fields = [
        "group_idx",
        "concept_idx",
        "row",
        "pool_rank",
        "cache_index",
        "dataset_index",
        "rank_score",
        "posterior_score",
        "raw_logit",
        "base_code_score",
        "control_concept_idx",
        "control_code_score",
    ]
    write_csv(args.outdir / "selected_bases.csv", selected_rows, selected_fields)

    overall = summarize_overall(metric_rows, group_indices)
    with open(args.outdir / "summary.json", "w") as f:
        json.dump(
            {
                "run_name": args.run_name,
                "config": str(args.config),
                "ckpt": str(args.ckpt),
                "code_cache_path": str(args.code_cache_path),
                "group_indices": [int(x) for x in group_indices],
                "concept_indices": [int(x) for x in concept_indices],
                "num_bases": int(args.num_bases),
                "base_pool_size": int(args.base_pool_size),
                "base_pool_offset": int(args.base_pool_offset),
                "rank_by": args.rank_by,
                "code_mode": args.code_mode,
                "control_pool_size": int(args.control_pool_size),
                "half_multiplier": float(args.half_multiplier),
                "half_multipliers": [float(m) for m in cac_multipliers],
                "include_control_column": bool(cac_include_control),
                "cac_columns": [{"label": label, "key": key} for label, key in cac_columns],
                "seed": int(args.seed),
                "num_ddim_steps": int(args.num_ddim_steps),
                "ddim_eta": float(args.ddim_eta),
                "use_ema": not args.no_ema,
                "encoders": list(encoders.keys()),
                "dinov2_model_name": args.dinov2_model_name,
                "clip_model_name": args.clip_model_name,
                "overall": overall,
            },
            f,
            indent=2,
        )
    if args.save_tensors:
        tensor_dir = args.outdir / "tensors"
        tensor_dir.mkdir(parents=True, exist_ok=True)
        torch.save(tensor_payload, tensor_dir / "cac_ablation_features.pt")
    write_notes(args, group_indices, concept_indices, png_count)


if __name__ == "__main__":
    main()
