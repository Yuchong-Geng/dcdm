#!/usr/bin/env python3
import argparse
import gc
import json
from pathlib import Path
import sys

import numpy as np
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dcdm.utils import instantiate_from_config
from scripts.eval.eval_utils import (
    apply_deterministic_subset,
    get_eval_ema_scope,
    load_datamodule,
    set_deterministic,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Two modes: 'render' produces controlled x0-prediction image timelines "
            "(default); 'risk-gap' aggregates per-timestep "
            "latent x0-MSE across many samples and plots R(t) curves with shaded SEM bands."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("render", "risk-gap"),
        default="render",
        help="Output mode (default: render).",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1000,
        help="risk-gap only: number of test samples to aggregate over.",
    )
    parser.add_argument(
        "--num-seeds",
        type=int,
        default=4,
        help="risk-gap only: number of independent noise draws per (sample, t).",
    )
    parser.add_argument(
        "--inference-batch-size",
        type=int,
        default=64,
        help="risk-gap only: inference batch size (samples processed per loader iteration).",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        help="risk-gap only: dataset split to draw samples from (default: test).",
    )
    parser.add_argument(
        "--data-num-workers",
        type=int,
        default=2,
        help="risk-gap only: dataloader num_workers.",
    )
    parser.add_argument(
        "--no-ema",
        action="store_true",
        help="risk-gap only: disable EMA scope (default uses EMA weights when available).",
    )
    parser.add_argument(
        "--timesteps-stride",
        type=int,
        default=1,
        help=(
            "risk-gap only: stride over the model's full diffusion schedule. "
            "1 means evaluate every t (default); >1 thins for quick smoke-tests."
        ),
    )
    parser.add_argument("--baseline-config", type=Path, required=True, help="Baseline latent diffusion config.")
    parser.add_argument("--baseline-ckpt", type=Path, required=True, help="Baseline latent diffusion checkpoint.")
    parser.add_argument("--gm-config", type=Path, required=True, help="DCDM latent diffusion config.")
    parser.add_argument("--gm-ckpt", type=Path, required=True, help="DCDM latent diffusion checkpoint.")
    parser.add_argument(
        "--first-stage-ckpt",
        type=Path,
        required=True,
        help="Absolute path to the shared CIFAR-10 autoencoder checkpoint.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Path to the CIFAR-10 Hugging Face dataset root.",
    )
    parser.add_argument("--outdir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")
    parser.add_argument("--num-images", type=int, default=10, help="Number of train images to visualize.")
    parser.add_argument(
        "--dataset-indices",
        type=str,
        default=None,
        help="Optional comma-separated train-set indices to render in the provided order.",
    )
    parser.add_argument(
        "--input-cache",
        type=Path,
        default=None,
        help="Optional cached input image tensor/records from eval_input_conditioned_generation_preview.py.",
    )
    parser.add_argument(
        "--candidate-indices",
        type=str,
        default=None,
        help="Optional comma-separated candidate indices from --input-cache to render in the provided order.",
    )
    parser.add_argument(
        "--timesteps",
        type=str,
        default="999,875,750,625,500,375,250,125,0",
        help="Comma-separated diffusion timesteps to render.",
    )
    parser.add_argument(
        "--schedule-t-max",
        type=int,
        default=None,
        help="Optional max timestep for gamma-scheduled rendering. Requires schedule-t-min, schedule-num-points, and schedule-gamma.",
    )
    parser.add_argument(
        "--schedule-t-min",
        type=int,
        default=None,
        help="Optional min timestep for gamma-scheduled rendering.",
    )
    parser.add_argument(
        "--schedule-num-points",
        type=int,
        default=None,
        help="Optional number of raw points before rounding/uniquing for gamma-scheduled rendering.",
    )
    parser.add_argument(
        "--schedule-gamma",
        type=float,
        default=None,
        help="Optional gamma exponent for timestep scheduling.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for image sampling and noise.")
    parser.add_argument(
        "--baseline-label",
        type=str,
        default="Baseline",
        help="Row label for the baseline model.",
    )
    parser.add_argument(
        "--method-label",
        type=str,
        default="DCDM",
        help="Row label for the comparison method.",
    )
    parser.add_argument(
        "--figure-scale",
        type=float,
        default=1.5,
        help="Base subplot size multiplier for the saved grid.",
    )
    parser.add_argument(
        "--include-free-run-row",
        action="store_true",
        help="Add a comparison row for the method using a free-running reverse chain between displayed timesteps.",
    )
    parser.add_argument(
        "--free-run-label",
        type=str,
        default=None,
        help="Optional row label for the free-running comparison. Defaults to '<method label> (free-run)'.",
    )
    parser.add_argument(
        "--reference-position",
        type=str,
        choices=("left", "right"),
        default="left",
        help="Place the reference image at the left or right edge of each row.",
    )
    parser.add_argument(
        "--hide-reference",
        action="store_true",
        help="Render prediction timelines without the reference image column.",
    )
    parser.add_argument(
        "--hide-column-titles",
        action="store_true",
        help="Render the grid without timestep column titles.",
    )
    parser.add_argument(
        "--hide-row-labels",
        action="store_true",
        help="Render the grid without left-side row labels.",
    )
    parser.add_argument(
        "--save-individual-bars",
        action="store_true",
        help="Save each sample/method timeline row as a separate label-free PNG.",
    )
    return parser.parse_args()


def parse_timestep_list(spec):
    values = [int(part.strip()) for part in spec.split(",") if part.strip()]
    if not values:
        raise ValueError("timesteps must contain at least one integer.")
    return values


def parse_dataset_indices(spec):
    values = [int(part.strip()) for part in spec.split(",") if part.strip()]
    if not values:
        raise ValueError("dataset-indices must contain at least one integer.")
    return values


def build_gamma_schedule(t_max, t_min, num_points, gamma):
    if num_points is None or int(num_points) < 2:
        raise ValueError("schedule-num-points must be at least 2.")
    if t_max < t_min:
        raise ValueError("schedule-t-max must be >= schedule-t-min.")
    linspace = np.linspace(0.0, 1.0, int(num_points))
    ts = t_max - (t_max - t_min) * (linspace ** float(gamma))
    ts = np.round(ts).astype(int)
    ts = np.unique(ts)[::-1]
    return [int(t) for t in ts.tolist()]


def resolve_timesteps(args):
    schedule_args = (
        args.schedule_t_max,
        args.schedule_t_min,
        args.schedule_num_points,
        args.schedule_gamma,
    )
    if any(value is not None for value in schedule_args):
        if not all(value is not None for value in schedule_args):
            raise ValueError(
                "Gamma scheduling requires schedule-t-max, schedule-t-min, schedule-num-points, and schedule-gamma."
            )
        return build_gamma_schedule(
            args.schedule_t_max,
            args.schedule_t_min,
            args.schedule_num_points,
            args.schedule_gamma,
        )
    return parse_timestep_list(args.timesteps)


def ensure_device(device_str):
    if device_str == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_str)


def patch_model_config_paths(cfg, first_stage_ckpt):
    model_cfg = cfg["model"]
    params = model_cfg.get("init_args", model_cfg.get("params"))
    if params is None:
        raise KeyError("Model config is missing init_args/params.")

    first_stage_cfg = params["first_stage_config"]
    first_stage_params = first_stage_cfg.get("params", {})
    first_stage_params["ckpt_path"] = str(first_stage_ckpt)
    first_stage_cfg["params"] = first_stage_params

    if "ckpt_path" in params:
        params["ckpt_path"] = None
    if "unet_ckpt_path" in params and params["unet_ckpt_path"] is not None:
        params["unet_ckpt_path"] = None


def load_model(config_path, ckpt_path, first_stage_ckpt, device):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    patch_model_config_paths(cfg, first_stage_ckpt)
    model_cfg = cfg["model"]
    target = model_cfg.get("target") or model_cfg.get("class_path")
    params = dict(model_cfg.get("params", model_cfg.get("init_args", {})))

    model = instantiate_from_config({"target": target, "params": params})
    ckpt = torch.load(str(ckpt_path), map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    keys = list(state_dict.keys()) if isinstance(state_dict, dict) else []
    is_unet_only = bool(keys) and all(
        key.startswith("model.diffusion_model.") or key.startswith("diffusion_model.")
        for key in keys
    )
    if is_unet_only and hasattr(model, "_load_unet_from_ckpt"):
        model._load_unet_from_ckpt(str(ckpt_path), [])
    else:
        model.init_from_ckpt(str(ckpt_path))
    model = model.to(device).eval()
    return model


def tensor_to_bchw(image):
    if not torch.is_tensor(image):
        image = torch.as_tensor(image)
    image = image.float()
    if image.dim() == 3:
        if image.shape[0] in (1, 3):
            return image.unsqueeze(0)
        if image.shape[-1] in (1, 3):
            return image.permute(2, 0, 1).unsqueeze(0).contiguous()
    if image.dim() == 4:
        if image.shape[1] in (1, 3):
            return image.contiguous()
        if image.shape[-1] in (1, 3):
            return image.permute(0, 3, 1, 2).contiguous()
    raise ValueError(f"Could not infer image channel dimension from shape {tuple(image.shape)}.")


def to_unit_image(image_bchw):
    image = image_bchw.detach().cpu().float().clamp(-1.0, 1.0)
    image = ((image + 1.0) / 2.0).clamp(0.0, 1.0)
    image = image.squeeze(0).permute(1, 2, 0).numpy().astype(np.float32)
    return image


def build_batch_from_item(item):
    batch = {}
    for key, value in item.items():
        if torch.is_tensor(value):
            batch[key] = value.unsqueeze(0)
        else:
            batch[key] = [value]
    return batch


def prepare_image_tensor(batch, key, device):
    image = batch[key]
    return tensor_to_bchw(image).to(device)


@torch.inference_mode()
def run_latent_timeline(model, batch, timesteps, noise_bank):
    z, cond = model.get_input(batch, model.first_stage_key)
    outputs = []

    for timestep, noise in zip(timesteps, noise_bank):
        ts = torch.tensor([timestep], device=model.device, dtype=torch.long)
        noise = noise.to(model.device)
        z_noisy = model.q_sample(x_start=z, t=ts, noise=noise)
        eps_pred = model.apply_model(z_noisy, ts, cond)
        z0_pred = model.predict_start_from_noise(z_noisy, t=ts, noise=eps_pred)
        x0_pred = model.decode_first_stage(z0_pred)
        outputs.append(to_unit_image(x0_pred))

    return outputs


@torch.inference_mode()
def infer_gm_concept_code(model, batch, use_zero_code=False):
    image_bchw = prepare_image_tensor(batch, model.first_stage_key, model.device)

    if use_zero_code or getattr(model, "force_zero_concept_conditioning", False):
        group_probs = torch.zeros(
            (image_bchw.size(0), model.num_concept_groups, model.concepts_per_group),
            device=model.device,
            dtype=image_bchw.dtype,
        )
        concept_cond = model._zero_concept_cond(
            image_bchw.size(0), image_bchw.device, image_bchw.dtype
        )
    else:
        _, concept_logits = model.concept_classifier(image_bchw)
        group_logits = model._reshape_concept_groups(concept_logits)
        group_probs = model._grouped_posterior_mean(group_logits)
        concept_cond = model._build_concept_cond_from_probs(group_probs)
    return group_probs, concept_cond


@torch.inference_mode()
def run_gm_timeline(model, batch, timesteps, noise_bank, use_zero_code=False):
    image_bchw = prepare_image_tensor(batch, model.first_stage_key, model.device)
    encoder_posterior = model.encode_first_stage(image_bchw)
    z = model.get_first_stage_encoding(encoder_posterior).detach()
    concept_code, concept_cond = infer_gm_concept_code(
        model, batch, use_zero_code=use_zero_code
    )
    outputs = []

    for timestep, noise in zip(timesteps, noise_bank):
        ts = torch.tensor([timestep], device=model.device, dtype=torch.long)
        noise = noise.to(model.device)
        z_noisy = model.q_sample(x_start=z, y=concept_code, t=ts, noise=noise)
        eps_pred = model.shared_denoise_step(
            z_noisy, ts, y=concept_code, concept_cond=concept_cond
        )
        z0_pred = model.predict_start_from_noise(z_noisy, t=ts, noise=eps_pred, y=concept_code)
        x0_pred = model.decode_first_stage(z0_pred)
        outputs.append(to_unit_image(x0_pred))

    return outputs


@torch.inference_mode()
def run_gm_free_timeline(model, batch, timesteps, noise_bank, use_zero_code=False, chain_seed=None):
    if any(timesteps[idx] <= timesteps[idx + 1] for idx in range(len(timesteps) - 1)):
        raise ValueError("Free-running timelines require timesteps in strictly descending order.")

    image_bchw = prepare_image_tensor(batch, model.first_stage_key, model.device)
    encoder_posterior = model.encode_first_stage(image_bchw)
    z = model.get_first_stage_encoding(encoder_posterior).detach()
    concept_code, concept_cond = infer_gm_concept_code(
        model, batch, use_zero_code=use_zero_code
    )

    if chain_seed is not None:
        torch.manual_seed(int(chain_seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(chain_seed))

    start_t = timesteps[0]
    current_t = torch.tensor([start_t], device=model.device, dtype=torch.long)
    current = model.q_sample(
        x_start=z,
        y=concept_code,
        t=current_t,
        noise=noise_bank[0].to(model.device),
    )

    outputs = []
    for timestep_idx, timestep in enumerate(timesteps):
        ts = torch.tensor([timestep], device=model.device, dtype=torch.long)
        eps_pred = model.shared_denoise_step(
            current, ts, y=concept_code, concept_cond=concept_cond
        )
        z0_pred = model.predict_start_from_noise(current, t=ts, noise=eps_pred, y=concept_code)
        x0_pred = model.decode_first_stage(z0_pred)
        outputs.append(to_unit_image(x0_pred))

        if timestep_idx == len(timesteps) - 1:
            continue

        next_timestep = timesteps[timestep_idx + 1]
        for step in range(timestep, next_timestep, -1):
            step_ts = torch.tensor([step], device=model.device, dtype=torch.long)
            current = model.p_sample(
                current,
                concept_code,
                step_ts,
                clip_denoised=model.clip_denoised,
                concept_cond=concept_cond,
            )

    return outputs


def is_gm_model(model):
    return hasattr(model, "shared_denoise_step") and hasattr(model, "num_concept_groups")


@torch.inference_mode()
def run_model_timeline(model, batch, timesteps, noise_bank, force_zero_code=False):
    if is_gm_model(model):
        return run_gm_timeline(
            model,
            batch,
            timesteps,
            noise_bank,
            use_zero_code=force_zero_code or getattr(model, "force_zero_concept_conditioning", False),
        )
    return run_latent_timeline(model, batch, timesteps, noise_bank)


def _resize_uint8(image_float, cell_size):
    array = np.clip(image_float * 255.0, 0.0, 255.0).astype(np.uint8)
    image = Image.fromarray(array)
    if image.size != (cell_size, cell_size):
        resampling = Image.Resampling.NEAREST if hasattr(Image, "Resampling") else Image.NEAREST
        image = image.resize((cell_size, cell_size), resampling)
    return image


def render_grid(
    samples,
    timesteps,
    out_path,
    figure_scale,
    baseline_label,
    method_label,
    free_run_label=None,
    reference_position="left",
    hide_reference=False,
    hide_column_titles=False,
    hide_row_labels=False,
):
    if hide_reference:
        column_titles = [f"t={t}" for t in timesteps]
    elif reference_position == "right":
        column_titles = [f"t={t}" for t in timesteps] + ["ref"]
    else:
        column_titles = ["ref"] + [f"t={t}" for t in timesteps]
    row_specs = [
        ("baseline_preds", baseline_label),
        ("gm_preds", method_label),
    ]
    if free_run_label is not None:
        row_specs.append(("gm_free_preds", free_run_label))

    num_rows = len(samples) * len(row_specs)
    num_cols = len(column_titles)
    cell_size = max(32, int(round(32 * figure_scale)))
    title_height = 0 if hide_column_titles else 22
    row_label_width = 0 if hide_row_labels else 124
    padding = 6
    width = row_label_width + padding + num_cols * cell_size
    height = title_height + padding + num_rows * cell_size

    canvas = Image.new("RGB", (width, height), color="white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()

    if not hide_column_titles:
        for col_idx, title in enumerate(column_titles):
            x = row_label_width + padding + col_idx * cell_size + 2
            draw.text((x, 4), title, fill="black", font=font)

    for sample_idx, sample in enumerate(samples):
        base_row = len(row_specs) * sample_idx

        for row_offset, (key, row_title) in enumerate(row_specs):
            row_idx = base_row + row_offset
            y = title_height + padding + row_idx * cell_size
            if not hide_row_labels:
                index_label = f'idx={sample["dataset_index"]}'
                if sample.get("candidate_index") is not None:
                    index_label = f'cand={sample["candidate_index"]} | {index_label}'
                label = f'#{sample_idx} {sample["label_name"]} | {index_label}\n{row_title}'
                draw.multiline_text((4, y + 4), label, fill="black", font=font, spacing=2)

            ref_image = _resize_uint8(sample["reference"], cell_size)
            if hide_reference:
                for col_offset, image in enumerate(sample[key]):
                    pred_image = _resize_uint8(image, cell_size)
                    x = row_label_width + padding + col_offset * cell_size
                    canvas.paste(pred_image, (x, y))
            elif reference_position == "right":
                for col_offset, image in enumerate(sample[key]):
                    pred_image = _resize_uint8(image, cell_size)
                    x = row_label_width + padding + col_offset * cell_size
                    canvas.paste(pred_image, (x, y))
                ref_x = row_label_width + padding + len(sample[key]) * cell_size
                canvas.paste(ref_image, (ref_x, y))
            else:
                canvas.paste(ref_image, (row_label_width + padding, y))
                for col_offset, image in enumerate(sample[key], start=1):
                    pred_image = _resize_uint8(image, cell_size)
                    x = row_label_width + padding + col_offset * cell_size
                    canvas.paste(pred_image, (x, y))
                
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _safe_label(value):
    return "".join(ch.lower() if ch.isalnum() else "_" for ch in str(value)).strip("_")


def save_individual_bars(
    samples,
    timesteps,
    outdir,
    figure_scale,
    baseline_label,
    method_label,
    free_run_label=None,
):
    row_specs = [
        ("baseline_preds", baseline_label),
        ("gm_preds", method_label),
    ]
    if free_run_label is not None:
        row_specs.append(("gm_free_preds", free_run_label))

    cell_size = max(32, int(round(32 * figure_scale)))
    outdir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "timesteps": [int(t) for t in timesteps],
        "cell_size": int(cell_size),
        "bars": [],
    }
    for sample in samples:
        candidate = sample.get("candidate_index")
        candidate_part = "candidate_unknown" if candidate is None else f"candidate_{int(candidate):03d}"
        dataset_part = f"idx_{int(sample['dataset_index'])}"
        for key, label in row_specs:
            canvas = Image.new("RGB", (len(timesteps) * cell_size, cell_size), color="white")
            for col_idx, image in enumerate(sample[key]):
                pred_image = _resize_uint8(image, cell_size)
                canvas.paste(pred_image, (col_idx * cell_size, 0))
            filename = f"{candidate_part}_{dataset_part}_{_safe_label(label)}_bar.png"
            path = outdir / filename
            canvas.save(path)
            manifest["bars"].append(
                {
                    "path": str(path),
                    "candidate_index": int(candidate) if candidate is not None else None,
                    "dataset_index": int(sample["dataset_index"]),
                    "label_idx": int(sample["label_idx"]),
                    "label_name": str(sample["label_name"]),
                    "row_label": str(label),
                    "key": key,
                }
            )
    with open(outdir / "individual_bars_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


def select_dataset_indices(dataset_size, num_images, seed):
    rng = np.random.default_rng(seed)
    if num_images > dataset_size:
        raise ValueError(f"Requested {num_images} images, but dataset only has {dataset_size}.")
    return rng.choice(dataset_size, size=num_images, replace=False).tolist()


def load_cached_inputs(input_cache_path, candidate_indices, num_images):
    cache = torch.load(input_cache_path, map_location="cpu")
    images = cache["images"].float()
    records = list(cache["records"])
    by_candidate = {int(record["candidate_index"]): idx for idx, record in enumerate(records)}

    if candidate_indices is not None:
        selected_candidates = parse_dataset_indices(candidate_indices)
    else:
        selected_candidates = [int(record["candidate_index"]) for record in records[:num_images]]

    items = []
    for candidate_idx in selected_candidates:
        if candidate_idx not in by_candidate:
            raise ValueError(f"candidate index {candidate_idx} is not present in {input_cache_path}.")
        row_idx = by_candidate[candidate_idx]
        record = records[row_idx]
        items.append(
            {
                "image": images[row_idx],
                "target": int(record.get("target", -1)),
                "dataset_index": int(record.get("dataset_index", row_idx)),
                "candidate_index": int(candidate_idx),
            }
        )
    return items


def build_noise_bank(shape, timesteps, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return [torch.randn(shape, generator=generator) for _ in timesteps]


# ---------------------------------------------------------------------------
# risk-gap mode: aggregate per-timestep latent x0-MSE across many samples
# ---------------------------------------------------------------------------


@torch.inference_mode()
def precompute_concept_state(model, x_bchw, use_zero_code):
    """Compute the (concept_code, concept_cond) pair once for the batch.

    For zero-cluster baselines this returns zeros; for DCDM it runs the
    concept classifier and the grouped Dirichlet posterior mean.
    """
    if use_zero_code or getattr(model, "force_zero_concept_conditioning", False):
        B = x_bchw.size(0)
        concept_code = torch.zeros(
            (B, model.num_concept_groups, model.concepts_per_group),
            device=model.device,
            dtype=x_bchw.dtype,
        )
        concept_cond = model._zero_concept_cond(B, model.device, x_bchw.dtype)
    else:
        _, concept_logits = model.concept_classifier(x_bchw)
        group_logits = model._reshape_concept_groups(concept_logits)
        group_probs = model._grouped_posterior_mean(group_logits)
        concept_code = group_probs
        concept_cond = model._build_concept_cond_from_probs(group_probs)
    return concept_code, concept_cond


@torch.inference_mode()
def predict_z0_at(model, z, t_long, noise, concept_code, concept_cond):
    """Run q_sample → eps prediction → x0 recovery for a (z, t, noise) triple."""
    z_noisy = model.q_sample(x_start=z, y=concept_code, t=t_long, noise=noise)
    eps_pred = model.shared_denoise_step(
        z_noisy, t_long, y=concept_code, concept_cond=concept_cond
    )
    z0_pred = model.predict_start_from_noise(
        z_noisy, t=t_long, noise=eps_pred, y=concept_code
    )
    return z0_pred


def _zero_init_stats(num_t):
    return torch.zeros(num_t, dtype=torch.float64)


def _stats_to_mean_sem(s_sum, s_sum_sq, n):
    mean = s_sum / n
    var = (s_sum_sq / n - mean.pow(2)).clamp_min(0.0)
    sem = (var / n).sqrt()
    return mean, sem


def plot_risk_gap_figure(
    timesteps,
    base_mean,
    base_sem,
    dcdm_mean,
    dcdm_sem,
    gap_mean,
    gap_sem,
    out_path,
    baseline_label,
    method_label,
    ci_multiplier=1.96,
):
    """Two stacked panels: R(t) curves on top, gap on bottom, both with shaded ±CI bands."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.asarray(timesteps)

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True)

    ax = axes[0]
    ax.plot(t, base_mean, color="tab:gray", linewidth=1.5, label=baseline_label)
    ax.fill_between(
        t,
        base_mean - ci_multiplier * base_sem,
        base_mean + ci_multiplier * base_sem,
        color="tab:gray",
        alpha=0.2,
        linewidth=0,
    )
    ax.plot(t, dcdm_mean, color="tab:blue", linewidth=1.5, label=method_label)
    ax.fill_between(
        t,
        dcdm_mean - ci_multiplier * dcdm_sem,
        dcdm_mean + ci_multiplier * dcdm_sem,
        color="tab:blue",
        alpha=0.2,
        linewidth=0,
    )
    ax.set_ylabel(r"latent $\hat{x}_0$-MSE,  $R(t)$")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(True, linestyle=":", alpha=0.4)

    ax = axes[1]
    ax.plot(
        t,
        gap_mean,
        color="tab:red",
        linewidth=1.5,
        label=f"{baseline_label} − {method_label}",
    )
    ax.fill_between(
        t,
        gap_mean - ci_multiplier * gap_sem,
        gap_mean + ci_multiplier * gap_sem,
        color="tab:red",
        alpha=0.2,
        linewidth=0,
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel(r"timestep $t$  (high noise →)")
    ax.set_ylabel(r"gap,  $R_{\mathrm{base}}(t) - R_{\mathrm{dcdm}}(t)$")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(True, linestyle=":", alpha=0.4)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def run_risk_gap_mode(args, device):
    """Aggregate per-t latent x0-MSE across many samples and seeds, save JSON + plot."""
    args.outdir.mkdir(parents=True, exist_ok=True)

    baseline_model = load_model(
        args.baseline_config, args.baseline_ckpt, args.first_stage_ckpt, device
    )
    gm_model = load_model(args.gm_config, args.gm_ckpt, args.first_stage_ckpt, device)

    if not is_gm_model(baseline_model):
        raise RuntimeError(
            "risk-gap mode expects the baseline to be a DCDM model with "
            "force_zero_concept_conditioning=True (e.g. CelebALDCDZeroCluster). "
            "Plain LatentDiffusion baselines have a different forward signature and are not "
            "supported in this mode."
        )
    if not is_gm_model(gm_model):
        raise RuntimeError("risk-gap mode requires the method checkpoint to be a DCDM model.")

    T_full = int(gm_model.num_timesteps)
    if int(baseline_model.num_timesteps) != T_full:
        raise RuntimeError(
            f"Baseline T ({int(baseline_model.num_timesteps)}) and method T ({T_full}) differ."
        )
    timesteps = list(range(0, T_full, max(1, int(args.timesteps_stride))))
    num_t = len(timesteps)

    test_dataset, _ = load_datamodule(
        args.gm_config,
        split=args.split,
        num_workers=int(args.data_num_workers),
        batch_size=int(args.inference_batch_size),
        shuffle_override=False,
        data_overrides={"root": str(args.data_root)},
        max_samples=int(args.num_samples),
        subset_seed=int(args.seed),
    )
    from torch.utils.data import DataLoader

    test_loader = DataLoader(
        test_dataset,
        batch_size=int(args.inference_batch_size),
        shuffle=False,
        num_workers=int(args.data_num_workers),
        pin_memory=True,
        drop_last=False,
    )

    sum_base = _zero_init_stats(num_t)
    sumsq_base = _zero_init_stats(num_t)
    sum_dcdm = _zero_init_stats(num_t)
    sumsq_dcdm = _zero_init_stats(num_t)
    sum_gap = _zero_init_stats(num_t)
    sumsq_gap = _zero_init_stats(num_t)
    n_per_t = 0  # accumulated (sample, seed) count per t (same for all t)

    use_ema = not bool(args.no_ema)
    base_ema = get_eval_ema_scope(baseline_model, use_ema=use_ema)
    gm_ema = get_eval_ema_scope(gm_model, use_ema=use_ema)

    cuda_gen = torch.Generator(device=device) if device.type == "cuda" else torch.Generator(device="cpu")

    total_batches = len(test_loader)
    print(
        f"risk-gap: T={T_full} stride={args.timesteps_stride} num_t={num_t}, "
        f"samples={args.num_samples}, seeds={args.num_seeds}, "
        f"batch_size={args.inference_batch_size}, batches={total_batches}, "
        f"EMA={use_ema}",
        flush=True,
    )

    with base_ema, gm_ema:
        for batch_idx, batch in enumerate(test_loader):
            x_bchw = tensor_to_bchw(batch["image"]).to(device)
            B = x_bchw.size(0)

            # Encode once per batch with the concept model; it shares the first-stage autoencoder with the baseline.
            z_target = gm_model.get_first_stage_encoding(
                gm_model.encode_first_stage(x_bchw)
            ).detach()

            base_concept_code, base_concept_cond = precompute_concept_state(
                baseline_model, x_bchw, use_zero_code=True
            )
            gm_concept_code, gm_concept_cond = precompute_concept_state(
                gm_model, x_bchw, use_zero_code=False
            )

            for seed_idx in range(int(args.num_seeds)):
                cuda_gen.manual_seed(
                    int(args.seed) + batch_idx * 100003 + seed_idx * 7919
                )
                for t_idx, t_int in enumerate(timesteps):
                    t_long = torch.full((B,), int(t_int), device=device, dtype=torch.long)
                    noise = torch.randn(
                        z_target.shape,
                        generator=cuda_gen,
                        device=device,
                        dtype=z_target.dtype,
                    )

                    z0_base = predict_z0_at(
                        baseline_model,
                        z_target,
                        t_long,
                        noise,
                        base_concept_code,
                        base_concept_cond,
                    )
                    z0_dcdm = predict_z0_at(
                        gm_model,
                        z_target,
                        t_long,
                        noise,
                        gm_concept_code,
                        gm_concept_cond,
                    )

                    m_base = (z_target - z0_base).pow(2).mean(dim=(1, 2, 3))  # (B,)
                    m_dcdm = (z_target - z0_dcdm).pow(2).mean(dim=(1, 2, 3))  # (B,)
                    m_gap = m_base - m_dcdm

                    m_base_d = m_base.detach().double().cpu()
                    m_dcdm_d = m_dcdm.detach().double().cpu()
                    m_gap_d = m_gap.detach().double().cpu()

                    sum_base[t_idx] += m_base_d.sum()
                    sumsq_base[t_idx] += m_base_d.pow(2).sum()
                    sum_dcdm[t_idx] += m_dcdm_d.sum()
                    sumsq_dcdm[t_idx] += m_dcdm_d.pow(2).sum()
                    sum_gap[t_idx] += m_gap_d.sum()
                    sumsq_gap[t_idx] += m_gap_d.pow(2).sum()

                n_per_t += B
                print(
                    f"  batch {batch_idx + 1}/{total_batches}  seed {seed_idx + 1}/{args.num_seeds}  "
                    f"n_per_t={n_per_t}",
                    flush=True,
                )

    base_mean, base_sem = _stats_to_mean_sem(sum_base, sumsq_base, n_per_t)
    dcdm_mean, dcdm_sem = _stats_to_mean_sem(sum_dcdm, sumsq_dcdm, n_per_t)
    gap_mean, gap_sem = _stats_to_mean_sem(sum_gap, sumsq_gap, n_per_t)

    summary = {
        "mode": "risk-gap",
        "n_samples": int(args.num_samples),
        "n_seeds": int(args.num_seeds),
        "n_per_t": int(n_per_t),
        "T": int(T_full),
        "timesteps_stride": int(args.timesteps_stride),
        "split": str(args.split),
        "use_ema": bool(use_ema),
        "baseline_config": str(args.baseline_config),
        "baseline_ckpt": str(args.baseline_ckpt),
        "baseline_label": str(args.baseline_label),
        "gm_config": str(args.gm_config),
        "gm_ckpt": str(args.gm_ckpt),
        "method_label": str(args.method_label),
        "first_stage_ckpt": str(args.first_stage_ckpt),
        "data_root": str(args.data_root),
        "seed": int(args.seed),
        "timesteps": [int(t) for t in timesteps],
        "baseline_mean": base_mean.tolist(),
        "baseline_sem": base_sem.tolist(),
        "dcdm_mean": dcdm_mean.tolist(),
        "dcdm_sem": dcdm_sem.tolist(),
        "gap_mean": gap_mean.tolist(),
        "gap_sem": gap_sem.tolist(),
    }
    out_json = args.outdir / "risk_gap_metrics.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)

    plot_risk_gap_figure(
        timesteps,
        base_mean.numpy(),
        base_sem.numpy(),
        dcdm_mean.numpy(),
        dcdm_sem.numpy(),
        gap_mean.numpy(),
        gap_sem.numpy(),
        args.outdir / "risk_gap_vs_timestep.png",
        args.baseline_label,
        args.method_label,
    )
    print(f"risk-gap: wrote {out_json}", flush=True)
    print(f"risk-gap: wrote {args.outdir / 'risk_gap_vs_timestep.png'}", flush=True)


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    device = ensure_device(args.device)
    set_deterministic(args.seed)

    if args.mode == "risk-gap":
        run_risk_gap_mode(args, device)
        return

    timesteps = resolve_timesteps(args)

    if args.input_cache is not None:
        cached_items = load_cached_inputs(
            args.input_cache,
            args.candidate_indices,
            args.num_images,
        )
        dataset = None
        class_names = None
        dataset_indices = [int(item["dataset_index"]) for item in cached_items]
    else:
        dataset, _ = load_datamodule(
            args.baseline_config,
            split="train",
            num_workers=0,
            batch_size=1,
            shuffle_override=False,
            data_overrides={"root": str(args.data_root)},
        )
        class_names = getattr(dataset, "class_names", None) or getattr(dataset, "classes", None)
        if args.dataset_indices is not None:
            dataset_indices = parse_dataset_indices(args.dataset_indices)
        else:
            dataset_indices = select_dataset_indices(len(dataset), args.num_images, args.seed)
        cached_items = None
    free_run_label = args.free_run_label or f"{args.method_label} (free-run)"

    baseline_model = load_model(
        args.baseline_config,
        args.baseline_ckpt,
        args.first_stage_ckpt,
        device,
    )

    sample_records = []
    latent_shape = (1, int(baseline_model.channels), int(baseline_model.image_size), int(baseline_model.image_size))
    per_sample_noise = {
        dataset_idx: build_noise_bank(latent_shape, timesteps, args.seed + int(dataset_idx))
        for dataset_idx in dataset_indices
    }

    for item_pos, dataset_idx in enumerate(dataset_indices):
        item = cached_items[item_pos] if cached_items is not None else dataset[dataset_idx]
        batch = build_batch_from_item(item)
        label_idx = int(item["target"])
        label_name = class_names[label_idx] if class_names is not None else str(label_idx)
        reference = to_unit_image(tensor_to_bchw(item["image"]))
        baseline_preds = run_model_timeline(
            baseline_model,
            batch,
            timesteps,
            per_sample_noise[dataset_idx],
            force_zero_code=getattr(baseline_model, "force_zero_concept_conditioning", False),
        )
        sample_records.append(
            {
                "dataset_index": int(dataset_idx),
                "candidate_index": int(item["candidate_index"]) if "candidate_index" in item else None,
                "label_idx": label_idx,
                "label_name": str(label_name),
                "reference": reference,
                "baseline_preds": baseline_preds,
            }
        )

    if torch.cuda.is_available() and device.type == "cuda":
        baseline_model = baseline_model.to("cpu")
    del baseline_model
    gc.collect()
    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    gm_model = load_model(
        args.gm_config,
        args.gm_ckpt,
        args.first_stage_ckpt,
        device,
    )

    for sample in sample_records:
        dataset_idx = sample["dataset_index"]
        if cached_items is not None:
            item = next(item for item in cached_items if int(item["dataset_index"]) == int(dataset_idx))
        else:
            item = dataset[dataset_idx]
        batch = build_batch_from_item(item)
        sample["gm_preds"] = run_model_timeline(
            gm_model,
            batch,
            timesteps,
            per_sample_noise[dataset_idx],
            force_zero_code=False,
        )
        if args.include_free_run_row:
            sample["gm_free_preds"] = run_gm_free_timeline(
                gm_model,
                batch,
                timesteps,
                per_sample_noise[dataset_idx],
                use_zero_code=False,
                chain_seed=args.seed + 100000 + int(dataset_idx),
            )

    if torch.cuda.is_available() and device.type == "cuda":
        gm_model = gm_model.to("cpu")
    del gm_model
    gc.collect()
    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    render_grid(
        sample_records,
        timesteps,
        args.outdir / "diffusion_timeline_comparison.png",
        args.figure_scale,
        args.baseline_label,
        args.method_label,
        free_run_label if args.include_free_run_row else None,
        args.reference_position,
        args.hide_reference,
        args.hide_column_titles,
        args.hide_row_labels,
    )
    if args.save_individual_bars:
        save_individual_bars(
            sample_records,
            timesteps,
            args.outdir / "individual_bars",
            args.figure_scale,
            args.baseline_label,
            args.method_label,
            free_run_label if args.include_free_run_row else None,
        )

    summary = {
        "baseline_config": str(args.baseline_config),
        "baseline_ckpt": str(args.baseline_ckpt),
        "baseline_label": str(args.baseline_label),
        "gm_config": str(args.gm_config),
        "gm_ckpt": str(args.gm_ckpt),
        "method_label": str(args.method_label),
        "free_run_label": str(free_run_label) if args.include_free_run_row else None,
        "first_stage_ckpt": str(args.first_stage_ckpt),
        "data_root": str(args.data_root),
        "timesteps": [int(t) for t in timesteps],
        "seed": int(args.seed),
        "reference_position": str(args.reference_position),
        "hide_reference": bool(args.hide_reference),
        "hide_column_titles": bool(args.hide_column_titles),
        "hide_row_labels": bool(args.hide_row_labels),
        "save_individual_bars": bool(args.save_individual_bars),
        "schedule": {
            "t_max": int(args.schedule_t_max) if args.schedule_t_max is not None else None,
            "t_min": int(args.schedule_t_min) if args.schedule_t_min is not None else None,
            "num_points": int(args.schedule_num_points) if args.schedule_num_points is not None else None,
            "gamma": float(args.schedule_gamma) if args.schedule_gamma is not None else None,
        },
        "dataset_indices": [int(idx) for idx in dataset_indices],
        "samples": [
            {
                "dataset_index": int(sample["dataset_index"]),
                "candidate_index": (
                    int(sample["candidate_index"]) if sample.get("candidate_index") is not None else None
                ),
                "label_idx": int(sample["label_idx"]),
                "label_name": str(sample["label_name"]),
            }
            for sample in sample_records
        ],
    }
    with open(args.outdir / "diffusion_timeline_summary.json", "w") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    main()
