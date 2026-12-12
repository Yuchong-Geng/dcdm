#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from dcdm.ldm_modules.diffusionmodules.util import (
    make_ddim_sampling_parameters,
    make_ddim_timesteps,
)
from scripts.eval.eval_generation_metrics import (
    DEFAULT_GENERATED_IMAGE_TENSOR_MAX_BYTES,
    SUMMARY_FIELDNAMES,
    build_diversity_subset_plan,
    compute_global_metrics,
    extract_features,
    extract_inception_probabilities,
    get_artifact_path,
    load_inception_classifier,
    load_inception_feature_extractor,
    quantize_images_to_uint8,
    resolve_feature_batch_size,
    to_json_scalar,
)
from scripts.eval.eval_utils import (
    extract_images_and_labels,
    get_eval_ema_scope,
    load_datamodule,
    load_model_from_config,
    set_deterministic,
    to_unit_range,
    write_csv,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate unconditional generation metrics from a plain latent-diffusion checkpoint."
    )
    parser.add_argument("--checkpoint", "--ckpt", dest="checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output_dir", "--outdir", dest="output_dir", type=Path, required=True)
    parser.add_argument("--num_gen", type=int, default=50000)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--feature_batch_size", type=int, default=0)
    parser.add_argument("--split", type=str, default="train", choices=["train", "val"])
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--subset_seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sampler", type=str, default="ddim", choices=["ddpm", "ddim"])
    parser.add_argument("--num_ddim_steps", type=int, default=100)
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument("--export_generated_images_tensor", action="store_true")
    parser.add_argument(
        "--generated_image_tensor_max_bytes",
        type=int,
        default=DEFAULT_GENERATED_IMAGE_TENSOR_MAX_BYTES,
    )
    return parser.parse_args()


def sample_unconditional_ddim_latents(model, batch_size, num_ddim_steps, ddim_eta):
    if getattr(model, "parameterization", "eps") != "eps":
        raise NotImplementedError("DDIM sampling currently supports only eps parameterization.")

    device = model.device
    dtype = next(model.parameters()).dtype
    shape = (int(batch_size), int(model.channels), int(model.image_size), int(model.image_size))
    img = torch.randn(shape, device=device, dtype=dtype)

    n_steps = max(1, min(int(num_ddim_steps), int(model.num_timesteps)))
    ddim_timesteps = np.asarray(
        make_ddim_timesteps("uniform", n_steps, int(model.num_timesteps), verbose=False),
        dtype=np.int64,
    )
    ddim_timesteps = np.clip(ddim_timesteps, 0, int(model.num_timesteps) - 1)
    ddim_timesteps = np.unique(ddim_timesteps)
    alphacums = model.alphas_cumprod.detach().cpu().numpy()
    sigmas, alphas, alphas_prev = make_ddim_sampling_parameters(
        alphacums,
        ddim_timesteps,
        float(ddim_eta),
        verbose=False,
    )

    iterator = zip(np.flip(ddim_timesteps), np.flip(alphas), np.flip(alphas_prev), np.flip(sigmas))
    for t_int, alpha_t, alpha_prev, sigma_t in tqdm(
        iterator,
        desc=f"DDIM sampling (bs={batch_size}, steps={len(ddim_timesteps)})",
        total=len(ddim_timesteps),
        disable=getattr(model, "global_rank", 0) != 0,
        leave=False,
    ):
        t = torch.full((shape[0],), int(t_int), device=device, dtype=torch.long)
        a_t = torch.full((shape[0], 1, 1, 1), float(alpha_t), device=device, dtype=img.dtype)
        a_prev = torch.full((shape[0], 1, 1, 1), float(alpha_prev), device=device, dtype=img.dtype)
        sigma = torch.full((shape[0], 1, 1, 1), float(sigma_t), device=device, dtype=img.dtype)
        eps = model.apply_model(img, t, None)
        x0_pred = (img - (1.0 - a_t).clamp_min(0.0).sqrt() * eps) / a_t.sqrt()
        if getattr(model, "clip_denoised", False):
            x0_pred = x0_pred.clamp(-1.0, 1.0)
        direction = (1.0 - a_prev - sigma.square()).clamp_min(0.0).sqrt() * eps
        img = a_prev.sqrt() * x0_pred + direction
        if float(ddim_eta) > 0:
            img = img + sigma * torch.randn_like(img)
    return img


@torch.no_grad()
def sample_unconditional_images(
    model,
    batch_size,
    use_ddim,
    num_ddim_steps,
    ddim_eta,
    use_ema=True,
):
    with get_eval_ema_scope(model, use_ema=use_ema):
        if use_ddim:
            latents = sample_unconditional_ddim_latents(
                model,
                batch_size=batch_size,
                num_ddim_steps=num_ddim_steps,
                ddim_eta=ddim_eta,
            )
        else:
            latents, _ = model.sample_log(
                cond=None,
                batch_size=batch_size,
                ddim=False,
                ddim_steps=num_ddim_steps,
                verbose=False,
            )
        images = model.decode_first_stage(latents).float()
    return to_unit_range(images)


def generate_unconditional_bank(
    model,
    num_gen,
    batch_size,
    feature_extractor,
    inception_classifier,
    device,
    output_dir,
    args,
):
    generated_bank_path = get_artifact_path(output_dir, "tensors", "generated_bank.pt")
    generated_tensor_path = get_artifact_path(output_dir, "tensors", "generated_images_uint8.pt")
    diversity_subset_indices, diversity_pair_indices = build_diversity_subset_plan(num_gen, args.seed)

    feature_batches = []
    probability_batches = []
    diversity_lookup = {
        int(global_idx.item()): subset_pos
        for subset_pos, global_idx in enumerate(diversity_subset_indices)
    }
    diversity_images = None
    generated_images_uint8 = None
    tensor_saved = False
    tensor_skip_reason = None
    if args.export_generated_images_tensor:
        estimated_bytes = int(num_gen) * 3 * 32 * 32
        if estimated_bytes <= int(args.generated_image_tensor_max_bytes):
            generated_images_uint8 = torch.empty((num_gen, 3, 32, 32), dtype=torch.uint8)
        else:
            tensor_skip_reason = (
                "estimated_bytes_exceeded_limit:"
                f"{estimated_bytes}>{int(args.generated_image_tensor_max_bytes)}"
            )

    for start in tqdm(range(0, num_gen, batch_size), desc="Generating unconditional image bank"):
        end = min(start + int(batch_size), int(num_gen))
        images = sample_unconditional_images(
            model,
            batch_size=end - start,
            use_ddim=args.sampler == "ddim",
            num_ddim_steps=args.num_ddim_steps,
            ddim_eta=args.ddim_eta,
        )
        feature_batches.append(extract_features(feature_extractor, images, device, batch_size=batch_size))
        probability_batches.append(
            extract_inception_probabilities(inception_classifier, images, device, batch_size=batch_size)
        )
        if generated_images_uint8 is not None:
            generated_images_uint8[start:end] = quantize_images_to_uint8(images)
        if diversity_images is None:
            diversity_images = torch.empty(
                (int(diversity_subset_indices.numel()), *images.shape[1:]),
                dtype=torch.float32,
            )
        for global_idx in range(start, end):
            subset_pos = diversity_lookup.get(global_idx)
            if subset_pos is not None:
                diversity_images[subset_pos] = images[global_idx - start].detach().cpu()

    if generated_images_uint8 is not None:
        torch.save(
            {
                "cache_header": {
                    "checkpoint": str(args.checkpoint),
                    "config": str(args.config),
                    "num_gen": int(num_gen),
                    "seed": int(args.seed),
                    "sampler": args.sampler,
                    "num_ddim_steps": int(args.num_ddim_steps) if args.sampler == "ddim" else None,
                    "ddim_eta": float(args.ddim_eta) if args.sampler == "ddim" else None,
                },
                "images": generated_images_uint8,
                "storage_dtype": str(generated_images_uint8.dtype),
                "shape": [int(dim) for dim in generated_images_uint8.shape],
            },
            generated_tensor_path,
        )
        tensor_saved = True

    generated_bank = {
        "cache_header": {
            "checkpoint": str(args.checkpoint),
            "config": str(args.config),
            "num_gen": int(num_gen),
            "seed": int(args.seed),
            "sampler": args.sampler,
        },
        "features": torch.cat(feature_batches, dim=0),
        "inception_probabilities": torch.cat(probability_batches, dim=0),
        "diversity_subset_indices": diversity_subset_indices,
        "diversity_pair_indices": diversity_pair_indices,
        "diversity_images": diversity_images,
        "generated_images_tensor_saved": bool(tensor_saved),
        "generated_images_tensor_path": str(generated_tensor_path) if tensor_saved else None,
        "generated_images_tensor_dtype": str(generated_images_uint8.dtype) if tensor_saved else None,
        "generated_images_tensor_shape": (
            [int(dim) for dim in generated_images_uint8.shape] if tensor_saved else None
        ),
        "generated_images_tensor_skip_reason": tensor_skip_reason,
    }
    torch.save(generated_bank, generated_bank_path)
    return generated_bank, generated_bank_path, generated_tensor_path if tensor_saved else None


def collect_real_bank(split_name, dataloader, feature_extractor, device, output_dir, feature_batch_size):
    real_bank_path = get_artifact_path(output_dir, "tensors", f"real_{split_name}_bank.pt")
    feature_batches = []
    label_batches = []
    for batch in tqdm(dataloader, desc=f"Collecting real {split_name} features"):
        images, labels = extract_images_and_labels(batch)
        feature_batches.append(extract_features(feature_extractor, images, device, batch_size=feature_batch_size))
        if labels is not None:
            label_batches.append(labels.detach().cpu().long().view(-1))

    real_bank = {
        "features": torch.cat(feature_batches, dim=0),
        "labels": torch.cat(label_batches, dim=0) if label_batches else None,
    }
    torch.save(real_bank, real_bank_path)
    return real_bank, real_bank_path


def build_summary(args, global_metrics, generated_bank_path, real_bank_path, generated_images_tensor_path=None):
    summary = {
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "output_dir": str(args.output_dir),
        "split": str(args.split),
        "sampler": str(args.sampler),
        "num_ddim_steps": int(args.num_ddim_steps) if args.sampler == "ddim" else None,
        "ddim_eta": float(args.ddim_eta) if args.sampler == "ddim" else None,
        "code_cache_path": None,
        "generated_bank_path": str(generated_bank_path),
        "real_bank_path": str(real_bank_path),
        "generated_clip_feature_path": None,
        "real_clip_feature_path": None,
        "num_gen": int(args.num_gen),
        "num_cached_codes": None,
        "batch_size": int(args.batch_size),
        "feature_batch_size": int(args.feature_batch_size),
        "max_samples": int(args.max_samples) if int(args.max_samples) > 0 else None,
        "subset_seed": int(args.subset_seed) if int(args.max_samples) > 0 else None,
        "subset_source_size": None,
        "subset_num_samples": int(args.max_samples) if int(args.max_samples) > 0 else None,
        "subset_indices_hash": None,
        "subset_indices_path": None,
        "clip_feature_cache_enabled": False,
        "clip_model_name": None,
        "clip_batch_size": None,
        "generated_images_cached": False,
        "generated_images_tensor_saved": generated_images_tensor_path is not None,
        "generated_images_tensor_path": str(generated_images_tensor_path) if generated_images_tensor_path else None,
        "generated_images_tensor_dtype": "torch.uint8" if generated_images_tensor_path else None,
        "generated_images_tensor_shape": [int(args.num_gen), 3, 32, 32] if generated_images_tensor_path else None,
        "generated_images_tensor_skip_reason": None,
        "seed": int(args.seed),
        "feature_cache_enabled": True,
        "save_pngs": False,
        "label_grouped_fid_mean": None,
        "label_grouped_precision_mean": None,
        "label_grouped_recall_mean": None,
        "cluster_grouped_fid_mean": None,
    }
    summary.update({key: to_json_scalar(value) for key, value in global_metrics.items()})
    return summary


def save_summary(output_dir, summary):
    summary_json_path = get_artifact_path(output_dir, "summaries", "generation_metrics_summary.json")
    summary_csv_path = get_artifact_path(output_dir, "csv", "generation_metrics_summary.csv")
    write_json(summary_json_path, summary)
    write_csv(summary_csv_path, [{field: summary.get(field) for field in SUMMARY_FIELDNAMES}], SUMMARY_FIELDNAMES)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.feature_batch_size = resolve_feature_batch_size(args)
    set_deterministic(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_from_config(args.config, args.checkpoint, device)
    dataset, dataloader = load_datamodule(
        args.config,
        args.split,
        batch_size=args.batch_size,
        shuffle_override=False,
        max_samples=args.max_samples,
        subset_seed=args.subset_seed,
    )
    del dataset

    feature_extractor = load_inception_feature_extractor(device)
    inception_classifier = load_inception_classifier(device)

    generated_bank, generated_bank_path, generated_tensor_path = generate_unconditional_bank(
        model=model,
        num_gen=int(args.num_gen),
        batch_size=int(args.batch_size),
        feature_extractor=feature_extractor,
        inception_classifier=inception_classifier,
        device=device,
        output_dir=args.output_dir,
        args=args,
    )
    real_bank, real_bank_path = collect_real_bank(
        args.split,
        dataloader,
        feature_extractor,
        device,
        args.output_dir,
        feature_batch_size=int(args.feature_batch_size),
    )
    global_metrics = compute_global_metrics(generated_bank, real_bank, device)
    summary = build_summary(args, global_metrics, generated_bank_path, real_bank_path, generated_tensor_path)
    if generated_bank.get("generated_images_tensor_skip_reason") is not None:
        summary["generated_images_tensor_skip_reason"] = generated_bank["generated_images_tensor_skip_reason"]
    save_summary(args.output_dir, summary)
    print("Finished unconditional generation-metric evaluation.")


if __name__ == "__main__":
    main()
