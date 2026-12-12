#!/usr/bin/env python3
import argparse
import json
from datetime import datetime
from pathlib import Path
import sys

import torch
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.eval_concept_cac_ablation import (
    apply_probability_intervention,
    build_base_codes,
    choose_second_high_control_concepts,
    encode_with_named_encoder,
    generate_for_codes,
    load_encoders,
    parse_optional_indices,
    select_base_indices,
    summarize_ablation,
    summarize_overall,
    write_csv,
)
from scripts.eval.eval_utils import (
    get_code_cache_posterior_mean,
    load_model_from_config,
    set_deterministic,
    validate_concept_prediction_cache,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate CAC high-mass non-target ablation control."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--code_cache_path", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--target_group_indices", type=str, default=None)
    parser.add_argument("--target_concept_indices", type=str, default=None)
    parser.add_argument("--target_dataset_indices", type=str, default=None)
    parser.add_argument("--num_bases", type=int, default=32)
    parser.add_argument("--base_pool_size", type=int, default=32)
    parser.add_argument("--base_pool_offset", type=int, default=0)
    parser.add_argument("--rank_by", type=str, choices=["posterior", "raw_logit"], default="posterior")
    parser.add_argument(
        "--code_mode",
        type=str,
        choices=["posterior_mean", "dirichlet_sample"],
        default="dirichlet_sample",
    )
    parser.add_argument(
        "--fixed_noise",
        action="store_true",
        help="Use one noise seed for every target instead of one deterministic seed per target.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generation_batch_size", type=int, default=128)
    parser.add_argument("--num_ddim_steps", type=int, default=50)
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument("--no_ema", action="store_true")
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
    )
    parser.add_argument("--dinov2_batch_size", type=int, default=64)
    parser.add_argument(
        "--clip_model_name",
        type=str,
        default="openai/clip-vit-base-patch32",
    )
    parser.add_argument("--clip_batch_size", type=int, default=128)
    parser.add_argument(
        "--allow_encoder_downloads",
        action="store_true",
        help="Allow Hugging Face downloads if an encoder is not cached.",
    )
    return parser.parse_args()


def write_notes(args, group_indices, concept_indices):
    notes = [
        f"# CAC high-control evaluation: {args.run_name}",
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
        "- Generate only `base` and `second_high_zero`.",
        "- `second_high_zero` zeros the highest-mass non-target concept in the target group and renormalizes the group simplex.",
        "- Each pair resets the same RNG seed, so base and control share DDIM noise.",
        f"- DDIM: `{args.num_ddim_steps}` steps, eta `{args.ddim_eta}`.",
        f"- EMA weights: `{not args.no_ema}`.",
        "",
        "## Metrics",
        f"- Encoders: `{args.encoders}`.",
        "- Direction is `f(base) - f(second_high_zero)`.",
        "- Magnitude is L2 distance between normalized image features.",
        "",
        "## Outputs",
        "- `per_concept_metrics.csv`",
        "- `selected_bases.csv`",
        "- `summary.json`",
    ]
    with open(args.outdir / "notes.md", "w") as f:
        f.write("\n".join(notes) + "\n")


def main():
    args = parse_args()
    if args.run_name is None:
        args.run_name = f"{args.config.stem}_cac_high_control_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    if args.num_bases <= 0:
        raise ValueError("--num_bases must be > 0.")
    if args.base_pool_size <= 0:
        raise ValueError("--base_pool_size must be > 0.")
    args.outdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)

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
            control_indices = choose_second_high_control_concepts(
                base_codes,
                group_idx,
                concept_idx,
            )
            for row_idx, control_idx in enumerate(control_indices.tolist()):
                row_records[row_idx]["base_code_score"] = float(
                    base_codes[row_idx, group_idx, concept_idx].item()
                )
                row_records[row_idx]["second_high_concept_idx"] = int(control_idx)
                row_records[row_idx]["second_high_code_score"] = float(
                    base_codes[row_idx, group_idx, control_idx].item()
                )

            control_codes = apply_probability_intervention(
                base_codes,
                group_idx,
                control_indices,
                multiplier=0.0,
            )
            if args.fixed_noise:
                noise_seed = int(args.seed)
            else:
                noise_seed = int(args.seed) + 50000 + group_idx * 1000 + concept_idx
            generated = {
                "base": generate_for_codes(model, base_codes, args, noise_seed),
                "second_high_zero": generate_for_codes(model, control_codes, args, noise_seed),
            }

            ordered_images = torch.cat([generated["base"], generated["second_high_zero"]], dim=0)
            selected_count = int(base_codes.size(0))
            split_features_by_encoder = {}
            for encoder_name, encoder_payload in encoders.items():
                features = encode_with_named_encoder(
                    encoder_name,
                    encoder_payload,
                    ordered_images,
                    device,
                )
                base_features = features[:selected_count]
                control_features = features[selected_count:]
                split_features_by_encoder[encoder_name] = {
                    "base": base_features,
                    "second_high_zero": control_features,
                }
                metric_rows.append(
                    {
                        "encoder": encoder_name,
                        "group_idx": int(group_idx),
                        "concept_idx": int(concept_idx),
                        "flat_concept_id": int(group_idx) * concepts_per_group + int(concept_idx),
                        "intervention": "second_high_zero",
                        **summarize_ablation(base_features, control_features),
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

            if args.save_tensors:
                tensor_payload[f"g{group_idx:02d}_c{concept_idx:02d}"] = {
                    "selected_cache_indices": selected_indices.cpu(),
                    "base_codes": base_codes.cpu(),
                    "second_high_indices": control_indices.cpu(),
                    "generated_images": {key: value.cpu() for key, value in generated.items()},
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
        "second_high_concept_idx",
        "second_high_code_score",
    ]
    write_csv(args.outdir / "selected_bases.csv", selected_rows, selected_fields)

    overall = summarize_overall(metric_rows, group_indices)
    with open(args.outdir / "summary.json", "w") as f:
        json.dump(
            {
                "run_name": args.run_name,
                "metric": "cac_high_control",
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
                "intervention": "second_high_zero",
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
        torch.save(tensor_payload, tensor_dir / "cac_high_control_features.pt")
    write_notes(args, group_indices, concept_indices)


if __name__ == "__main__":
    main()
