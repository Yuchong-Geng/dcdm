#!/usr/bin/env python3
import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from torchvision.utils import make_grid, save_image

from scripts.eval.eval_utils import (
    build_generation_conditioning,
    compute_clip_similarity,
    encode_images_with_clip,
    generate_from_concept_code,
    get_default_code_cache_path,
    load_clip_model,
    load_datamodule,
    load_model_from_config,
    load_or_build_concept_prediction_cache,
    make_prefixed_artifact_path,
    parse_indices_arg,
    save_retrieval_artifacts,
    select_top_codes_from_retrieval,
    set_deterministic,
    validate_indices,
    write_csv,
    write_json,
)


DEFAULT_VOCAB_PATH = Path(__file__).resolve().parent / "assets" / "cifar10_vocab.json"


def compute_image_features(clip_model, clip_processor, images, device, batch_size):
    return encode_images_with_clip(clip_model, clip_processor, images, device, batch_size)


def load_vocab_json(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Vocabulary JSON not found: {path}")
    with open(path, "r") as f:
        vocab = json.load(f)

    missing = [
        key for key in ("class_labels", "coarse_labels", "primitive_labels") if key not in vocab
    ]
    prompt_templates = vocab.get("prompt_templates")
    if prompt_templates is None:
        missing.append("prompt_templates")
    primitive_templates = vocab.get("primitive_templates") or prompt_templates

    if missing:
        raise ValueError(f"Vocabulary JSON missing keys: {missing}")

    return {
        "class_labels": vocab["class_labels"],
        "coarse_labels": vocab["coarse_labels"],
        "primitive_labels": vocab["primitive_labels"],
        "prompt_templates": prompt_templates,
        "primitive_templates": primitive_templates,
    }


def load_vocab(path):
    return load_vocab_json(path)


@torch.no_grad()
def build_text_features(clip_model, clip_processor, labels, primitive_labels, prompt_templates, primitive_templates):
    device = next(clip_model.parameters()).device
    text_features = []
    for label in labels:
        templates = list(prompt_templates)
        if label in primitive_labels:
            templates += primitive_templates
        prompts = [tmpl.format(label) for tmpl in templates]
        inputs = clip_processor(text=prompts, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        embeds = clip_model.get_text_features(**inputs).float()
        embeds = F.normalize(embeds, dim=-1)
        mean_embed = F.normalize(embeds.mean(dim=0), dim=-1)
        text_features.append(mean_embed)
    return torch.stack(text_features, dim=0).to(device)


@torch.no_grad()
def score_images_with_clip(image_features, text_features):
    return compute_clip_similarity(image_features, text_features)


def build_single_cluster_codes(
    num_groups,
    concepts_per_group,
    group_indices,
    concept_indices,
    reference_idx=None,
):
    codes = []
    for g in group_indices:
        for c in concept_indices:
            if reference_idx is None:
                assignment = [None] * num_groups
            else:
                assignment = [reference_idx] * num_groups
            assignment[g] = c
            code_id = f"g{g}c{c}"
            codes.append(
                {
                    "code_id": code_id,
                    "assignment": assignment,
                    "active_group": g,
                    "active_concept": c,
                }
            )
    return codes


def sample_combinations(vary_groups, concept_indices, num_samples, rng):
    combos = set()
    max_attempts = num_samples * 20
    attempts = 0
    while len(combos) < num_samples and attempts < max_attempts:
        combo = tuple(rng.choice(concept_indices) for _ in vary_groups)
        combos.add(combo)
        attempts += 1
    if len(combos) < num_samples:
        raise RuntimeError("Could not sample enough unique compositions.")
    return list(combos)


def build_group_composition_codes(
    num_groups,
    concepts_per_group,
    vary_groups,
    concept_indices,
    reference_idx,
    num_compositions,
    seed,
    max_all_combinations=4096,
):
    num_candidates = len(concept_indices) ** len(vary_groups)
    rng = random.Random(seed)
    used_random_subset = False

    if num_compositions is None or num_compositions <= 0:
        if num_candidates > max_all_combinations:
            num_compositions = max_all_combinations
            combos = sample_combinations(vary_groups, concept_indices, num_compositions, rng)
            used_random_subset = True
        else:
            combos = itertools.product(concept_indices, repeat=len(vary_groups))
    else:
        if num_compositions > num_candidates:
            num_compositions = num_candidates
        if num_compositions == num_candidates:
            combos = itertools.product(concept_indices, repeat=len(vary_groups))
        else:
            combos = sample_combinations(vary_groups, concept_indices, num_compositions, rng)
            used_random_subset = True

    codes = []
    for combo in combos:
        assignment = [reference_idx] * num_groups
        for g, c in zip(vary_groups, combo):
            assignment[g] = c
        code_id = "_".join(f"g{g}c{assignment[g]}" for g in range(num_groups))
        codes.append({"code_id": code_id, "assignment": assignment})
    metadata = {
        "num_candidates": num_candidates,
        "num_selected": len(codes),
        "used_random_subset": used_random_subset,
        "max_all_combinations": max_all_combinations,
    }
    return codes, metadata


def assignment_to_concept_code(assignment, num_groups, concepts_per_group, device):
    if len(assignment) != num_groups:
        raise ValueError("Assignment length does not match num_concept_groups.")
    code = torch.zeros((num_groups, concepts_per_group), device=device, dtype=torch.float32)
    for g, idx in enumerate(assignment):
        if idx is None or idx < 0:
            continue
        if idx >= concepts_per_group:
            raise ValueError("Assignment index out of range for concepts_per_group.")
        code[g, idx] = 1.0
    return code


def compute_semantic_distribution(mean_sim, temperature):
    return torch.softmax(mean_sim / temperature, dim=-1)


def compute_top_label_purity(top_indices, class_labels):
    total = len(top_indices)
    counts = {label: 0 for label in class_labels}
    for idx in top_indices:
        if 0 <= idx < len(class_labels):
            counts[class_labels[idx]] += 1
    if total == 0:
        return "", 0.0, counts
    max_count = max(counts.values())
    dominant_label = next(label for label in class_labels if counts[label] == max_count)
    purity = max_count / total
    return dominant_label, purity, counts


def split_meaningful_rows(rows, similarity_threshold):
    meaningful = []
    garbage = []
    for row in rows:
        if float(row.get("max_mean_similarity", -1.0)) >= similarity_threshold:
            meaningful.append(row)
        else:
            garbage.append(row)
    return meaningful, garbage


def compute_label_coverage(results, row_key, labels):
    counts = {label: 0 for label in labels}
    for row in results:
        label = row.get(row_key)
        if label in counts:
            counts[label] += 1
    unique = sum(1 for label in labels if counts[label] > 0)
    return {
        "num_unique_labels": unique,
        "dominant_label_histogram": counts,
    }


def summarize_mode_results(results, semantic_labels):
    max_mean_similarities = [row["max_mean_similarity"] for row in results]
    dominant_probs = [row["dominant_semantic_prob"] for row in results]
    semantic_margins = [row["semantic_margin"] for row in results]
    semantic_vote_purities = [row["semantic_vote_purity"] for row in results]
    avg_max_mean_similarity = float(np.mean(max_mean_similarities)) if max_mean_similarities else 0.0
    avg_dominant_semantic_prob = float(np.mean(dominant_probs)) if dominant_probs else 0.0
    avg_semantic_margin = float(np.mean(semantic_margins)) if semantic_margins else 0.0
    avg_semantic_vote_purity = (
        float(np.mean(semantic_vote_purities)) if semantic_vote_purities else 0.0
    )
    summary = {
        "average_max_mean_similarity": avg_max_mean_similarity,
        "average_dominant_semantic_prob": avg_dominant_semantic_prob,
        "average_semantic_margin": avg_semantic_margin,
        "average_semantic_vote_purity": avg_semantic_vote_purity,
        "num_codes": len(results),
    }
    semantic_coverage = compute_label_coverage(results, "dominant_semantic_label", semantic_labels)
    summary["num_unique_dominant_semantic_labels"] = semantic_coverage["num_unique_labels"]
    summary["dominant_semantic_histogram"] = semantic_coverage["dominant_label_histogram"]
    return summary


def save_heatmap_seaborn(scores, code_labels, semantic_labels, out_path, title):
    if scores.size == 0:
        return
    try:
        import seaborn as sns
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("Seaborn is required for heatmap generation.") from exc

    width = max(12.0, 0.35 * len(code_labels))
    height = max(8.0, 0.3 * len(semantic_labels))
    fig, ax = plt.subplots(figsize=(width, height))
    sns.heatmap(
        scores,
        ax=ax,
        cmap="viridis",
        cbar=True,
        annot=False,
        xticklabels=code_labels,
        yticklabels=semantic_labels,
    )
    ax.set_xlabel("concept codes")
    ax.set_ylabel("semantic labels")
    ax.set_title(title)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=90, fontsize=6)
    ax.set_yticklabels(ax.get_yticklabels(), fontsize=6)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def get_global_artifact_path(outdir, artifact_group, filename):
    path = outdir / str(artifact_group) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_code_artifact_path(outdir, artifact_group, output_mode, code_id, filename):
    return make_prefixed_artifact_path(outdir, artifact_group, f"{output_mode}_{code_id}", filename)


def evaluate_codes(
    mode,
    codes,
    model,
    clip_model,
    clip_processor,
    device,
    semantic_text_features,
    class_text_features,
    semantic_labels,
    class_labels,
    outdir,
    num_samples,
    batch_size,
    temperature,
    meaningful_similarity_threshold,
    code_cache,
    code_cache_path,
    output_suffix=None,
):
    output_mode = mode if output_suffix is None else f"{mode}_{output_suffix}"
    rows = []
    heatmap_rows = []
    code_labels = []
    retrieval_dir = outdir / "soft_retrieval" / output_mode
    if mode == "single_cluster" and code_cache is None:
        raise ValueError("code_cache is required for single_cluster evaluation.")

    for code in tqdm(codes, desc=f"Evaluating {output_mode}", leave=False):
        if mode == "single_cluster":
            retrieved_codes, sampled_group_logits, retrieved_indices, retrieved_scores = select_top_codes_from_retrieval(
                code_cache,
                code["active_group"],
                code["active_concept"],
                num_samples,
                boost_target_lambda=0.0,
                use_argmax_group_filter=False,
                device=device,
            )
            concept_cond = build_generation_conditioning(model, retrieved_codes)
            samples = generate_from_concept_code(
                model,
                retrieved_codes,
                num_samples=None,
                batch_size=batch_size,
                concept_cond=concept_cond,
            )
            save_retrieval_artifacts(
                retrieval_dir,
                code["code_id"],
                retrieved_codes,
                sampled_group_logits,
                retrieved_indices,
                retrieved_scores,
            )
        else:
            assignment = code["assignment"]
            concept_code = assignment_to_concept_code(
                assignment, model.num_concept_groups, model.concepts_per_group, device
            )
            samples = generate_from_concept_code(
                model,
                concept_code,
                num_samples=num_samples,
                batch_size=batch_size,
            )

        total_sim = torch.zeros(len(semantic_labels), dtype=torch.float32)
        semantic_top_indices = []
        class_top_indices = []
        for start in range(0, samples.size(0), batch_size):
            batch = samples[start:start + batch_size]
            image_features = compute_image_features(
                clip_model, clip_processor, batch, device, batch.size(0)
            )
            sim_semantic = score_images_with_clip(image_features, semantic_text_features)
            total_sim += sim_semantic.sum(dim=0).cpu()
            semantic_top_indices.extend(sim_semantic.argmax(dim=-1).cpu().tolist())
            sim_class = score_images_with_clip(image_features, class_text_features)
            class_top_indices.extend(sim_class.argmax(dim=-1).cpu().tolist())

        mean_sim = total_sim / samples.size(0)
        scores = compute_semantic_distribution(mean_sim, temperature)
        topk = torch.topk(scores, k=min(5, scores.numel()))
        top2_mean_sim = torch.topk(mean_sim, k=min(2, mean_sim.numel()))
        top_labels = [semantic_labels[i] for i in topk.indices.tolist()]
        top_probs = [float(x) for x in topk.values.tolist()]
        dominant_semantic_label = top_labels[0] if top_labels else ""
        dominant_semantic_prob = top_probs[0] if top_probs else 0.0
        if top2_mean_sim.values.numel() >= 2:
            semantic_margin = float((top2_mean_sim.values[0] - top2_mean_sim.values[1]).item())
        elif top2_mean_sim.values.numel() == 1:
            semantic_margin = float(top2_mean_sim.values[0].item())
        else:
            semantic_margin = 0.0
        dominant_semantic_vote_label, semantic_vote_purity, _ = compute_top_label_purity(
            semantic_top_indices, semantic_labels
        )
        dominant_class_label, _, _ = compute_top_label_purity(
            class_top_indices, class_labels
        )
        max_mean_similarity = float(mean_sim.max().item())
        is_meaningful = max_mean_similarity >= meaningful_similarity_threshold

        code_id = code["code_id"]
        code_labels.append(code_id)
        heatmap_rows.append(scores.cpu().numpy())

        grid = make_grid(samples.cpu(), nrow=min(8, samples.size(0)))
        save_image(
            grid,
            get_code_artifact_path(outdir, "images", output_mode, code_id, "grid.png"),
        )

        row = {
            "mode": output_mode,
            "code_id": code_id,
            "num_samples": samples.size(0),
            "max_mean_similarity": max_mean_similarity,
            "dominant_semantic_label": dominant_semantic_label,
            "dominant_semantic_prob": float(dominant_semantic_prob),
            "semantic_margin": semantic_margin,
            "dominant_semantic_vote_label": dominant_semantic_vote_label,
            "semantic_vote_purity": float(semantic_vote_purity),
            "dominant_class_label": dominant_class_label,
            "is_meaningful": bool(is_meaningful),
            "semantic_top_5_labels": ";".join(top_labels),
        }
        if "active_group" in code:
            row["active_group"] = code["active_group"]
            row["active_concept"] = code["active_concept"]
        rows.append(row)

    if mode != "group_composition":
        heatmap = np.stack(heatmap_rows, axis=0) if heatmap_rows else np.zeros((0, len(semantic_labels)))
        heatmap = heatmap.T if heatmap.size > 0 else heatmap
        heatmap_path = get_global_artifact_path(
            outdir,
            "images",
            f"clip_semantics_{output_mode}_heatmap.png",
        )
        save_heatmap_seaborn(
            heatmap,
            code_labels,
            semantic_labels,
            heatmap_path,
            f"CLIP semantic scores ({output_mode})",
        )

    csv_path = get_global_artifact_path(outdir, "csv", f"clip_semantics_{output_mode}.csv")
    base_fields = [
        "mode",
        "code_id",
        "num_samples",
        "max_mean_similarity",
        "dominant_semantic_label",
        "dominant_semantic_prob",
        "semantic_margin",
        "dominant_semantic_vote_label",
        "semantic_vote_purity",
        "dominant_class_label",
        "is_meaningful",
        "semantic_top_5_labels",
    ]
    if rows and "active_group" in rows[0]:
        base_fields.insert(2, "active_group")
        base_fields.insert(3, "active_concept")
    write_csv(csv_path, rows, base_fields)
    summary_json = summarize_mode_results(rows, semantic_labels)
    summary_json["mode"] = output_mode
    if mode == "single_cluster":
        summary_json["single_cluster_generation_mode"] = "retrieval_topk"
        summary_json["single_cluster_topk_codes"] = int(num_samples)
        summary_json["code_cache_path"] = None if code_cache_path is None else str(code_cache_path)

    if mode == "group_composition":
        meaningful_rows, garbage_rows = split_meaningful_rows(rows, meaningful_similarity_threshold)
        meaningful_summary = summarize_mode_results(meaningful_rows, semantic_labels)
        meaningful_filtering = {
            "similarity_threshold": meaningful_similarity_threshold,
            "num_codes_total": len(rows),
            "num_meaningful_codes": len(meaningful_rows),
            "num_garbage_codes": len(garbage_rows),
            "meaningful_fraction": (
                len(meaningful_rows) / len(rows) if rows else 0.0
            ),
            "meaningful_average_max_mean_similarity": meaningful_summary.get(
                "average_max_mean_similarity", 0.0
            ),
            "meaningful_average_semantic_margin": meaningful_summary.get(
                "average_semantic_margin", 0.0
            ),
            "meaningful_average_semantic_vote_purity": meaningful_summary.get(
                "average_semantic_vote_purity", 0.0
            ),
            "meaningful_num_unique_dominant_semantic_labels": meaningful_summary.get(
                "num_unique_dominant_semantic_labels", 0
            ),
        }
        summary_json["meaningful_filtering"] = meaningful_filtering

    write_json(
        get_global_artifact_path(
            outdir,
            "summaries",
            f"clip_semantics_{output_mode}_summary.json",
        ),
        summary_json,
    )
    return summary_json


def parse_args():
    parser = argparse.ArgumentParser(
        description="CLIP-based semantic evaluation for grouped DCDM concepts."
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to Lightning checkpoint.")
    parser.add_argument("--config", type=Path, required=True, help="Path to model config YAML.")
    parser.add_argument("--outdir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")
    parser.add_argument(
        "--num_samples_per_code",
        type=int,
        default=64,
        help=(
            "For single_cluster, number of top retrieved train codes/images per concept; "
            "for group_composition, number of generated images per code."
        ),
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size for sampling and scoring.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--eval_mode",
        type=str,
        default="both",
        choices=["single_cluster", "group_composition", "both"],
        help="Evaluation mode.",
    )
    parser.add_argument(
        "--clip_model_name",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="Hugging Face CLIP model name (e.g., openai/clip-vit-base-patch32).",
    )
    parser.add_argument("--group_indices", type=str, default=None, help="Comma-separated group indices.")
    parser.add_argument("--concept_indices", type=str, default=None, help="Comma-separated concept indices.")
    parser.add_argument("--num_compositions", type=int, default=0, help="Random subset size for compositions.")
    parser.add_argument("--temperature", type=float, default=0.02, help="Softmax temperature.")
    parser.add_argument(
        "--code_cache_path",
        type=Path,
        default=None,
        help="Optional path to save/load cached split code logits used for single-cluster retrieval.",
    )
    parser.add_argument(
        "--max_code_cache_batches",
        type=int,
        default=None,
        help="Optional cap on split batches used to build the code cache.",
    )
    parser.add_argument(
        "--force_recompute_code_cache",
        action="store_true",
        help="Recompute the split code cache even if one already exists.",
    )
    parser.add_argument(
        "--meaningful_similarity_threshold",
        type=float,
        default=0.1,
        help="Minimum max mean CLIP similarity for a group-composition code to be counted as meaningful.",
    )
    parser.add_argument(
        "--vocab_json",
        type=Path,
        default=DEFAULT_VOCAB_PATH,
        help="Path to CLIP vocabulary/templates JSON.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val"],
        help="Dataset split used for cache-backed single-cluster retrieval.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.num_samples_per_code <= 0:
        raise ValueError("num_samples_per_code must be > 0")
    if args.temperature <= 0:
        raise ValueError("temperature must be > 0")
    args.outdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_model_from_config(args.config, args.ckpt, device)

    num_groups = int(model.num_concept_groups)
    concepts_per_group = int(model.concepts_per_group)
    group_indices = validate_indices(parse_indices_arg(args.group_indices), num_groups, "group_indices")
    concept_indices = validate_indices(
        parse_indices_arg(args.concept_indices),
        concepts_per_group,
        "concept_indices",
    )

    clip_model, clip_processor = load_clip_model(args.clip_model_name, device)
    vocab = load_vocab_json(args.vocab_json)
    semantic_labels = vocab["class_labels"] + vocab["coarse_labels"] + vocab["primitive_labels"]
    class_labels = vocab["class_labels"]
    prompt_templates = vocab["prompt_templates"]
    primitive_templates = vocab["primitive_templates"]
    primitive_label_set = set(vocab["primitive_labels"])
    semantic_text_features = build_text_features(
        clip_model,
        clip_processor,
        semantic_labels,
        primitive_label_set,
        prompt_templates,
        primitive_templates,
    )
    class_text_features = build_text_features(
        clip_model,
        clip_processor,
        class_labels,
        set(),
        prompt_templates,
        primitive_templates,
    )

    single_codes = None
    composition_codes = None
    composition_meta = None
    if args.eval_mode in ("single_cluster", "both"):
        single_codes = build_single_cluster_codes(
            num_groups, concepts_per_group, group_indices, concept_indices, reference_idx=None
        )

    if args.eval_mode in ("group_composition", "both"):
        composition_codes, composition_meta = build_group_composition_codes(
            num_groups,
            concepts_per_group,
            group_indices,
            concept_indices,
            reference_idx=0,
            num_compositions=args.num_compositions,
            seed=args.seed,
        )

    code_cache = None
    code_cache_path = None
    if single_codes is not None:
        resolved_cache_path = (
            Path(args.code_cache_path)
            if args.code_cache_path is not None
            else get_default_code_cache_path(args.outdir, args.split)
        )
        _, code_loader = load_datamodule(args.config, args.split, shuffle_override=False)
        code_cache, code_cache_path = load_or_build_concept_prediction_cache(
            model,
            code_loader,
            cache_path=resolved_cache_path,
            split_name=args.split,
            max_batches=args.max_code_cache_batches,
            force_recompute=args.force_recompute_code_cache,
            device=device,
        )

    config_payload = {
        "ckpt": str(args.ckpt),
        "config": str(args.config),
        "outdir": str(args.outdir),
        "device": str(device),
        "num_samples_per_code": args.num_samples_per_code,
        "batch_size": args.batch_size,
        "seed": args.seed,
        "eval_mode": args.eval_mode,
        "split": args.split,
        "clip_model_name": args.clip_model_name,
        "group_indices": group_indices,
        "concept_indices": concept_indices,
        "num_compositions": args.num_compositions,
        "temperature": args.temperature,
        "single_cluster_generation_mode": "retrieval_topk",
        "single_cluster_topk_codes": args.num_samples_per_code,
        "meaningful_similarity_threshold": args.meaningful_similarity_threshold,
        "code_cache_path": None if code_cache_path is None else str(code_cache_path),
        "max_code_cache_batches": args.max_code_cache_batches,
        "force_recompute_code_cache": bool(args.force_recompute_code_cache),
        "vocab_json": str(args.vocab_json),
        "num_concept_groups": num_groups,
        "concepts_per_group": concepts_per_group,
        "semantic_labels": semantic_labels,
        "class_labels": class_labels,
        "labels": semantic_labels,
        "prompt_templates": prompt_templates,
        "primitive_templates": primitive_templates,
        "reference_concept_index": 0,
        "single_cluster_reference_concept_index": None,
        "group_composition_reference_concept_index": 0,
    }
    if single_codes is not None:
        config_payload["num_single_cluster_codes"] = len(single_codes)
    if composition_codes is not None:
        config_payload["num_group_composition_codes"] = len(composition_codes)
        config_payload["group_composition_metadata"] = composition_meta

    write_json(
        get_global_artifact_path(args.outdir, "summaries", "clip_semantics_config.json"),
        config_payload,
    )

    mode_summaries = {}
    if single_codes is not None:
        mode_summaries["single_cluster"] = evaluate_codes(
            "single_cluster",
            single_codes,
            model,
            clip_model,
            clip_processor,
            device,
            semantic_text_features,
            class_text_features,
            semantic_labels,
            class_labels,
            args.outdir,
            args.num_samples_per_code,
            args.batch_size,
            args.temperature,
            args.meaningful_similarity_threshold,
            code_cache,
            code_cache_path,
            output_suffix=None,
        )

    if composition_codes is not None:
        mode_summaries["group_composition"] = evaluate_codes(
            "group_composition",
            composition_codes,
            model,
            clip_model,
            clip_processor,
            device,
            semantic_text_features,
            class_text_features,
            semantic_labels,
            class_labels,
            args.outdir,
            args.num_samples_per_code,
            args.batch_size,
            args.temperature,
            args.meaningful_similarity_threshold,
            None,
            None,
            output_suffix=None,
        )

    summary_payload = {
        "ckpt": str(args.ckpt),
        "config": str(args.config),
        "vocab_json": str(args.vocab_json),
        "temperature": args.temperature,
        "single_cluster_generation_mode": "retrieval_topk",
        "single_cluster_topk_codes": args.num_samples_per_code,
        "meaningful_similarity_threshold": args.meaningful_similarity_threshold,
        "num_samples_per_code": args.num_samples_per_code,
        "split": args.split,
        "code_cache_path": None if code_cache_path is None else str(code_cache_path),
        "max_code_cache_batches": args.max_code_cache_batches,
        "modes": {},
    }
    for mode, summary in mode_summaries.items():
        summary_payload["modes"][mode] = {
            "num_codes": summary.get("num_codes", 0),
            "average_max_mean_similarity": summary.get("average_max_mean_similarity", 0.0),
            "average_dominant_semantic_prob": summary.get("average_dominant_semantic_prob", 0.0),
            "average_semantic_margin": summary.get("average_semantic_margin", 0.0),
            "average_semantic_vote_purity": summary.get("average_semantic_vote_purity", 0.0),
            "num_unique_dominant_semantic_labels": summary.get(
                "num_unique_dominant_semantic_labels", 0
            ),
        }
        if "meaningful_filtering" in summary:
            summary_payload["modes"][mode]["meaningful_filtering"] = summary["meaningful_filtering"]
    write_json(
        get_global_artifact_path(args.outdir, "summaries", "clip_semantics_summary.json"),
        summary_payload,
    )


if __name__ == "__main__":
    main()
