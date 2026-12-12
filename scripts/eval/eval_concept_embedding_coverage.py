#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from scripts.eval.eval_generation_metrics import extract_features, load_inception_feature_extractor
from scripts.eval.eval_utils import (
    encode_images_with_clip,
    ensure_bchw,
    extract_images_and_labels,
    generate_from_concept_logits,
    get_default_code_cache_path,
    get_eval_ema_scope,
    get_code_cache_posterior_mean,
    load_clip_model,
    load_datamodule,
    load_model_from_config,
    load_or_build_concept_prediction_cache,
    make_flat_concept_labels,
    parse_indices_arg,
    set_deterministic,
    to_unit_range,
    validate_indices,
    validate_concept_prediction_cache,
    write_csv,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate label-free embedding-space concept coverage and consistency."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to model config YAML.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to Lightning checkpoint.")
    parser.add_argument(
        "--outdir",
        "--output_dir",
        dest="outdir",
        type=Path,
        required=True,
        help="Output directory.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device for model/encoder inference.")
    parser.add_argument("--split", type=str, default="train", choices=["train", "val", "test"])
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size for logits/features.")
    parser.add_argument("--num_workers", type=int, default=None, help="Optional dataloader workers.")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=None,
        help="Optional deterministic subset size for the split before logit caching.",
    )
    parser.add_argument("--subset_seed", type=int, default=0, help="Seed for --max_samples subset selection.")
    parser.add_argument("--top_a", type=int, default=64, help="Top source images per component.")
    parser.add_argument(
        "--top_source_pool_size",
        type=int,
        default=None,
        help="Sample top_a source images from the top-N ranked pool. Defaults to exact top_a.",
    )
    parser.add_argument(
        "--top_source_offset",
        type=int,
        default=0,
        help="Skip this many highest-ranked source images before selecting the top_a pool.",
    )
    parser.add_argument(
        "--image_source",
        type=str,
        default="real",
        choices=["real", "generated"],
        help="Evaluate real top-a source images or generated images conditioned on their logits.",
    )
    parser.add_argument(
        "--samples_per_source",
        type=int,
        default=1,
        help="Generated samples per selected top-a source distribution.",
    )
    parser.add_argument(
        "--generation_batch_size",
        type=int,
        default=16,
        help="Batch size for generated-image sampling.",
    )
    parser.add_argument(
        "--use_ddim",
        action="store_true",
        help="Use DDIM sampling when image_source=generated.",
    )
    parser.add_argument(
        "--num_ddim_steps",
        type=int,
        default=50,
        help="Number of DDIM steps when --use_ddim is enabled.",
    )
    parser.add_argument(
        "--ddim_eta",
        type=float,
        default=0.0,
        help="DDIM eta when --use_ddim is enabled.",
    )
    parser.add_argument(
        "--rank_by",
        type=str,
        default="raw_logit",
        choices=["raw_logit", "posterior_mean"],
        help="Score used to select top-a source images per component.",
    )
    parser.add_argument(
        "--encoders",
        type=str,
        default="clip,inception",
        help="Comma-separated embedding encoders to run: dinov2,clip,inception.",
    )
    parser.add_argument(
        "--dinov2_model_name",
        type=str,
        default="facebook/dinov2-base",
        help="Hugging Face DINOv2 model name.",
    )
    parser.add_argument("--dinov2_batch_size", type=int, default=64, help="Batch size for DINOv2 features.")
    parser.add_argument(
        "--clip_model_name",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="Hugging Face CLIP model name.",
    )
    parser.add_argument("--clip_batch_size", type=int, default=128, help="Batch size for CLIP features.")
    parser.add_argument(
        "--allow_encoder_downloads",
        action="store_true",
        help="Allow Hugging Face encoder downloads if weights are not already cached.",
    )
    parser.add_argument(
        "--knn_m_values",
        type=str,
        default="1,5,10,20",
        help="Comma-separated k values for kNN component-purity metrics.",
    )
    parser.add_argument(
        "--code_cache_path",
        type=Path,
        default=None,
        help="Optional path to save/load cached split concept logits.",
    )
    parser.add_argument(
        "--cache_only",
        action="store_true",
        help="Load --code_cache_path directly without constructing the datamodule. Generated-image eval only.",
    )
    parser.add_argument(
        "--force_recompute_code_cache",
        action="store_true",
        help="Recompute concept logits even if the cache already exists.",
    )
    parser.add_argument(
        "--target_group_indices",
        type=str,
        default=None,
        help="Comma-separated group indices. Defaults to all groups.",
    )
    parser.add_argument(
        "--target_concept_indices",
        type=str,
        default=None,
        help="Comma-separated concept indices. Defaults to all concepts.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument("--no_ema", action="store_true", help="Disable EMA scope during logit caching.")
    return parser.parse_args()


def normalize_optional_float(value):
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def format_optional_float(value, digits=4):
    if value is None:
        return "n/a"
    return f"{float(value):.{int(digits)}f}"


def format_knn_npc(summary, m=10, leave_source_out=True):
    family = "knn_purity_leave_source_out" if leave_source_out else "knn_purity"
    metrics = summary.get(family, {})
    metric = metrics.get(f"m{int(m)}")
    if not metric:
        return "n/a"
    return format_optional_float(metric.get("npc_macro"))


def effective_count(weights):
    weights = torch.as_tensor(weights, dtype=torch.float64).flatten()
    total = weights.sum()
    if total <= 0:
        return 0.0
    probs = weights / total
    probs = probs[probs > 0]
    return float(torch.exp(-(probs * probs.log()).sum()).item())


def effective_rank(prototypes):
    if prototypes.size(0) <= 1:
        return None
    centered = prototypes - prototypes.mean(dim=0, keepdim=True)
    covariance = centered.t().matmul(centered) / max(1, prototypes.size(0) - 1)
    eigvals = torch.linalg.eigvalsh(covariance).clamp_min(0.0)
    denom = (eigvals * eigvals).sum()
    if denom <= 1e-12:
        return 0.0
    return float(((eigvals.sum() * eigvals.sum()) / denom).item())


def cosine_distance_matrix(features):
    return (1.0 - features.matmul(features.t())).clamp_min(0.0)


def normalized_euclidean_distance_matrix(features):
    squared = (2.0 - 2.0 * features.matmul(features.t())).clamp_min(0.0)
    return squared.sqrt()


def pairwise_spread(features):
    if features.size(0) <= 1:
        return None
    distances = cosine_distance_matrix(features)
    upper = distances[torch.triu(torch.ones_like(distances, dtype=torch.bool), diagonal=1)]
    return float(upper.mean().item())


def pairwise_euclidean_spread(features):
    if features.size(0) <= 1:
        return None
    distances = normalized_euclidean_distance_matrix(features)
    upper = distances[torch.triu(torch.ones_like(distances, dtype=torch.bool), diagonal=1)]
    return float(upper.mean().item())


def compute_silhouette(features, labels):
    labels = np.asarray(labels)
    num_labels = int(np.unique(labels).size)
    if num_labels <= 1 or features.size(0) <= num_labels:
        return None
    try:
        from sklearn.metrics import silhouette_score
    except Exception:
        return None
    return float(silhouette_score(features.numpy(), labels, metric="cosine"))


def parse_int_list(value):
    values = []
    for raw in str(value).split(","):
        raw = raw.strip()
        if not raw:
            continue
        values.append(int(raw))
    if not values:
        raise ValueError("Expected at least one integer value.")
    return values


def parse_encoder_list(value):
    encoders = []
    for raw in str(value).split(","):
        encoder = raw.strip().lower()
        if not encoder:
            continue
        if encoder not in {"dinov2", "clip", "inception"}:
            raise ValueError(f"Unsupported encoder: {encoder}")
        if encoder not in encoders:
            encoders.append(encoder)
    if not encoders:
        raise ValueError("At least one encoder is required.")
    return encoders


def fetch_dataset_images(dataset, dataset_indices):
    images = []
    labels = []
    for dataset_index in dataset_indices.tolist():
        sample = dataset[int(dataset_index)]
        image, label = extract_images_and_labels({key: value.unsqueeze(0) if torch.is_tensor(value) and value.dim() == 3 else value for key, value in sample.items()}) if isinstance(sample, dict) else (None, None)
        if image is None:
            raise TypeError("Dataset samples must be dicts for this eval.")
        images.append(image[0])
        labels.append(int(label[0].item()))
    return torch.stack(images, dim=0).float(), torch.as_tensor(labels, dtype=torch.long)


def build_top_source_plan(
    concept_cache,
    top_a,
    top_source_pool_size,
    top_source_offset,
    rank_by,
    target_group_indices,
    target_concept_indices,
    seed,
):
    posterior = get_code_cache_posterior_mean(concept_cache).float()
    raw_logits = concept_cache["group_logits"].float()
    num_groups = int(concept_cache["num_groups"])
    concepts_per_group = int(concept_cache["concepts_per_group"])
    flat_labels = make_flat_concept_labels(num_groups, concepts_per_group)

    selected_records = []
    selected_cache_indices = []
    selected_labels = []
    selected_flat_concept_ids = []
    concept_records = []
    flat_concept_ids = []
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))

    for group_idx in target_group_indices:
        for concept_idx in target_concept_indices:
            flat_idx = int(group_idx) * concepts_per_group + int(concept_idx)
            score_tensor = raw_logits[:, group_idx, concept_idx] if rank_by == "raw_logit" else posterior[:, group_idx, concept_idx]
            source_offset = int(top_source_offset)
            if source_offset >= int(score_tensor.numel()):
                raise ValueError(
                    f"--top_source_offset={source_offset} leaves no candidates for {flat_labels[flat_idx]}."
                )
            requested_pool_count = int(top_source_pool_size or top_a)
            candidate_count = min(source_offset + requested_pool_count, int(score_tensor.numel()))
            pool_count = candidate_count - source_offset
            selected_count = min(int(top_a), int(pool_count))
            candidate_scores, candidate_positions = torch.topk(score_tensor, k=candidate_count, sorted=True)
            pool_scores = candidate_scores[source_offset:]
            pool_positions = candidate_positions[source_offset:]
            if selected_count < pool_count:
                sampled_offsets = torch.randperm(pool_count, generator=generator)[:selected_count]
                sampled_offsets, _ = sampled_offsets.sort()
                top_scores = pool_scores[sampled_offsets]
                top_positions = pool_positions[sampled_offsets]
                pool_ranks = sampled_offsets.long() + source_offset
            else:
                top_scores = pool_scores
                top_positions = pool_positions
                pool_ranks = torch.arange(selected_count, dtype=torch.long) + source_offset
            dataset_indices = concept_cache["dataset_indices"][top_positions].long()
            posterior_scores = posterior[top_positions, group_idx, concept_idx]
            raw_scores = raw_logits[top_positions, group_idx, concept_idx]

            flat_concept_ids.append(flat_idx)
            selected_cache_indices.append(top_positions)
            selected_labels.extend([flat_labels[flat_idx]] * selected_count)
            selected_flat_concept_ids.extend([flat_idx] * selected_count)
            concept_records.append(
                {
                    "flat_concept_id": flat_idx,
                    "concept_label": flat_labels[flat_idx],
                    "group_idx": int(group_idx),
                    "concept_idx": int(concept_idx),
                    "selected_count": int(selected_count),
                    "source_pool_count": int(pool_count),
                    "source_offset": int(source_offset),
                }
            )
            for rank, (pool_rank, cache_index, dataset_index, rank_score, posterior_score, raw_score) in enumerate(
                zip(pool_ranks, top_positions, dataset_indices, top_scores, posterior_scores, raw_scores)
            ):
                selected_records.append(
                    {
                        "concept_label": flat_labels[flat_idx],
                        "group_idx": int(group_idx),
                        "concept_idx": int(concept_idx),
                        "rank": int(rank),
                        "pool_rank": int(pool_rank.item()),
                        "source_offset": int(source_offset),
                        "cache_index": int(cache_index.item()),
                        "dataset_index": int(dataset_index.item()),
                        "rank_score": float(rank_score.item()),
                        "posterior_score": float(posterior_score.item()),
                        "raw_logit": float(raw_score.item()),
                    }
                )

    return {
        "posterior": posterior,
        "raw_logits": raw_logits,
        "flat_labels": flat_labels,
        "flat_concept_ids": flat_concept_ids,
        "selected_cache_indices": selected_cache_indices,
        "selected_records": selected_records,
        "selected_labels": selected_labels,
        "selected_flat_concept_ids": selected_flat_concept_ids,
        "concept_records": concept_records,
    }


def expand_plan_for_samples(plan, samples_per_source):
    samples_per_source = int(samples_per_source)
    if samples_per_source <= 0:
        raise ValueError("--samples_per_source must be > 0.")
    if samples_per_source == 1:
        return plan

    expanded_plan = dict(plan)
    expanded_plan["selected_cache_indices"] = [
        indices.repeat_interleave(samples_per_source)
        for indices in plan["selected_cache_indices"]
    ]
    expanded_plan["selected_labels"] = [
        label
        for label in plan["selected_labels"]
        for _ in range(samples_per_source)
    ]
    expanded_plan["selected_flat_concept_ids"] = [
        flat_concept_id
        for flat_concept_id in plan["selected_flat_concept_ids"]
        for _ in range(samples_per_source)
    ]
    expanded_plan["concept_records"] = [
        {
            **record,
            "source_count": int(record["selected_count"]),
            "selected_count": int(record["selected_count"]) * samples_per_source,
        }
        for record in plan["concept_records"]
    ]
    return expanded_plan


def build_evaluated_sample_records(source_records, samples_per_source):
    rows = []
    for source_record in source_records:
        for sample_repeat in range(int(samples_per_source)):
            row = dict(source_record)
            row["sample_index"] = len(rows)
            row["sample_repeat"] = int(sample_repeat)
            rows.append(row)
    return rows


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
    for start in range(0, images.size(0), batch_size):
        batch = images[start:start + batch_size]
        pixel_values = preprocess_for_dinov2(processor, batch).to(device=device, dtype=torch.float32)
        outputs = model(pixel_values=pixel_values)
        feats = outputs.last_hidden_state[:, 0].float()
        features.append(F.normalize(feats, dim=-1))
    return torch.cat(features, dim=0)


@torch.no_grad()
def compute_embeddings(encoders, images, args, device):
    embeddings = {}
    if "dinov2" in encoders:
        dinov2_model, dinov2_processor = load_dinov2_model(
            args.dinov2_model_name,
            device,
            local_files_only=not bool(args.allow_encoder_downloads),
        )
        dinov2_features = encode_images_with_dinov2(
            dinov2_model,
            dinov2_processor,
            images,
            device,
            batch_size=int(args.dinov2_batch_size),
        )
        embeddings["dinov2"] = F.normalize(dinov2_features.detach().cpu().float(), dim=-1)
    if "clip" in encoders:
        clip_model, clip_processor = load_clip_model(
            args.clip_model_name,
            device,
            local_files_only=not bool(args.allow_encoder_downloads),
        )
        clip_features = encode_images_with_clip(
            clip_model,
            clip_processor,
            images,
            device,
            batch_size=int(args.clip_batch_size),
        )
        embeddings["clip"] = F.normalize(clip_features.detach().cpu().float(), dim=-1)
    if "inception" in encoders:
        inception = load_inception_feature_extractor(device)
        inception_features = extract_features(inception, images, device, batch_size=int(args.batch_size))
        embeddings["inception"] = F.normalize(inception_features.detach().cpu().float(), dim=-1)
    return embeddings


def mean_pairwise_euclidean_cross(features_a, features_b):
    squared = (2.0 - 2.0 * features_a.matmul(features_b.t())).clamp_min(0.0)
    distances = squared.sqrt()
    return float(distances.mean().item())


def compute_energy_separation(component_features, concept_records):
    num_components = len(component_features)
    if num_components <= 1:
        return {
            "mean_nearest_energy_distance": None,
            "energy_separation_ratio": None,
            "per_component": [(None, None, None)] * num_components,
        }

    within = [
        pairwise_euclidean_spread(features)
        for features in component_features
    ]
    energy = torch.full((num_components, num_components), float("inf"), dtype=torch.float32)
    for idx in range(num_components):
        for other_idx in range(idx + 1, num_components):
            if within[idx] is None or within[other_idx] is None:
                continue
            cross = mean_pairwise_euclidean_cross(component_features[idx], component_features[other_idx])
            distance = max(0.0, 2.0 * cross - float(within[idx]) - float(within[other_idx]))
            energy[idx, other_idx] = energy[other_idx, idx] = float(distance)

    nearest_values, nearest_positions = energy.min(dim=1)
    per_component = []
    ratios = []
    distances = []
    for idx, (nearest_value, nearest_pos) in enumerate(zip(nearest_values, nearest_positions)):
        if not torch.isfinite(nearest_value):
            per_component.append((None, None, None))
            continue
        nearest_label = concept_records[int(nearest_pos.item())]["concept_label"]
        distance = float(nearest_value.item())
        ratio = None
        if within[idx] is not None and float(within[idx]) > 1e-12:
            ratio = float(distance / float(within[idx]))
            ratios.append(ratio)
        distances.append(distance)
        per_component.append((nearest_label, distance, ratio))

    return {
        "mean_nearest_energy_distance": normalize_optional_float(np.mean(distances) if distances else None),
        "energy_separation_ratio": normalize_optional_float(np.mean(ratios) if ratios else None),
        "per_component": per_component,
    }


def compute_knn_purity(features, component_ids, m_values, source_ids=None, leave_source_out=False):
    features = F.normalize(features.float().cpu(), dim=-1)
    component_ids = torch.as_tensor(component_ids, dtype=torch.long).cpu()
    num_samples = int(features.size(0))
    if num_samples <= 1:
        return {}

    allowed = torch.ones((num_samples, num_samples), dtype=torch.bool)
    allowed.fill_diagonal_(False)
    if leave_source_out:
        if source_ids is None:
            raise ValueError("source_ids are required for leave-source-out kNN purity.")
        source_ids = torch.as_tensor(source_ids, dtype=torch.long).cpu()
        allowed &= source_ids[:, None] != source_ids[None, :]

    allowed_counts = allowed.sum(dim=1)
    valid_rows = allowed_counts > 0
    if not bool(valid_rows.any()):
        return {}

    max_m = min(max(int(value) for value in m_values), int(allowed_counts[valid_rows].min().item()))
    if max_m <= 0:
        return {}

    sim = features.matmul(features.t())
    sim[~allowed] = -float("inf")
    top_indices = sim.topk(max_m, dim=1).indices
    same_component = component_ids[:, None] == component_ids[None, :]
    allowed_same = same_component & allowed
    chance = allowed_same.sum(dim=1).float() / allowed_counts.clamp_min(1).float()

    metrics = {}
    for requested_m in m_values:
        effective_m = min(int(requested_m), max_m)
        neighbors = top_indices[:, :effective_m]
        observed = (component_ids[neighbors] == component_ids[:, None]).float().mean(dim=1)
        denom = (1.0 - chance).clamp_min(1e-12)
        normalized = (observed - chance) / denom
        normalized = torch.where((1.0 - chance) > 1e-12, normalized, torch.zeros_like(normalized))

        macro_observed = []
        macro_chance = []
        macro_normalized = []
        for component_id in torch.unique(component_ids):
            mask = valid_rows & (component_ids == component_id)
            if not bool(mask.any()):
                continue
            macro_observed.append(float(observed[mask].mean().item()))
            macro_chance.append(float(chance[mask].mean().item()))
            macro_normalized.append(float(normalized[mask].mean().item()))

        key = f"m{int(requested_m)}"
        metrics[key] = {
            "requested_m": int(requested_m),
            "effective_m": int(effective_m),
            "purity_micro": normalize_optional_float(observed[valid_rows].mean().item()),
            "chance_micro": normalize_optional_float(chance[valid_rows].mean().item()),
            "npc_micro": normalize_optional_float(normalized[valid_rows].mean().item()),
            "purity_macro": normalize_optional_float(np.mean(macro_observed) if macro_observed else None),
            "chance_macro": normalize_optional_float(np.mean(macro_chance) if macro_chance else None),
            "npc_macro": normalize_optional_float(np.mean(macro_normalized) if macro_normalized else None),
        }
    return metrics


def summarize_encoder(encoder_name, features, plan, top_a):
    selected_cache_indices = plan["selected_cache_indices"]
    selected_labels = plan["selected_labels"]
    concept_records = plan["concept_records"]
    posterior = plan["posterior"]

    prototypes = []
    per_concept_rows = []
    component_features = []
    feature_offset = 0
    flat_concept_ids = plan["flat_concept_ids"]
    concept_label_by_id = {row["flat_concept_id"]: row["concept_label"] for row in concept_records}

    for concept_order, (record, cache_indices) in enumerate(zip(concept_records, selected_cache_indices)):
        current_features = features[feature_offset:feature_offset + cache_indices.numel()]
        feature_offset += cache_indices.numel()
        component_features.append(current_features)
        flat_idx = int(record["flat_concept_id"])
        weights = posterior[cache_indices].reshape(cache_indices.numel(), -1)[:, flat_idx].float()
        weights = weights / weights.sum().clamp_min(1e-12)
        prototype = F.normalize((weights[:, None] * current_features).sum(dim=0), dim=0)
        prototypes.append(prototype)
        distances_to_proto = (1.0 - current_features.matmul(prototype)).clamp_min(0.0)
        compactness = float((weights * distances_to_proto).sum().item())
        spread = normalize_optional_float(pairwise_spread(current_features))

        row = dict(record)
        row.update(
            {
                "encoder": encoder_name,
                "compactness": compactness,
                "pairwise_spread": spread,
            }
        )
        per_concept_rows.append(row)

    prototypes = torch.stack(prototypes, dim=0)
    proto_distances = cosine_distance_matrix(prototypes)
    nearest = []
    if prototypes.size(0) > 1:
        masked = proto_distances.clone()
        masked.fill_diagonal_(float("inf"))
        nearest_values, nearest_positions = masked.min(dim=1)
        upper = proto_distances[torch.triu(torch.ones_like(proto_distances, dtype=torch.bool), diagonal=1)]
        sep_mean = float(upper.mean().item())
        sep_nn = float(nearest_values.mean().item())
        nearest = [
            (concept_label_by_id[flat_concept_ids[int(pos.item())]], float(value.item()))
            for pos, value in zip(nearest_positions, nearest_values)
        ]
    else:
        sep_mean = None
        sep_nn = None
        nearest = [(None, None)]

    for row, (nearest_label, nearest_distance) in zip(per_concept_rows, nearest):
        row["nearest_concept_label"] = nearest_label
        row["nearest_prototype_distance"] = normalize_optional_float(nearest_distance)

    energy_summary = compute_energy_separation(component_features, concept_records)
    for row, (nearest_label, nearest_distance, ratio) in zip(
        per_concept_rows,
        energy_summary["per_component"],
    ):
        row["nearest_energy_concept_label"] = nearest_label
        row["nearest_energy_distance"] = normalize_optional_float(nearest_distance)
        row["energy_separation_ratio"] = normalize_optional_float(ratio)

    mean_compactness = float(np.mean([row["compactness"] for row in per_concept_rows]))
    sep_ratio = None
    if sep_mean is not None and mean_compactness > 1e-12:
        sep_ratio = float(sep_mean / mean_compactness)

    summary = {
        "encoder": encoder_name,
        "top_a": int(top_a),
        "num_components": int(prototypes.size(0)),
        "mean_compactness": mean_compactness,
        "mean_pairwise_spread": normalize_optional_float(
            np.mean(
                [
                    row["pairwise_spread"]
                    for row in per_concept_rows
                    if row["pairwise_spread"] is not None
                ]
            )
            if any(row["pairwise_spread"] is not None for row in per_concept_rows)
            else None
        ),
        "prototype_separation_mean": normalize_optional_float(sep_mean),
        "prototype_nearest_separation_mean": normalize_optional_float(sep_nn),
        "effective_prototype_rank": normalize_optional_float(effective_rank(prototypes)),
        "separation_ratio": normalize_optional_float(sep_ratio),
        "energy_base_distance": "euclidean",
        "energy_nearest_distance_mean": energy_summary["mean_nearest_energy_distance"],
        "energy_separation_ratio": energy_summary["energy_separation_ratio"],
        "silhouette": normalize_optional_float(
            compute_silhouette(features, np.asarray(selected_labels, dtype=object))
        ),
    }
    return summary, per_concept_rows, prototypes


def main():
    args = parse_args()
    if args.top_a <= 0:
        raise ValueError("--top_a must be > 0.")
    if args.top_source_pool_size is not None and int(args.top_source_pool_size) <= 0:
        raise ValueError("--top_source_pool_size must be > 0.")
    if int(args.top_source_offset) < 0:
        raise ValueError("--top_source_offset must be >= 0.")
    if args.samples_per_source <= 0:
        raise ValueError("--samples_per_source must be > 0.")
    if args.image_source == "real" and int(args.samples_per_source) != 1:
        raise ValueError("--samples_per_source must be 1 when image_source=real.")
    if args.cache_only and args.image_source != "generated":
        raise ValueError("--cache_only is only supported when image_source=generated.")
    if args.cache_only and args.code_cache_path is None:
        raise ValueError("--cache_only requires --code_cache_path.")
    args.outdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)

    encoders = parse_encoder_list(args.encoders)
    knn_m_values = parse_int_list(args.knn_m_values)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_model_from_config(args.config, args.ckpt, device)
    cache_path = args.code_cache_path or get_default_code_cache_path(args.outdir, args.split)
    if args.cache_only:
        if not cache_path.exists():
            raise FileNotFoundError(f"Code cache does not exist: {cache_path}")
        concept_cache = torch.load(cache_path, map_location="cpu")
        validate_concept_prediction_cache(
            concept_cache,
            int(model.num_concept_groups),
            int(model.concepts_per_group),
        )
        dataset = None
        subset_metadata = concept_cache.get("subset_metadata")
    else:
        dataset, dataloader = load_datamodule(
            args.config,
            args.split,
            num_workers=args.num_workers,
            batch_size=args.batch_size,
            shuffle_override=False,
            max_samples=args.max_samples,
            subset_seed=args.subset_seed,
        )
        subset_metadata = getattr(dataset, "subset_metadata", None)
        subset_indices = getattr(dataset, "subset_indices", None)

        with get_eval_ema_scope(model, use_ema=not args.no_ema):
            concept_cache, cache_path = load_or_build_concept_prediction_cache(
                model,
                dataloader,
                cache_path=cache_path,
                split_name=args.split,
                max_batches=None,
                force_recompute=args.force_recompute_code_cache,
                device=device,
                subset_metadata=subset_metadata,
                subset_indices=subset_indices,
            )

    num_groups = int(concept_cache["num_groups"])
    concepts_per_group = int(concept_cache["concepts_per_group"])
    target_group_indices = validate_indices(
        parse_indices_arg(args.target_group_indices),
        num_groups,
        "target_group_indices",
    )
    target_concept_indices = validate_indices(
        parse_indices_arg(args.target_concept_indices),
        concepts_per_group,
        "target_concept_indices",
    )

    plan = build_top_source_plan(
        concept_cache,
        top_a=args.top_a,
        top_source_pool_size=args.top_source_pool_size,
        top_source_offset=args.top_source_offset,
        rank_by=args.rank_by,
        target_group_indices=target_group_indices,
        target_concept_indices=target_concept_indices,
        seed=args.seed,
    )
    metric_plan = expand_plan_for_samples(
        plan,
        samples_per_source=int(args.samples_per_source) if args.image_source == "generated" else 1,
    )
    all_selected_dataset_indices = torch.cat(
        [
            concept_cache["dataset_indices"][indices].long()
            for indices in metric_plan["selected_cache_indices"]
        ],
        dim=0,
    )
    all_selected_cache_indices = torch.cat(metric_plan["selected_cache_indices"], dim=0).long()
    all_selected_component_ids = torch.as_tensor(metric_plan["selected_flat_concept_ids"], dtype=torch.long)
    labels = concept_cache["labels"][all_selected_cache_indices].long()
    for row in plan["selected_records"]:
        row["label"] = int(concept_cache["labels"][int(row["cache_index"])].item())

    tensor_dir = args.outdir / "tensors"
    tensor_dir.mkdir(parents=True, exist_ok=True)
    if args.image_source == "generated":
        selected_group_logits = plan["raw_logits"][all_selected_cache_indices].float()
        images = generate_from_concept_logits(
            model,
            selected_group_logits,
            num_samples=None,
            batch_size=int(args.generation_batch_size),
            use_ddim=bool(args.use_ddim),
            num_ddim_steps=int(args.num_ddim_steps),
            ddim_eta=float(args.ddim_eta),
            use_ema=not bool(args.no_ema),
        ).detach().cpu()
        torch.save(
            {
                "images": images,
                "selected_cache_indices": all_selected_cache_indices,
                "selected_dataset_indices": all_selected_dataset_indices,
                "selected_labels": labels,
                "selected_component_ids": all_selected_component_ids,
                "samples_per_source": int(args.samples_per_source),
                "use_ddim": bool(args.use_ddim),
                "num_ddim_steps": int(args.num_ddim_steps),
                "ddim_eta": float(args.ddim_eta),
            },
            tensor_dir / "generated_images.pt",
        )
    else:
        images, labels = fetch_dataset_images(dataset, all_selected_dataset_indices)
        images = ensure_bchw(images)

    embeddings = compute_embeddings(encoders, images, args, device)
    posterior = plan["posterior"]
    supports = posterior.reshape(posterior.size(0), -1).mean(dim=0)
    selected_supports = supports[plan["flat_concept_ids"]]
    effective_components = effective_count(supports)
    selected_effective_components = effective_count(selected_supports)

    write_csv(
        args.outdir / "top_sources.csv",
        plan["selected_records"],
        [
            "concept_label",
            "group_idx",
            "concept_idx",
            "rank",
            "pool_rank",
            "source_offset",
            "cache_index",
            "dataset_index",
            "rank_score",
            "posterior_score",
            "raw_logit",
            "label",
        ],
    )
    sample_records = build_evaluated_sample_records(
        plan["selected_records"],
        samples_per_source=int(args.samples_per_source) if args.image_source == "generated" else 1,
    )
    write_csv(
        args.outdir / "evaluated_samples.csv",
        sample_records,
        [
            "sample_index",
            "concept_label",
            "group_idx",
            "concept_idx",
            "rank",
            "pool_rank",
            "source_offset",
            "sample_repeat",
            "cache_index",
            "dataset_index",
            "rank_score",
            "posterior_score",
            "raw_logit",
            "label",
        ],
    )
    torch.save(
        {
            "selected_dataset_indices": all_selected_dataset_indices,
            "selected_cache_indices": all_selected_cache_indices,
            "selected_labels": labels,
            "selected_component_ids": all_selected_component_ids,
            "concept_cache_path": str(cache_path),
            "rank_by": args.rank_by,
            "max_samples": None if args.max_samples is None else int(args.max_samples),
            "subset_seed": int(args.subset_seed),
            "subset_metadata": subset_metadata,
            "top_a": int(args.top_a),
            "top_source_pool_size": int(args.top_source_pool_size or args.top_a),
            "top_source_offset": int(args.top_source_offset),
            "image_source": args.image_source,
            "samples_per_source": int(args.samples_per_source),
        },
        args.outdir / "top_source_selection.pt",
    )

    encoder_summaries = {}
    all_component_rows = []
    for encoder_name, features in embeddings.items():
        summary, rows, prototypes = summarize_encoder(encoder_name, features, metric_plan, args.top_a)
        summary["knn_purity"] = compute_knn_purity(
            features,
            all_selected_component_ids,
            knn_m_values,
            source_ids=all_selected_cache_indices,
            leave_source_out=False,
        )
        summary["knn_purity_leave_source_out"] = compute_knn_purity(
            features,
            all_selected_component_ids,
            knn_m_values,
            source_ids=all_selected_cache_indices,
            leave_source_out=True,
        )
        encoder_summaries[encoder_name] = summary
        all_component_rows.extend(rows)
        torch.save(
            {
                "features": features,
                "prototypes": prototypes,
                "selected_labels": metric_plan["selected_labels"],
                "selected_component_ids": all_selected_component_ids,
                "selected_cache_indices": all_selected_cache_indices,
                "selected_dataset_indices": all_selected_dataset_indices,
            },
            tensor_dir / f"{encoder_name}_embedding_coverage.pt",
        )

    write_csv(
        args.outdir / "component_embedding_metrics.csv",
        all_component_rows,
        [
            "encoder",
            "concept_label",
            "flat_concept_id",
            "group_idx",
            "concept_idx",
            "selected_count",
            "source_count",
            "source_pool_count",
            "source_offset",
            "compactness",
            "pairwise_spread",
            "nearest_concept_label",
            "nearest_prototype_distance",
            "nearest_energy_concept_label",
            "nearest_energy_distance",
            "energy_separation_ratio",
        ],
    )

    summary = {
        "config": str(args.config),
        "ckpt": str(args.ckpt),
        "outdir": str(args.outdir),
        "split": args.split,
        "code_cache_path": str(cache_path),
        "rank_by": args.rank_by,
        "max_samples": None if args.max_samples is None else int(args.max_samples),
        "subset_seed": int(args.subset_seed),
        "subset_metadata": subset_metadata,
        "top_a": int(args.top_a),
        "top_source_pool_size": int(args.top_source_pool_size or args.top_a),
        "top_source_offset": int(args.top_source_offset),
        "image_source": args.image_source,
        "samples_per_source": int(args.samples_per_source),
        "use_ddim": bool(args.use_ddim),
        "num_ddim_steps": int(args.num_ddim_steps),
        "ddim_eta": float(args.ddim_eta),
        "use_ema_scope": not bool(args.no_ema),
        "knn_m_values": [int(value) for value in knn_m_values],
        "num_samples": int(concept_cache["num_samples"]),
        "num_groups": num_groups,
        "concepts_per_group": concepts_per_group,
        "num_components_total": int(num_groups * concepts_per_group),
        "num_components_evaluated": int(len(plan["flat_concept_ids"])),
        "effective_components": effective_components,
        "selected_effective_components": selected_effective_components,
        "encoders": encoder_summaries,
    }
    write_json(args.outdir / "embedding_coverage_summary.json", summary)

    print(f"Saved concept embedding coverage eval to {args.outdir}")
    print(f"Effective components: {effective_components:.4f}")
    for encoder_name, encoder_summary in encoder_summaries.items():
        print(
            f"{encoder_name}: compact={format_optional_float(encoder_summary['mean_compactness'])}, "
            f"sep_nn={format_optional_float(encoder_summary['prototype_nearest_separation_mean'])}, "
            f"rank_eff={format_optional_float(encoder_summary['effective_prototype_rank'])}, "
            f"sep_ratio={format_optional_float(encoder_summary['separation_ratio'])}, "
            f"energy_ratio={format_optional_float(encoder_summary['energy_separation_ratio'])}, "
            f"npc@10_lso={format_knn_npc(encoder_summary, m=10, leave_source_out=True)}"
        )


if __name__ == "__main__":
    main()
