#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.utils import make_grid, save_image

from scripts.eval.eval_utils import (
    build_concept_activation_matrix,
    build_generation_conditioning,
    compute_concept_correlation_matrix,
    flatten_concept_index,
    generate_from_concept_code,
    get_code_cache_posterior_mean,
    get_default_code_cache_path,
    get_model_device,
    load_datamodule,
    load_model_from_config,
    load_or_build_concept_prediction_cache,
    make_prefixed_artifact_path,
    parse_indices_arg,
    set_deterministic,
    validate_indices,
    write_csv,
)

MAX_SAMPLE_GRID_NROW = 8
GROUP_NORM_EPS = 1e-8
WEIGHT_NORM_EPS = 1e-12


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compatibility-aware multi-concept generation from joint retrieval over cached train soft codes."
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
    parser.add_argument(
        "--num_samples_per_pair",
        type=int,
        default=64,
        help="Number of samples to generate per selected concept pair.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for generation and train-code caching.",
    )
    parser.add_argument(
        "--max_code_cache_batches",
        type=int,
        default=None,
        help="Optional cap on split batches used to build the code cache.",
    )
    parser.add_argument(
        "--code_cache_path",
        type=Path,
        default=None,
        help="Optional path to save/load cached split code logits.",
    )
    parser.add_argument(
        "--force_recompute_code_cache",
        action="store_true",
        help="Recompute the train soft-code cache even if one already exists.",
    )
    parser.add_argument(
        "--topk_unrelated_pairs",
        type=int,
        default=20,
        help="Number of highest-unrelatedness cross-group concept pairs to evaluate.",
    )
    parser.add_argument(
        "--joint_topk_retrieval_size",
        type=int,
        default=128,
        help="Top-k candidate pool size used before joint weighting.",
    )
    parser.add_argument(
        "--generation_mode",
        type=str,
        default="joint_real",
        choices=["joint_real", "poe_fused"],
        help="How to build the batch of joint concept codes for image generation.",
    )
    parser.add_argument(
        "--boost_target_lambda",
        type=float,
        default=0.0,
        help="Interpolation weight toward one-hot on the target groups only.",
    )
    parser.add_argument(
        "--poe_evidence_eps",
        type=float,
        default=1e-6,
        help="Minimum positive clamp for evidence values in PoE fusion.",
    )
    parser.add_argument(
        "--poe_prior_strength",
        type=float,
        default=1.0,
        help="Strength of aggregated observed prior subtraction in PoE fusion.",
    )
    parser.add_argument(
        "--use_argmax_group_filter",
        action="store_true",
        help="Require retrieved train codes to have the target concept as the argmax in both target groups.",
    )
    parser.add_argument(
        "--min_candidate_pool_size",
        type=int,
        default=1,
        help="Skip selected pairs whose valid joint retrieval pool is smaller than this threshold.",
    )
    parser.add_argument(
        "--target_group_pairs",
        type=str,
        default=None,
        help="Optional comma-separated unordered group pairs, e.g. 0-1,0-2,1-3.",
    )
    parser.add_argument(
        "--target_concept_indices",
        type=str,
        default=None,
        help="Comma-separated concept indices to evaluate in each selected group. Defaults to all concepts.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Optional dataloader num_workers override.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val"],
        help="Dataset split used for cache-backed retrieval and joint generation.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    return parser.parse_args()


def parse_group_pair_specs(value, num_groups, allow_same_group=False):
    if value is None or not value.strip():
        if allow_same_group and num_groups == 1:
            return [(0, 0)]
        return [(g1, g2) for g1 in range(num_groups) for g2 in range(g1 + 1, num_groups)]

    group_pairs = []
    seen = set()
    for pair_spec in value.split(","):
        pair_spec = pair_spec.strip()
        if not pair_spec:
            continue

        parts = [part.strip() for part in pair_spec.split("-")]
        if len(parts) != 2:
            raise ValueError(
                "Each target_group_pairs entry must have the form group_a-group_b. "
                f"Got {pair_spec!r}."
            )

        group_1, group_2 = (int(parts[0]), int(parts[1]))
        if group_1 < 0 or group_1 >= num_groups or group_2 < 0 or group_2 >= num_groups:
            raise ValueError(
                f"target_group_pairs entry {pair_spec!r} is out of range for {num_groups} groups."
            )
        if group_1 == group_2 and not allow_same_group:
            raise ValueError(f"target_group_pairs entry {pair_spec!r} must use two different groups.")

        if group_1 == group_2:
            normalized_pair = (group_1, group_2)
        else:
            normalized_pair = tuple(sorted((group_1, group_2)))
        if normalized_pair in seen:
            continue
        seen.add(normalized_pair)
        group_pairs.append(normalized_pair)

    return group_pairs


def make_pair_output_prefix(group_1, concept_1, group_2, concept_2):
    return f"group_{group_1}_concept_{concept_1}__group_{group_2}_concept_{concept_2}"


def get_pair_artifact_path(outdir, group_1, concept_1, group_2, concept_2, artifact_group, filename):
    return make_prefixed_artifact_path(
        outdir,
        artifact_group,
        make_pair_output_prefix(group_1, concept_1, group_2, concept_2),
        filename,
    )


def get_sample_grid_nrow(num_samples):
    return min(MAX_SAMPLE_GRID_NROW, int(num_samples))


def get_sample_grid_num_rows(num_samples):
    nrow = get_sample_grid_nrow(num_samples)
    return (int(num_samples) + nrow - 1) // nrow


def normalize_group_distributions(group_probs, eps=GROUP_NORM_EPS):
    group_probs = group_probs.float().clamp_min(0.0)
    denom = group_probs.sum(dim=-1, keepdim=True)
    normalized = group_probs / denom.clamp_min(float(eps))
    if bool(torch.all(denom > float(eps)).item()):
        return normalized
    uniform = torch.full_like(group_probs, 1.0 / float(group_probs.size(-1)))
    return torch.where(denom > float(eps), normalized, uniform)


def normalize_retrieval_weights(scores):
    scores = scores.float().clamp_min(0.0)
    total = scores.sum()
    if float(total.item()) <= WEIGHT_NORM_EPS:
        return torch.full_like(scores, 1.0 / float(scores.numel()))
    return scores / total


def build_pair_target_distribution(concepts_per_group, concept_1, concept_2, dtype):
    target = torch.zeros(int(concepts_per_group), dtype=dtype)
    target[int(concept_1)] += 1.0
    target[int(concept_2)] += 1.0
    return normalize_group_distributions(target)


def build_observed_group_evidence_statistics(
    code_cache,
    use_argmax_group_filter,
    evidence_eps,
):
    if "group_logits" not in code_cache:
        raise ValueError(
            "generation_mode=poe_fused requires code_cache['group_logits']. "
            "The cache builder must save pre-softplus group logits for PoE mode."
        )

    soft_codes = get_code_cache_posterior_mean(code_cache).float()
    group_logits = code_cache["group_logits"].float()
    argmax_assignments = code_cache["argmax_assignments"]
    group_evidence = F.softplus(group_logits).clamp_min(float(evidence_eps))
    num_groups = int(group_evidence.size(1))
    concepts_per_group = int(group_evidence.size(2))
    concept_observed_evidence = torch.empty(
        num_groups,
        concepts_per_group,
        concepts_per_group,
        dtype=group_evidence.dtype,
    )

    fallback = torch.full((concepts_per_group,), float(evidence_eps), dtype=group_evidence.dtype)
    group_prior_evidence = group_evidence.mean(dim=0)

    for group_idx in range(num_groups):
        group_soft_codes = soft_codes[:, group_idx]
        group_argmax = argmax_assignments[:, group_idx]
        group_vectors = group_evidence[:, group_idx]
        for concept_idx in range(concepts_per_group):
            concept_fallback = fallback.clone()
            concept_fallback[concept_idx] = 1.0
            if use_argmax_group_filter:
                mask = group_argmax == int(concept_idx)
                if mask.any():
                    observed = group_vectors[mask].mean(dim=0)
                else:
                    observed = concept_fallback
            else:
                weights = group_soft_codes[:, concept_idx]
                weight_sum = weights.sum()
                if float(weight_sum.item()) > 0.0:
                    observed = (weights.unsqueeze(1) * group_vectors).sum(dim=0) / weight_sum
                else:
                    observed = concept_fallback

            concept_observed_evidence[group_idx, concept_idx] = observed.clamp_min(float(evidence_eps))

    return group_prior_evidence, concept_observed_evidence


def fuse_group_evidence_with_observed_prior(
    evidence_1,
    evidence_2,
    prior_evidence,
    evidence_eps,
    prior_strength,
):
    fused = evidence_1.float() + evidence_2.float() - float(prior_strength) * prior_evidence.float()
    fused = fused.clamp_min(float(evidence_eps))
    return normalize_group_distributions(fused)


def enumerate_candidate_pairs(
    group_pairs,
    concept_indices,
    concepts_per_group,
    correlation_matrix,
):
    rows = []
    for group_1, group_2 in group_pairs:
        if group_1 == group_2:
            concept_pairs = [
                (concept_indices[left_idx], concept_indices[right_idx])
                for left_idx in range(len(concept_indices))
                for right_idx in range(left_idx + 1, len(concept_indices))
            ]
        else:
            concept_pairs = [
                (concept_1, concept_2)
                for concept_1 in concept_indices
                for concept_2 in concept_indices
            ]

        for concept_1, concept_2 in concept_pairs:
            flat_idx_1 = flatten_concept_index(group_1, concept_1, concepts_per_group)
            flat_idx_2 = flatten_concept_index(group_2, concept_2, concepts_per_group)
            correlation = float(correlation_matrix[flat_idx_1, flat_idx_2].item())
            unrelatedness = -correlation
            rows.append(
                {
                    "group_1": int(group_1),
                    "concept_1": int(concept_1),
                    "group_2": int(group_2),
                    "concept_2": int(concept_2),
                    "flat_idx_1": int(flat_idx_1),
                    "flat_idx_2": int(flat_idx_2),
                    "correlation": correlation,
                    "unrelatedness": unrelatedness,
                }
            )

    rows.sort(
        key=lambda row: (
            -float(row["unrelatedness"]),
            int(row["group_1"]),
            int(row["concept_1"]),
            int(row["group_2"]),
            int(row["concept_2"]),
        )
    )
    for rank, row in enumerate(rows, start=1):
        row["rank"] = int(rank)
    return rows


def compute_joint_candidate_pool(
    code_cache,
    group_1,
    concept_1,
    group_2,
    concept_2,
    use_argmax_group_filter,
):
    soft_codes = get_code_cache_posterior_mean(code_cache).float()
    argmax_assignments = code_cache["argmax_assignments"]

    score_1 = soft_codes[:, group_1, concept_1]
    score_2 = soft_codes[:, group_2, concept_2]
    joint_scores = score_1 * score_2

    candidate_indices = torch.arange(soft_codes.size(0), dtype=torch.long)
    if use_argmax_group_filter:
        if group_1 == group_2:
            mask = (
                (argmax_assignments[:, group_1] == int(concept_1))
                | (argmax_assignments[:, group_1] == int(concept_2))
            )
        else:
            mask = (
                (argmax_assignments[:, group_1] == int(concept_1))
                & (argmax_assignments[:, group_2] == int(concept_2))
            )
        candidate_indices = candidate_indices[mask]
        joint_scores = joint_scores[mask]

    return candidate_indices, joint_scores


def select_joint_retrieval_neighbors(
    candidate_indices,
    candidate_scores,
    joint_topk_retrieval_size,
):
    if candidate_indices.numel() == 0:
        raise ValueError("Cannot select retrieval neighbors from an empty candidate pool.")

    pool_size = min(int(joint_topk_retrieval_size), int(candidate_indices.numel()))
    selected_scores, selected_positions = torch.topk(candidate_scores, k=pool_size)
    selected_indices = candidate_indices[selected_positions]
    retrieval_weights = normalize_retrieval_weights(selected_scores)
    return selected_indices, selected_scores, retrieval_weights


def select_reference_soft_codes(
    code_cache,
    target_group,
    target_concept,
    num_reference_samples,
    use_argmax_group_filter,
):
    soft_codes = get_code_cache_posterior_mean(code_cache).float()
    argmax_assignments = code_cache["argmax_assignments"]

    candidate_indices = torch.arange(soft_codes.size(0), dtype=torch.long)
    if use_argmax_group_filter:
        mask = argmax_assignments[:, target_group] == int(target_concept)
        candidate_indices = candidate_indices[mask]

    if candidate_indices.numel() == 0:
        raise ValueError(
            f"No cached train codes available for reference selection "
            f"(group={target_group}, concept={target_concept})."
        )

    scores = soft_codes[candidate_indices, target_group, target_concept]
    topk = min(int(num_reference_samples), int(candidate_indices.numel()))
    _, top_positions = torch.topk(scores, k=topk)
    selected_indices = candidate_indices[top_positions]
    return soft_codes[selected_indices]


def build_joint_real_codes(
    code_cache,
    retrieved_indices,
    retrieval_weights,
    num_joint_samples,
    group_1,
    concept_1,
    group_2,
    concept_2,
    boost_target_lambda,
):
    soft_codes = get_code_cache_posterior_mean(code_cache).float()
    sampled_positions = torch.multinomial(
        retrieval_weights.float(),
        num_samples=int(num_joint_samples),
        replacement=True,
    )
    sampled_indices = retrieved_indices[sampled_positions]
    joint_codes = soft_codes[sampled_indices].clone()

    concepts_per_group = int(soft_codes.size(2))
    one_hot_targets = torch.eye(concepts_per_group, dtype=joint_codes.dtype)
    same_group_pair = int(group_1) == int(group_2)

    if boost_target_lambda > 0.0:
        if same_group_pair:
            pair_target_distribution = build_pair_target_distribution(
                concepts_per_group,
                concept_1,
                concept_2,
                joint_codes.dtype,
            )
            joint_codes[:, group_1, :] = normalize_group_distributions(
                (1.0 - float(boost_target_lambda)) * joint_codes[:, group_1, :]
                + float(boost_target_lambda) * pair_target_distribution.unsqueeze(0)
            )
        else:
            joint_codes[:, group_1, :] = normalize_group_distributions(
                (1.0 - float(boost_target_lambda)) * joint_codes[:, group_1, :]
                + float(boost_target_lambda) * one_hot_targets[concept_1].unsqueeze(0)
            )
            joint_codes[:, group_2, :] = normalize_group_distributions(
                (1.0 - float(boost_target_lambda)) * joint_codes[:, group_2, :]
                + float(boost_target_lambda) * one_hot_targets[concept_2].unsqueeze(0)
            )

    return normalize_group_distributions(joint_codes)


def build_poe_fused_codes(
    code_cache,
    retrieved_indices,
    retrieval_weights,
    num_joint_samples,
    group_1,
    concept_1,
    group_2,
    concept_2,
    group_prior_evidence,
    concept_observed_evidence,
    poe_evidence_eps,
    poe_prior_strength,
    boost_target_lambda,
):
    if group_prior_evidence is None or concept_observed_evidence is None:
        raise ValueError("PoE generation requires observed prior and concept evidence statistics.")

    soft_codes = get_code_cache_posterior_mean(code_cache).float()
    group_logits = code_cache["group_logits"].float()
    sampled_positions = torch.multinomial(
        retrieval_weights.float(),
        num_samples=int(num_joint_samples),
        replacement=True,
    )
    sampled_indices = retrieved_indices[sampled_positions]

    base_soft_codes = soft_codes[sampled_indices].clone()
    sampled_evidence = F.softplus(group_logits[sampled_indices]).clamp_min(float(poe_evidence_eps))

    concepts_per_group = int(soft_codes.size(2))
    one_hot_targets = torch.eye(concepts_per_group, dtype=base_soft_codes.dtype)
    same_group_pair = int(group_1) == int(group_2)

    if same_group_pair:
        pair_target_distribution = build_pair_target_distribution(
            concepts_per_group,
            concept_1,
            concept_2,
            base_soft_codes.dtype,
        )
        fused = fuse_group_evidence_with_observed_prior(
            sampled_evidence[:, group_1, :] + concept_observed_evidence[group_1, concept_1].unsqueeze(0),
            concept_observed_evidence[group_2, concept_2].unsqueeze(0),
            group_prior_evidence[group_1].unsqueeze(0),
            evidence_eps=poe_evidence_eps,
            prior_strength=2.0 * float(poe_prior_strength),
        )
        if boost_target_lambda > 0.0:
            fused = normalize_group_distributions(
                (1.0 - float(boost_target_lambda)) * fused
                + float(boost_target_lambda) * pair_target_distribution.unsqueeze(0)
            )
        base_soft_codes[:, group_1, :] = fused
    else:
        target_group_1 = normalize_group_distributions(
            concept_observed_evidence[group_1, concept_1]
        )
        target_group_2 = normalize_group_distributions(
            concept_observed_evidence[group_2, concept_2]
        )
        if boost_target_lambda > 0.0:
            target_group_1 = normalize_group_distributions(
                (1.0 - float(boost_target_lambda)) * target_group_1
                + float(boost_target_lambda) * one_hot_targets[concept_1]
            )
            target_group_2 = normalize_group_distributions(
                (1.0 - float(boost_target_lambda)) * target_group_2
                + float(boost_target_lambda) * one_hot_targets[concept_2]
            )
        base_soft_codes[:, group_1, :] = target_group_1.unsqueeze(0)
        base_soft_codes[:, group_2, :] = target_group_2.unsqueeze(0)

    return normalize_group_distributions(base_soft_codes)


def save_pair_outputs(
    outdir,
    group_1,
    concept_1,
    group_2,
    concept_2,
    samples,
    concept_1_reference_samples,
    concept_2_reference_samples,
    retrieved_indices,
    retrieved_scores,
    retrieval_weights,
    joint_codes,
    summary,
):
    num_representative_samples = 0 if samples is None else get_sample_grid_num_rows(samples.size(0))

    if samples is not None:
        grid = make_samples_with_reference_columns(
            samples,
            concept_1_reference_samples,
            concept_2_reference_samples,
        )
        save_image(
            grid,
            get_pair_artifact_path(outdir, group_1, concept_1, group_2, concept_2, "images", "samples.png"),
        )
        representative_samples = samples[:num_representative_samples].detach().cpu()
        torch.save(
            representative_samples,
            get_pair_artifact_path(
                outdir,
                group_1,
                concept_1,
                group_2,
                concept_2,
                "tensors",
                "representative_samples.pt",
            ),
        )
    if concept_1_reference_samples is not None:
        torch.save(
            concept_1_reference_samples[:num_representative_samples].detach().cpu(),
            get_pair_artifact_path(
                outdir,
                group_1,
                concept_1,
                group_2,
                concept_2,
                "tensors",
                "target_1_reference_samples.pt",
            ),
        )
    if concept_2_reference_samples is not None:
        torch.save(
            concept_2_reference_samples[:num_representative_samples].detach().cpu(),
            get_pair_artifact_path(
                outdir,
                group_1,
                concept_1,
                group_2,
                concept_2,
                "tensors",
                "target_2_reference_samples.pt",
            ),
        )

    if retrieved_indices is not None:
        torch.save(
            retrieved_indices.detach().cpu(),
            get_pair_artifact_path(outdir, group_1, concept_1, group_2, concept_2, "tensors", "retrieved_indices.pt"),
        )
    if retrieved_scores is not None:
        torch.save(
            retrieved_scores.detach().cpu(),
            get_pair_artifact_path(outdir, group_1, concept_1, group_2, concept_2, "tensors", "retrieved_scores.pt"),
        )
    if retrieval_weights is not None:
        torch.save(
            retrieval_weights.detach().cpu(),
            get_pair_artifact_path(outdir, group_1, concept_1, group_2, concept_2, "tensors", "retrieval_weights.pt"),
        )
    if joint_codes is not None:
        joint_codes = joint_codes.detach().cpu()
        if joint_codes.dim() != 3:
            raise ValueError("joint_codes must have shape [B, G, K].")
        torch.save(
            joint_codes,
            get_pair_artifact_path(outdir, group_1, concept_1, group_2, concept_2, "tensors", "joint_codes.pt"),
        )

    with open(
        get_pair_artifact_path(outdir, group_1, concept_1, group_2, concept_2, "summaries", "summary.json"),
        "w",
    ) as f:
        json.dump(summary, f, indent=2)


def pad_image_to_height(image, target_height, pad_value=0.0):
    if image.dim() != 3:
        raise ValueError("Expected image with shape [C, H, W].")
    if image.size(1) > target_height:
        raise ValueError("target_height must be >= image height.")
    if image.size(1) == target_height:
        return image

    pad = torch.full(
        (image.size(0), target_height - image.size(1), image.size(2)),
        float(pad_value),
        dtype=image.dtype,
    )
    return torch.cat([image, pad], dim=1)


def make_samples_with_reference_columns(samples, concept_1_reference_samples, concept_2_reference_samples):
    sample_grid = make_grid(samples.cpu(), nrow=get_sample_grid_nrow(samples.size(0)))
    if concept_1_reference_samples is None or concept_2_reference_samples is None:
        return sample_grid

    concept_1_column = make_grid(concept_1_reference_samples.cpu(), nrow=1)
    concept_2_column = make_grid(concept_2_reference_samples.cpu(), nrow=1)
    max_height = max(sample_grid.size(1), concept_1_column.size(1), concept_2_column.size(1))

    sample_grid = pad_image_to_height(sample_grid, max_height)
    concept_1_column = pad_image_to_height(concept_1_column, max_height)
    concept_2_column = pad_image_to_height(concept_2_column, max_height)
    spacer = torch.zeros(sample_grid.size(0), max_height, 2, dtype=sample_grid.dtype)

    return torch.cat(
        [sample_grid, spacer, concept_1_column, spacer, concept_2_column],
        dim=2,
    )


@torch.no_grad()
def generate_joint_and_reference_samples(
    model,
    code_cache,
    joint_codes,
    num_joint_samples,
    target_group_1,
    target_concept_1,
    target_group_2,
    target_concept_2,
    batch_size,
    use_argmax_group_filter,
):
    num_reference_samples = get_sample_grid_num_rows(num_joint_samples)
    concept_1_codes = select_reference_soft_codes(
        code_cache,
        target_group_1,
        target_concept_1,
        num_reference_samples,
        use_argmax_group_filter,
    )
    concept_2_codes = select_reference_soft_codes(
        code_cache,
        target_group_2,
        target_concept_2,
        num_reference_samples,
        use_argmax_group_filter,
    )
    if joint_codes.dim() != 3:
        raise ValueError("joint_codes must have shape [B, G, K].")
    if int(joint_codes.size(0)) != int(num_joint_samples):
        raise ValueError("joint_codes batch size does not match num_joint_samples.")
    all_codes = torch.cat([joint_codes, concept_1_codes, concept_2_codes], dim=0)
    concept_cond = build_generation_conditioning(model, all_codes)
    all_samples = generate_from_concept_code(
        model,
        all_codes,
        num_samples=None,
        batch_size=batch_size,
        concept_cond=concept_cond,
    )
    joint_end = int(num_joint_samples)
    ref_end = joint_end + int(concept_1_codes.size(0))
    return (
        all_samples[:joint_end],
        all_samples[joint_end:ref_end],
        all_samples[ref_end:ref_end + int(concept_2_codes.size(0))],
    )


@torch.no_grad()
def run_eval(args):
    if args.num_samples_per_pair <= 0:
        raise ValueError("num_samples_per_pair must be > 0.")
    if args.batch_size <= 0:
        raise ValueError("batch_size must be > 0.")
    if args.topk_unrelated_pairs <= 0:
        raise ValueError("topk_unrelated_pairs must be > 0.")
    if args.joint_topk_retrieval_size <= 0:
        raise ValueError("joint_topk_retrieval_size must be > 0.")
    if args.min_candidate_pool_size < 0:
        raise ValueError("min_candidate_pool_size must be >= 0.")
    if not 0.0 <= args.boost_target_lambda <= 1.0:
        raise ValueError("boost_target_lambda must be in [0, 1].")
    if args.poe_evidence_eps <= 0.0:
        raise ValueError("poe_evidence_eps must be > 0.")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    model = load_model_from_config(args.config, args.ckpt, device)

    num_groups = int(model.num_concept_groups)
    concepts_per_group = int(model.concepts_per_group)
    if num_groups <= 0:
        raise ValueError("Joint conditional evaluation requires at least one concept group.")
    allow_same_group_pairs = num_groups == 1

    target_concept_indices = validate_indices(
        parse_indices_arg(args.target_concept_indices),
        concepts_per_group,
        "target_concept_indices",
        deduplicate=True,
    )
    target_group_pairs = parse_group_pair_specs(
        args.target_group_pairs,
        num_groups,
        allow_same_group=allow_same_group_pairs,
    )
    if not target_group_pairs:
        raise ValueError("No valid target_group_pairs were specified.")

    cache_path = (
        Path(args.code_cache_path)
        if args.code_cache_path is not None
        else get_default_code_cache_path(args.outdir, args.split)
    )
    _, code_loader = load_datamodule(
        args.config,
        args.split,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        shuffle_override=False,
    )
    code_cache, cache_path = load_or_build_concept_prediction_cache(
        model,
        code_loader,
        cache_path=cache_path,
        split_name=args.split,
        max_batches=args.max_code_cache_batches,
        force_recompute=args.force_recompute_code_cache,
        device=get_model_device(model),
    )

    group_prior_evidence = None
    concept_observed_evidence = None
    if args.generation_mode == "poe_fused":
        if "group_logits" not in code_cache:
            raise ValueError(
                "generation_mode=poe_fused requires code_cache['group_logits']. "
                "The cache builder must save pre-softplus group logits for PoE mode."
            )
        group_prior_evidence, concept_observed_evidence = build_observed_group_evidence_statistics(
            code_cache,
            use_argmax_group_filter=args.use_argmax_group_filter,
            evidence_eps=args.poe_evidence_eps,
        )

    activation_matrix = build_concept_activation_matrix(get_code_cache_posterior_mean(code_cache))
    concept_correlation_matrix = compute_concept_correlation_matrix(activation_matrix)
    candidate_rows = enumerate_candidate_pairs(
        target_group_pairs,
        target_concept_indices,
        concepts_per_group,
        concept_correlation_matrix,
    )
    if not candidate_rows:
        raise ValueError("No valid concept pairs were available after applying the requested filters.")

    selected_pair_count = min(int(args.topk_unrelated_pairs), len(candidate_rows))
    selected_rows = [dict(row) for row in candidate_rows[:selected_pair_count]]

    config_payload = {
        "ckpt": str(args.ckpt),
        "config": str(args.config),
        "outdir": str(args.outdir),
        "split": str(args.split),
        "device": str(device),
        "num_samples_per_pair": int(args.num_samples_per_pair),
        "batch_size": int(args.batch_size),
        "max_code_cache_batches": args.max_code_cache_batches,
        "code_cache_path": str(cache_path),
        "force_recompute_code_cache": bool(args.force_recompute_code_cache),
        "topk_unrelated_pairs": int(args.topk_unrelated_pairs),
        "generation_mode": args.generation_mode,
        "joint_topk_retrieval_size": int(args.joint_topk_retrieval_size),
        "boost_target_lambda": float(args.boost_target_lambda),
        "poe_evidence_eps": float(args.poe_evidence_eps),
        "poe_prior_strength": float(args.poe_prior_strength),
        "use_argmax_group_filter": bool(args.use_argmax_group_filter),
        "min_candidate_pool_size": int(args.min_candidate_pool_size),
        "target_group_pairs": [[int(group_1), int(group_2)] for group_1, group_2 in target_group_pairs],
        "target_concept_indices": target_concept_indices,
        "num_groups": num_groups,
        "concepts_per_group": concepts_per_group,
        "single_group_mode": bool(allow_same_group_pairs),
        "cached_num_samples": int(code_cache["num_samples"]),
        "num_candidate_pairs": int(len(candidate_rows)),
        "num_selected_pairs": int(selected_pair_count),
        "sample_grid_nrow": int(get_sample_grid_nrow(args.num_samples_per_pair)),
        "reference_column_length": int(get_sample_grid_num_rows(args.num_samples_per_pair)),
    }
    with open(args.outdir / "joint_concept_generation_config.json", "w") as f:
        json.dump(config_payload, f, indent=2)

    torch.save(concept_correlation_matrix, args.outdir / "global_concept_correlation_matrix.pt")
    write_csv(
        args.outdir / "concept_pair_ranking.csv",
        candidate_rows,
        [
            "rank",
            "group_1",
            "concept_1",
            "group_2",
            "concept_2",
            "flat_idx_1",
            "flat_idx_2",
            "correlation",
            "unrelatedness",
        ],
    )
    write_csv(
        args.outdir / "selected_concept_pairs.csv",
        selected_rows,
        [
            "rank",
            "group_1",
            "concept_1",
            "group_2",
            "concept_2",
            "flat_idx_1",
            "flat_idx_2",
            "correlation",
            "unrelatedness",
        ],
    )

    processed_rows = []
    for selected_idx, row in enumerate(selected_rows, start=1):
        group_1 = int(row["group_1"])
        concept_1 = int(row["concept_1"])
        group_2 = int(row["group_2"])
        concept_2 = int(row["concept_2"])
        artifact_prefix = make_pair_output_prefix(group_1, concept_1, group_2, concept_2)

        candidate_indices, candidate_scores = compute_joint_candidate_pool(
            code_cache,
            group_1,
            concept_1,
            group_2,
            concept_2,
            args.use_argmax_group_filter,
        )
        candidate_pool_size = int(candidate_indices.numel())
        skipped_reason = ""

        if candidate_pool_size == 0:
            skipped_reason = "empty_candidate_pool"
        elif candidate_pool_size < int(args.min_candidate_pool_size):
            skipped_reason = "candidate_pool_below_minimum"

        summary = {
            "rank": int(row["rank"]),
            "target_group_1": group_1,
            "target_concept_1": concept_1,
            "target_group_2": group_2,
            "target_concept_2": concept_2,
            "same_group_pair": bool(group_1 == group_2),
            "correlation": float(row["correlation"]),
            "unrelatedness": float(row["unrelatedness"]),
            "generation_mode": args.generation_mode,
            "boost_target_lambda": float(args.boost_target_lambda),
            "poe_evidence_eps": float(args.poe_evidence_eps),
            "poe_prior_strength": float(args.poe_prior_strength),
            "candidate_pool_size": int(candidate_pool_size),
            "selected_neighbor_count": 0,
            "num_joint_codes": 0,
            "joint_codes_source": "",
            "cache_path": str(cache_path),
            "skipped_reason": skipped_reason,
        }

        if skipped_reason:
            save_pair_outputs(
                args.outdir,
                group_1,
                concept_1,
                group_2,
                concept_2,
                samples=None,
                concept_1_reference_samples=None,
                concept_2_reference_samples=None,
                retrieved_indices=None,
                retrieved_scores=None,
                retrieval_weights=None,
                joint_codes=None,
                summary=summary,
            )
            processed_rows.append(
                {
                    "rank": int(row["rank"]),
                    "group_1": group_1,
                    "concept_1": concept_1,
                    "group_2": group_2,
                    "concept_2": concept_2,
                    "flat_idx_1": int(row["flat_idx_1"]),
                    "flat_idx_2": int(row["flat_idx_2"]),
                    "correlation": float(row["correlation"]),
                    "unrelatedness": float(row["unrelatedness"]),
                    "candidate_pool_size": int(candidate_pool_size),
                    "selected_neighbor_count": 0,
                    "generation_mode": args.generation_mode,
                    "joint_codes_source": "",
                    "skipped_reason": skipped_reason,
                    "artifact_prefix": artifact_prefix,
                }
            )
            print(
                f"[{selected_idx}/{selected_pair_count}] Skipped pair "
                f"(g{group_1}, c{concept_1}) x (g{group_2}, c{concept_2}): {skipped_reason}"
            )
            continue

        retrieved_indices, retrieved_scores, retrieval_weights = select_joint_retrieval_neighbors(
            candidate_indices,
            candidate_scores,
            args.joint_topk_retrieval_size,
        )
        if args.generation_mode == "joint_real":
            joint_codes = build_joint_real_codes(
                code_cache,
                retrieved_indices,
                retrieval_weights,
                args.num_samples_per_pair,
                group_1,
                concept_1,
                group_2,
                concept_2,
                args.boost_target_lambda,
            )
            summary["joint_codes_source"] = "retrieved_real_posterior_mean_codes"
        else:
            joint_codes = build_poe_fused_codes(
                code_cache,
                retrieved_indices,
                retrieval_weights,
                args.num_samples_per_pair,
                group_1,
                concept_1,
                group_2,
                concept_2,
                group_prior_evidence,
                concept_observed_evidence,
                args.poe_evidence_eps,
                args.poe_prior_strength,
                args.boost_target_lambda,
            )
            summary["joint_codes_source"] = "sampled_joint_pool_fused_codes"
        summary["num_joint_codes"] = int(joint_codes.size(0))
        samples, concept_1_reference_samples, concept_2_reference_samples = generate_joint_and_reference_samples(
            model,
            code_cache,
            joint_codes,
            args.num_samples_per_pair,
            group_1,
            concept_1,
            group_2,
            concept_2,
            args.batch_size,
            args.use_argmax_group_filter,
        )

        summary["selected_neighbor_count"] = int(retrieved_indices.numel())
        save_pair_outputs(
            args.outdir,
            group_1,
            concept_1,
            group_2,
            concept_2,
            samples=samples,
            concept_1_reference_samples=concept_1_reference_samples,
            concept_2_reference_samples=concept_2_reference_samples,
            retrieved_indices=retrieved_indices,
            retrieved_scores=retrieved_scores,
            retrieval_weights=retrieval_weights,
            joint_codes=joint_codes,
            summary=summary,
        )
        processed_rows.append(
            {
                "rank": int(row["rank"]),
                "group_1": group_1,
                "concept_1": concept_1,
                "group_2": group_2,
                "concept_2": concept_2,
                "flat_idx_1": int(row["flat_idx_1"]),
                "flat_idx_2": int(row["flat_idx_2"]),
                "correlation": float(row["correlation"]),
                "unrelatedness": float(row["unrelatedness"]),
                "candidate_pool_size": int(candidate_pool_size),
                "selected_neighbor_count": int(retrieved_indices.numel()),
                "generation_mode": args.generation_mode,
                "joint_codes_source": summary["joint_codes_source"],
                "skipped_reason": "",
                "artifact_prefix": artifact_prefix,
            }
        )
        print(
            f"[{selected_idx}/{selected_pair_count}] Saved joint generation for "
            f"(g{group_1}, c{concept_1}) x (g{group_2}, c{concept_2})"
    )

    write_csv(
        args.outdir / "joint_pair_generation_summary.csv",
        processed_rows,
        [
            "rank",
            "group_1",
            "concept_1",
            "group_2",
            "concept_2",
            "flat_idx_1",
            "flat_idx_2",
            "correlation",
            "unrelatedness",
            "candidate_pool_size",
            "selected_neighbor_count",
            "generation_mode",
            "joint_codes_source",
            "skipped_reason",
            "artifact_prefix",
        ],
    )


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)
    run_eval(args)


if __name__ == "__main__":
    main()
