import argparse
from pathlib import Path
import warnings

import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mutual_info_score
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from scripts.eval.eval_utils import (
    extract_images,
    infer_soft_codes,
    load_datamodule,
    load_model_from_config,
    set_deterministic,
    write_csv,
    write_json,
)


SPLIT_CHOICES = ("train", "val", "test")
DCI_RF_N_ESTIMATORS = 100


def add_disentanglement_eval_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--ckpt",
        "--ckpt_path",
        dest="ckpt",
        type=Path,
        required=True,
        help="Path to Lightning checkpoint.",
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to model config YAML.")
    parser.add_argument(
        "--outdir",
        "--output_dir",
        dest="outdir",
        type=Path,
        required=True,
        help="Output directory.",
    )
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")
    parser.add_argument(
        "--classifier_device",
        type=str,
        default=None,
        help="Optional separate device for concept-classifier inference. When set, the full model stays on CPU.",
    )
    parser.add_argument(
        "--split_train",
        type=str,
        default="train",
        choices=SPLIT_CHOICES,
        help="Dataset split used to fit linear probes.",
    )
    parser.add_argument(
        "--split_eval",
        type=str,
        default="test",
        choices=SPLIT_CHOICES,
        help="Dataset split used to evaluate probes and compute MI/MIG.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Optional dataloader batch-size override.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Optional dataloader num_workers override.",
    )
    parser.add_argument(
        "--max_train_samples",
        type=int,
        default=0,
        help="Optional cap on the number of train samples. 0 uses the full split.",
    )
    parser.add_argument(
        "--max_eval_samples",
        type=int,
        default=0,
        help="Optional cap on the number of eval samples. 0 uses the full split.",
    )
    parser.add_argument(
        "--mi_bins",
        type=int,
        default=20,
        help="Number of bins used to discretize each latent dimension for MI estimation.",
    )
    parser.add_argument(
        "--betavae_train_samples",
        type=int,
        default=10000,
        help="Number of training samples for the BetaVAE score classifier.",
    )
    parser.add_argument(
        "--betavae_eval_samples",
        type=int,
        default=5000,
        help="Number of evaluation samples for the BetaVAE score classifier.",
    )
    parser.add_argument(
        "--betavae_batch_size",
        type=int,
        default=64,
        help="Batch size used to build each BetaVAE score sample.",
    )
    parser.add_argument(
        "--factorvae_train_samples",
        type=int,
        default=10000,
        help="Number of training vote samples for the FactorVAE score.",
    )
    parser.add_argument(
        "--factorvae_eval_samples",
        type=int,
        default=5000,
        help="Number of evaluation vote samples for the FactorVAE score.",
    )
    parser.add_argument(
        "--factorvae_batch_size",
        type=int,
        default=64,
        help="Batch size used to build each FactorVAE vote sample.",
    )
    parser.add_argument(
        "--factorvae_variance_threshold",
        type=float,
        default=0.05,
        help="Variance threshold below which latent dimensions are treated as collapsed for FactorVAE.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    return parser


def normalize_optional_count(value):
    if value is None:
        return None
    value = int(value)
    return None if value <= 0 else value


def build_deterministic_dataloader(dataset, reference_dataloader, max_samples, seed):
    dataset_indices = np.arange(len(dataset), dtype=np.int64)
    if max_samples is not None and max_samples < len(dataset_indices):
        rng = np.random.default_rng(seed)
        dataset_indices = np.sort(rng.choice(dataset_indices, size=max_samples, replace=False))
        dataset = Subset(dataset, dataset_indices.tolist())

    loader_kwargs = {
        "batch_size": reference_dataloader.batch_size,
        "shuffle": False,
        "num_workers": reference_dataloader.num_workers,
        "collate_fn": reference_dataloader.collate_fn,
        "pin_memory": reference_dataloader.pin_memory,
        "drop_last": False,
        "timeout": reference_dataloader.timeout,
        "worker_init_fn": reference_dataloader.worker_init_fn,
    }
    if reference_dataloader.num_workers > 0:
        loader_kwargs["persistent_workers"] = bool(
            getattr(reference_dataloader, "persistent_workers", False)
        )
        prefetch_factor = getattr(reference_dataloader, "prefetch_factor", None)
        if prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = prefetch_factor

    pin_memory_device = getattr(reference_dataloader, "pin_memory_device", "")
    if pin_memory_device:
        loader_kwargs["pin_memory_device"] = pin_memory_device

    multiprocessing_context = getattr(reference_dataloader, "multiprocessing_context", None)
    if multiprocessing_context is not None:
        loader_kwargs["multiprocessing_context"] = multiprocessing_context

    return DataLoader(dataset, **loader_kwargs), dataset_indices


def flatten_grouped_codes(grouped_codes):
    if grouped_codes.dim() != 3:
        raise ValueError(
            "Expected grouped concept codes with shape [N, G, K], "
            f"got shape {tuple(grouped_codes.shape)}."
        )
    return grouped_codes.reshape(grouped_codes.size(0), -1)


def extract_factor_targets_from_batch(batch, factor_names, factor_index_offset=0):
    if not isinstance(batch, dict):
        raise KeyError("Expected a dict batch so factor targets can be extracted.")

    factor_targets = {}
    factor_indices = batch.get("factor_indices")
    if factor_indices is not None:
        if not torch.is_tensor(factor_indices):
            factor_indices = torch.as_tensor(factor_indices)
        factor_indices = factor_indices.long().view(-1, factor_indices.shape[-1])
        required_width = int(factor_index_offset) + len(factor_names)
        if factor_indices.shape[-1] >= required_width:
            for factor_offset, factor_name in enumerate(factor_names, start=factor_index_offset):
                factor_targets[factor_name] = factor_indices[:, factor_offset].detach().cpu().numpy()
            return factor_targets

    for factor_name in factor_names:
        if factor_name not in batch:
            raise KeyError(
                f"Batch does not contain factor '{factor_name}' or usable factor_indices."
            )
        values = batch[factor_name]
        if not torch.is_tensor(values):
            values = torch.as_tensor(values)
        factor_targets[factor_name] = values.long().view(-1).detach().cpu().numpy()
    return factor_targets


@torch.no_grad()
def infer_predicted_latent(model, images, device, classifier_device=None):
    if classifier_device is None:
        return infer_soft_codes(model, images, device=device)

    images = images.to(classifier_device)
    _, concept_logits = model.concept_classifier(images)
    group_logits = model._reshape_concept_groups(concept_logits)
    alpha = model._posterior_alpha(group_logits)
    soft_codes = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return soft_codes.detach().cpu()


@torch.no_grad()
def extract_latents_and_factors(
    model,
    dataloader,
    split_name,
    device,
    factor_names,
    extract_factor_targets,
    classifier_device=None,
):
    model.eval()

    latent_batches = []
    factor_batches = {factor_name: [] for factor_name in factor_names}
    num_groups = None
    concepts_per_group = None

    for batch in tqdm(dataloader, desc=f"Extracting {split_name} latents", leave=False):
        images = extract_images(batch)
        soft_codes = infer_predicted_latent(
            model,
            images,
            device=device,
            classifier_device=classifier_device,
        )
        if soft_codes.dim() != 3:
            raise ValueError(
                "Expected inferred concept codes with shape [B, G, K], "
                f"got shape {tuple(soft_codes.shape)}."
            )

        batch_num_groups = int(soft_codes.size(1))
        batch_concepts_per_group = int(soft_codes.size(2))
        if num_groups is None:
            num_groups = batch_num_groups
            concepts_per_group = batch_concepts_per_group
        elif (batch_num_groups, batch_concepts_per_group) != (num_groups, concepts_per_group):
            raise ValueError(
                "Inconsistent concept-code shape across batches. "
                f"Expected {(num_groups, concepts_per_group)}, got "
                f"{(batch_num_groups, batch_concepts_per_group)}."
            )

        latent_batches.append(
            flatten_grouped_codes(soft_codes).numpy().astype(np.float32, copy=False)
        )
        batch_factors = extract_factor_targets(batch)
        for factor_name in factor_names:
            factor_batches[factor_name].append(
                batch_factors[factor_name].astype(np.int64, copy=False)
            )

    if not latent_batches:
        raise RuntimeError(f"No samples were extracted from split={split_name}.")

    latents = np.concatenate(latent_batches, axis=0)
    factors = {
        factor_name: np.concatenate(factor_batches[factor_name], axis=0)
        for factor_name in factor_names
    }
    return {
        "latents": latents,
        "factors": factors,
        "num_samples": int(latents.shape[0]),
        "latent_dim": int(latents.shape[1]),
        "num_groups": int(num_groups),
        "concepts_per_group": int(concepts_per_group),
    }


def make_linear_probe(seed):
    return LogisticRegression(
        max_iter=2000,
        multi_class="multinomial",
        solver="lbfgs",
        random_state=seed,
    )


def make_beta_vae_probe(seed):
    return LogisticRegression(
        max_iter=5000,
        multi_class="multinomial",
        solver="lbfgs",
        random_state=seed,
    )


def fit_probe_accuracy(X_train, y_train, X_eval, y_eval, seed):
    classifier = make_linear_probe(seed)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="'multi_class' was deprecated",
            category=FutureWarning,
        )
        classifier.fit(X_train, y_train)
    y_pred = classifier.predict(X_eval)
    return float(accuracy_score(y_eval, y_pred))


def make_dci_model(seed):
    return RandomForestClassifier(
        n_estimators=DCI_RF_N_ESTIMATORS,
        random_state=int(seed),
        n_jobs=-1,
    )


def unflatten_grouped_latents(latents, num_groups, concepts_per_group):
    latents = np.asarray(latents, dtype=np.float32)
    expected_dim = int(num_groups) * int(concepts_per_group)
    if latents.ndim != 2 or latents.shape[1] != expected_dim:
        raise ValueError(
            f"Expected latents with shape [N, {expected_dim}], got shape {tuple(latents.shape)}."
        )
    return latents.reshape(latents.shape[0], int(num_groups), int(concepts_per_group))


def compute_group_probe_accuracy(
    train_latents,
    train_factors,
    eval_latents,
    eval_factors,
    factor_names,
    num_groups,
    concepts_per_group,
    seed,
):
    train_grouped = unflatten_grouped_latents(train_latents, num_groups, concepts_per_group)
    eval_grouped = unflatten_grouped_latents(eval_latents, num_groups, concepts_per_group)

    group_probe_accuracy = {}
    best_group_by_factor = {}

    for group_idx in range(int(num_groups)):
        group_name = f"group_{group_idx}"
        group_probe_accuracy[group_name] = {}
        X_train_group = train_grouped[:, group_idx, :]
        X_eval_group = eval_grouped[:, group_idx, :]
        for factor_name in factor_names:
            accuracy = fit_probe_accuracy(
                X_train_group,
                train_factors[factor_name],
                X_eval_group,
                eval_factors[factor_name],
                seed=seed,
            )
            group_probe_accuracy[group_name][factor_name] = float(accuracy)

    for factor_name in factor_names:
        best_group_name = max(
            group_probe_accuracy,
            key=lambda group_name: group_probe_accuracy[group_name][factor_name],
        )
        best_group_by_factor[factor_name] = {
            "group": int(best_group_name.split("_")[-1]),
            "accuracy": float(group_probe_accuracy[best_group_name][factor_name]),
        }

    return group_probe_accuracy, best_group_by_factor


def compute_sap_scores(train_latents, train_factors, eval_latents, eval_factors, factor_names, seed):
    num_factors = len(factor_names)
    latent_dim = int(train_latents.shape[1])
    score_matrix = np.zeros((num_factors, latent_dim), dtype=np.float64)
    sap_by_factor = {}

    for factor_idx, factor_name in enumerate(factor_names):
        y_train = train_factors[factor_name]
        y_eval = eval_factors[factor_name]
        for latent_idx in range(latent_dim):
            score_matrix[factor_idx, latent_idx] = fit_probe_accuracy(
                train_latents[:, latent_idx:latent_idx + 1],
                y_train,
                eval_latents[:, latent_idx:latent_idx + 1],
                y_eval,
                seed=int(seed),
            )

        sorted_scores = np.sort(score_matrix[factor_idx])[::-1]
        top1 = float(sorted_scores[0]) if sorted_scores.size > 0 else 0.0
        top2 = float(sorted_scores[1]) if sorted_scores.size > 1 else 0.0
        sap_by_factor[factor_name] = {
            "score": float(max(0.0, top1 - top2)),
            "top1_score": top1,
            "top2_score": top2,
            "best_latent_dim": int(np.argmax(score_matrix[factor_idx])) if latent_dim > 0 else -1,
        }

    mean_sap = float(np.mean([sap_by_factor[factor_name]["score"] for factor_name in factor_names]))
    return {
        "score_matrix": score_matrix,
        "per_factor": sap_by_factor,
        "mean": mean_sap,
    }


def normalized_entropy(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size <= 1:
        return 0.0
    total = float(values.sum())
    if total <= 1e-12:
        return 0.0
    probs = values[values > 0.0] / total
    return float(-(probs * np.log(probs)).sum() / np.log(values.size))


def compute_dci_metrics(train_latents, train_factors, eval_latents, eval_factors, factor_names, seed):
    latent_dim = int(train_latents.shape[1])
    importance_matrix = np.zeros((len(factor_names), latent_dim), dtype=np.float64)
    informativeness_by_factor = {}

    for factor_idx, factor_name in enumerate(factor_names):
        classifier = make_dci_model(int(seed) + factor_idx)
        classifier.fit(train_latents, train_factors[factor_name])
        importance_matrix[factor_idx] = np.asarray(classifier.feature_importances_, dtype=np.float64)
        y_pred = classifier.predict(eval_latents)
        informativeness_by_factor[factor_name] = float(
            accuracy_score(eval_factors[factor_name], y_pred)
        )

    latent_scores = np.zeros(latent_dim, dtype=np.float64)
    for latent_idx in range(latent_dim):
        latent_importance = importance_matrix[:, latent_idx]
        if float(latent_importance.sum()) > 1e-12:
            latent_scores[latent_idx] = 1.0 - normalized_entropy(latent_importance)

    factor_scores = np.zeros(len(factor_names), dtype=np.float64)
    for factor_idx, _ in enumerate(factor_names):
        factor_importance = importance_matrix[factor_idx, :]
        if float(factor_importance.sum()) > 1e-12:
            factor_scores[factor_idx] = 1.0 - normalized_entropy(factor_importance)

    latent_weights = importance_matrix.sum(axis=0)
    factor_weights = importance_matrix.sum(axis=1)
    total_latent_weight = float(latent_weights.sum())
    total_factor_weight = float(factor_weights.sum())
    disentanglement = 0.0
    completeness = 0.0
    if total_latent_weight > 1e-12:
        disentanglement = float(np.dot(latent_scores, latent_weights / total_latent_weight))
    if total_factor_weight > 1e-12:
        completeness = float(np.dot(factor_scores, factor_weights / total_factor_weight))

    per_factor_completeness = {
        factor_name: float(factor_scores[factor_idx])
        for factor_idx, factor_name in enumerate(factor_names)
    }
    macro_informativeness = float(
        np.mean([informativeness_by_factor[factor_name] for factor_name in factor_names])
    )
    return {
        "importance_matrix": importance_matrix,
        "disentanglement": float(disentanglement),
        "completeness": float(completeness),
        "informativeness": {
            "per_factor_accuracy": informativeness_by_factor,
            "macro_accuracy": float(macro_informativeness),
        },
        "per_factor_completeness": per_factor_completeness,
        "per_latent_disentanglement": [float(score) for score in latent_scores],
    }


def build_factor_value_index(factors, factor_names):
    num_samples = int(np.asarray(factors[factor_names[0]]).shape[0])
    sample_indices = np.arange(num_samples, dtype=np.int64)
    factor_value_index = {}

    for factor_name in factor_names:
        factor_values = np.asarray(factors[factor_name], dtype=np.int64).reshape(-1)
        if factor_values.shape[0] != num_samples:
            raise ValueError(f"Factor '{factor_name}' does not match the expected sample count.")

        factor_lookup = {}
        for factor_value in np.unique(factor_values):
            factor_lookup[int(factor_value)] = sample_indices[factor_values == factor_value]
        factor_value_index[factor_name] = factor_lookup

    return factor_value_index


def sample_batch_from_pool(pool_indices, batch_size, rng):
    replace = int(pool_indices.size) < int(batch_size)
    return rng.choice(pool_indices, size=int(batch_size), replace=replace)


def compute_factor_bucket_stats(factor_value_index, factor_names):
    bucket_stats = {}
    for factor_name in factor_names:
        bucket_sizes = [int(indices.size) for indices in factor_value_index[factor_name].values()]
        bucket_stats[factor_name] = {
            "num_values": int(len(bucket_sizes)),
            "min_bucket_size": int(min(bucket_sizes)) if bucket_sizes else 0,
            "max_bucket_size": int(max(bucket_sizes)) if bucket_sizes else 0,
            "mean_bucket_size": float(np.mean(bucket_sizes)) if bucket_sizes else 0.0,
        }
    return bucket_stats


def generate_beta_vae_samples(
    latents,
    factor_value_index,
    factor_names,
    num_samples,
    batch_size,
    seed,
):
    rng = np.random.default_rng(seed)
    latents = np.asarray(latents, dtype=np.float32)
    num_factors = len(factor_names)
    features = np.zeros((int(num_samples), latents.shape[1]), dtype=np.float32)
    labels = np.zeros(int(num_samples), dtype=np.int64)

    for sample_idx in range(int(num_samples)):
        factor_idx = int(rng.integers(num_factors))
        factor_name = factor_names[factor_idx]
        factor_lookup = factor_value_index[factor_name]
        factor_values = tuple(factor_lookup.keys())
        factor_value = int(factor_values[int(rng.integers(len(factor_values)))])
        pool_indices = factor_lookup[factor_value]
        batch_1 = sample_batch_from_pool(pool_indices, batch_size, rng)
        batch_2 = sample_batch_from_pool(pool_indices, batch_size, rng)
        delta = np.abs(latents[batch_1] - latents[batch_2]).mean(axis=0)
        features[sample_idx] = delta.astype(np.float32, copy=False)
        labels[sample_idx] = factor_idx

    return features, labels


def compute_beta_vae_score(
    train_latents,
    train_factors,
    eval_latents,
    eval_factors,
    factor_names,
    train_samples,
    eval_samples,
    batch_size,
    seed,
):
    train_index = build_factor_value_index(train_factors, factor_names)
    eval_index = build_factor_value_index(eval_factors, factor_names)
    X_train, y_train = generate_beta_vae_samples(
        train_latents,
        train_index,
        factor_names,
        num_samples=int(train_samples),
        batch_size=int(batch_size),
        seed=int(seed),
    )
    X_eval, y_eval = generate_beta_vae_samples(
        eval_latents,
        eval_index,
        factor_names,
        num_samples=int(eval_samples),
        batch_size=int(batch_size),
        seed=int(seed) + 1,
    )

    classifier = make_beta_vae_probe(int(seed))
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="'multi_class' was deprecated",
            category=FutureWarning,
        )
        classifier.fit(X_train, y_train)
    accuracy = float(accuracy_score(y_eval, classifier.predict(X_eval)))

    return {
        "accuracy": accuracy,
        "train_samples": int(train_samples),
        "eval_samples": int(eval_samples),
        "batch_size": int(batch_size),
        "train_label_histogram": {
            factor_names[factor_idx]: int(count)
            for factor_idx, count in enumerate(np.bincount(y_train, minlength=len(factor_names)))
        },
        "eval_label_histogram": {
            factor_names[factor_idx]: int(count)
            for factor_idx, count in enumerate(np.bincount(y_eval, minlength=len(factor_names)))
        },
        "train_bucket_stats": compute_factor_bucket_stats(train_index, factor_names),
        "eval_bucket_stats": compute_factor_bucket_stats(eval_index, factor_names),
    }


def generate_factor_vae_votes(
    latents,
    factor_value_index,
    factor_names,
    num_samples,
    batch_size,
    global_mean,
    global_std,
    active_mask,
    seed,
):
    rng = np.random.default_rng(seed)
    latents = np.asarray(latents, dtype=np.float32)
    active_dims = np.flatnonzero(np.asarray(active_mask, dtype=bool))
    vote_matrix = np.zeros((latents.shape[1], len(factor_names)), dtype=np.int64)

    if active_dims.size == 0:
        return vote_matrix

    normalized_latents = (latents - global_mean[None, :]) / global_std[None, :]
    for _ in range(int(num_samples)):
        factor_idx = int(rng.integers(len(factor_names)))
        factor_name = factor_names[factor_idx]
        factor_lookup = factor_value_index[factor_name]
        factor_values = tuple(factor_lookup.keys())
        factor_value = int(factor_values[int(rng.integers(len(factor_values)))])
        pool_indices = factor_lookup[factor_value]
        batch_indices = sample_batch_from_pool(pool_indices, batch_size, rng)
        batch_variance = normalized_latents[batch_indices].var(axis=0)
        chosen_active_idx = int(np.argmin(batch_variance[active_dims]))
        latent_idx = int(active_dims[chosen_active_idx])
        vote_matrix[latent_idx, factor_idx] += 1

    return vote_matrix


def compute_factor_vae_score(
    train_latents,
    train_factors,
    eval_latents,
    eval_factors,
    factor_names,
    train_samples,
    eval_samples,
    batch_size,
    variance_threshold,
    seed,
):
    train_latents = np.asarray(train_latents, dtype=np.float32)
    eval_latents = np.asarray(eval_latents, dtype=np.float32)
    global_mean = train_latents.mean(axis=0, dtype=np.float64)
    global_variance = train_latents.var(axis=0, dtype=np.float64)
    active_mask = global_variance >= float(variance_threshold)
    global_std = np.sqrt(np.maximum(global_variance, float(variance_threshold)))
    num_active_latents = int(active_mask.sum())
    latent_dim = int(train_latents.shape[1])
    active_fraction = 0.0 if latent_dim <= 0 else 100.0 * num_active_latents / latent_dim
    print(f"FactorVAE active dims: {num_active_latents} / {latent_dim} ({active_fraction:.1f}%)")

    train_index = build_factor_value_index(train_factors, factor_names)
    eval_index = build_factor_value_index(eval_factors, factor_names)
    train_vote_matrix = generate_factor_vae_votes(
        train_latents,
        train_index,
        factor_names,
        num_samples=int(train_samples),
        batch_size=int(batch_size),
        global_mean=global_mean,
        global_std=global_std,
        active_mask=active_mask,
        seed=int(seed),
    )
    eval_vote_matrix = generate_factor_vae_votes(
        eval_latents,
        eval_index,
        factor_names,
        num_samples=int(eval_samples),
        batch_size=int(batch_size),
        global_mean=global_mean,
        global_std=global_std,
        active_mask=active_mask,
        seed=int(seed) + 1,
    )

    assignments = np.full(latent_dim, -1, dtype=np.int64)
    active_dims = np.flatnonzero(active_mask)
    if active_dims.size > 0:
        assignments[active_dims] = np.argmax(train_vote_matrix[active_dims], axis=1)

    def vote_accuracy(vote_matrix):
        if active_dims.size == 0:
            return 0.0
        total_votes = int(vote_matrix[active_dims].sum())
        if total_votes <= 0:
            return 0.0
        correct_votes = sum(
            int(vote_matrix[latent_idx, assignments[latent_idx]]) for latent_idx in active_dims
        )
        return float(correct_votes / total_votes)

    assignment_rows = []
    for latent_idx in range(latent_dim):
        assigned_factor_idx = int(assignments[latent_idx])
        assignment_rows.append({
            "latent_dim": int(latent_idx),
            "active": bool(active_mask[latent_idx]),
            "variance": float(global_variance[latent_idx]),
            "std": float(global_std[latent_idx]),
            "assigned_factor_index": assigned_factor_idx,
            "assigned_factor": "" if assigned_factor_idx < 0 else factor_names[assigned_factor_idx],
            "train_total_votes": int(train_vote_matrix[latent_idx].sum()),
            "train_assigned_votes": 0
            if assigned_factor_idx < 0
            else int(train_vote_matrix[latent_idx, assigned_factor_idx]),
            "eval_total_votes": int(eval_vote_matrix[latent_idx].sum()),
            "eval_assigned_votes": 0
            if assigned_factor_idx < 0
            else int(eval_vote_matrix[latent_idx, assigned_factor_idx]),
        })

    return {
        "train_accuracy": vote_accuracy(train_vote_matrix),
        "eval_accuracy": vote_accuracy(eval_vote_matrix),
        "train_samples": int(train_samples),
        "eval_samples": int(eval_samples),
        "batch_size": int(batch_size),
        "variance_threshold": float(variance_threshold),
        "num_active_latents": int(active_dims.size),
        "active_latent_dims": [int(latent_idx) for latent_idx in active_dims],
        "collapsed_latent_dims": [
            int(latent_idx) for latent_idx in np.flatnonzero(np.logical_not(active_mask))
        ],
        "train_vote_matrix": train_vote_matrix.tolist(),
        "eval_vote_matrix": eval_vote_matrix.tolist(),
        "assignments": assignment_rows,
    }


def discretize_latent_dimension(values, num_bins):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise ValueError("Cannot discretize an empty latent dimension.")

    if np.allclose(values[0], values):
        return np.zeros(values.shape[0], dtype=np.int64)

    quantiles = np.linspace(0.0, 1.0, int(num_bins) + 1)
    bin_edges = np.quantile(values, quantiles)
    bin_edges = np.unique(bin_edges)
    if bin_edges.size <= 2:
        return np.zeros(values.shape[0], dtype=np.int64)
    return np.digitize(values, bin_edges[1:-1], right=False).astype(np.int64, copy=False)


def compute_entropy(values):
    counts = np.bincount(np.asarray(values, dtype=np.int64))
    probs = counts[counts > 0].astype(np.float64)
    probs /= probs.sum()
    return float(-(probs * np.log(probs)).sum())


def compute_mi_matrix(latents, factors, factor_names, num_bins):
    num_samples, latent_dim = latents.shape
    if num_samples == 0:
        raise ValueError("Cannot compute MI with zero samples.")

    mi_matrix = np.zeros((latent_dim, len(factor_names)), dtype=np.float64)
    discretized_latents = np.zeros((num_samples, latent_dim), dtype=np.int64)
    for latent_idx in range(latent_dim):
        discretized_latents[:, latent_idx] = discretize_latent_dimension(latents[:, latent_idx], num_bins)

    for latent_idx in range(latent_dim):
        latent_codes = discretized_latents[:, latent_idx]
        for factor_idx, factor_name in enumerate(factor_names):
            mi_matrix[latent_idx, factor_idx] = mutual_info_score(
                factors[factor_name],
                latent_codes,
            )
    return mi_matrix


def compute_mig(mi_matrix, factors, factor_names):
    mig_by_factor = {}
    for factor_idx, factor_name in enumerate(factor_names):
        sorted_mi = np.sort(mi_matrix[:, factor_idx])[::-1]
        top1 = float(sorted_mi[0]) if sorted_mi.size > 0 else 0.0
        top2 = float(sorted_mi[1]) if sorted_mi.size > 1 else 0.0
        entropy = compute_entropy(factors[factor_name])
        score = 0.0 if entropy <= 1e-12 else max(0.0, (top1 - top2) / entropy)
        best_latent_dim = int(np.argmax(mi_matrix[:, factor_idx])) if mi_matrix.shape[0] > 0 else -1
        mig_by_factor[factor_name] = {
            "score": float(score),
            "entropy": float(entropy),
            "top1_mi": top1,
            "top2_mi": top2,
            "best_latent_dim": best_latent_dim,
        }
    return mig_by_factor


def min_dims_for_mi_fraction(sorted_mi, fraction):
    sorted_mi = np.asarray(sorted_mi, dtype=np.float64).reshape(-1)
    total = float(sorted_mi.sum())
    if total <= 1e-12:
        return 0
    cumulative = np.cumsum(sorted_mi) / total
    return int(np.searchsorted(cumulative, float(fraction), side="left") + 1)


def compute_topk_mi_coverage(mi_matrix, factor_names):
    coverage_by_factor = {}
    for factor_idx, factor_name in enumerate(factor_names):
        sorted_mi = np.sort(mi_matrix[:, factor_idx])[::-1]
        coverage_by_factor[factor_name] = {
            "total_mi": float(sorted_mi.sum()),
            "dims_for_50": min_dims_for_mi_fraction(sorted_mi, 0.5),
            "dims_for_80": min_dims_for_mi_fraction(sorted_mi, 0.8),
            "dims_for_90": min_dims_for_mi_fraction(sorted_mi, 0.9),
        }
    return coverage_by_factor


def compute_group_mi_summary(mi_matrix, factor_names, num_groups, concepts_per_group):
    reshaped = mi_matrix.reshape(int(num_groups), int(concepts_per_group), len(factor_names))
    group_mi_matrix = reshaped.sum(axis=1)
    per_group = {}
    best_group_by_factor = {}

    for group_idx in range(int(num_groups)):
        per_group[f"group_{group_idx}"] = {
            factor_name: float(group_mi_matrix[group_idx, factor_idx])
            for factor_idx, factor_name in enumerate(factor_names)
        }

    for factor_idx, factor_name in enumerate(factor_names):
        best_group = int(np.argmax(group_mi_matrix[:, factor_idx])) if int(num_groups) > 0 else -1
        best_group_mi = float(group_mi_matrix[best_group, factor_idx]) if best_group >= 0 else 0.0
        total_mi = float(group_mi_matrix[:, factor_idx].sum())
        fraction = 0.0 if total_mi <= 1e-12 else best_group_mi / total_mi
        best_group_by_factor[factor_name] = {
            "group": best_group,
            "mi": best_group_mi,
            "fraction_of_total_mi": float(fraction),
        }

    return {
        "matrix": group_mi_matrix,
        "per_group": per_group,
        "best_group_by_factor": best_group_by_factor,
    }


def compute_modularity(mi_matrix):
    mi_matrix = np.asarray(mi_matrix, dtype=np.float64)
    if mi_matrix.ndim != 2:
        raise ValueError(f"Expected a 2D MI matrix, got shape {tuple(mi_matrix.shape)}.")

    per_latent = []
    for latent_idx in range(mi_matrix.shape[0]):
        latent_mi = mi_matrix[latent_idx]
        score = 0.0
        if float(latent_mi.sum()) > 1e-12:
            score = 1.0 - normalized_entropy(latent_mi)
        per_latent.append(float(score))

    if not np.isfinite(mi_matrix).all():
        raise ValueError("MI matrix contains non-finite values, cannot compute modularity.")

    return {
        "per_latent": per_latent,
        "mean": float(np.mean(per_latent)) if per_latent else 0.0,
    }


def interpret_group_locality_ratio(ratio):
    if ratio >= 0.8:
        return "localized"
    if ratio >= 0.5:
        return "mixed"
    return "distributed"


def compute_group_locality(probe_accuracy, best_group_by_factor, factor_names):
    locality_by_factor = {}
    ratios = []
    for factor_name in factor_names:
        full_accuracy = float(probe_accuracy[factor_name])
        best_group = int(best_group_by_factor[factor_name]["group"])
        best_group_accuracy = float(best_group_by_factor[factor_name]["accuracy"])
        ratio = 0.0 if full_accuracy <= 1e-12 else best_group_accuracy / full_accuracy
        locality_by_factor[factor_name] = {
            "best_group": best_group,
            "best_group_accuracy": best_group_accuracy,
            "full_accuracy": full_accuracy,
            "ratio": float(ratio),
            "interpretation": interpret_group_locality_ratio(ratio),
        }
        ratios.append(ratio)

    return {
        "per_factor": locality_by_factor,
        "mean_ratio": float(np.mean(ratios)) if ratios else 0.0,
    }


def save_mi_matrix_csv(path, mi_matrix, factor_names):
    rows = []
    for latent_idx in range(mi_matrix.shape[0]):
        row = {"latent_dim": int(latent_idx)}
        for factor_idx, factor_name in enumerate(factor_names):
            row[factor_name] = float(mi_matrix[latent_idx, factor_idx])
        rows.append(row)
    write_csv(path, rows, ["latent_dim", *factor_names])


def save_group_mi_matrix_csv(path, group_mi_matrix, factor_names):
    rows = []
    for group_idx in range(group_mi_matrix.shape[0]):
        row = {"group": f"group_{int(group_idx)}", "group_index": int(group_idx)}
        for factor_idx, factor_name in enumerate(factor_names):
            row[factor_name] = float(group_mi_matrix[group_idx, factor_idx])
        rows.append(row)
    write_csv(path, rows, ["group", "group_index", *factor_names])


def save_dci_importance_matrix_csv(path, importance_matrix, factor_names):
    fieldnames = ["factor"] + [f"latent_dim_{latent_idx}" for latent_idx in range(importance_matrix.shape[1])]
    rows = []
    for factor_idx, factor_name in enumerate(factor_names):
        row = {"factor": factor_name}
        for latent_idx in range(importance_matrix.shape[1]):
            row[f"latent_dim_{latent_idx}"] = float(importance_matrix[factor_idx, latent_idx])
        rows.append(row)
    write_csv(path, rows, fieldnames)


def save_topk_mi_coverage_csv(path, topk_mi_coverage, factor_names):
    rows = []
    for factor_name in factor_names:
        metrics = topk_mi_coverage[factor_name]
        rows.append({"factor": factor_name, **metrics})
    write_csv(path, rows, ["factor", "total_mi", "dims_for_50", "dims_for_80", "dims_for_90"])


def save_factorvae_assignments_csv(path, assignment_rows):
    write_csv(
        path,
        assignment_rows,
        [
            "latent_dim",
            "active",
            "variance",
            "std",
            "assigned_factor_index",
            "assigned_factor",
            "train_total_votes",
            "train_assigned_votes",
            "eval_total_votes",
            "eval_assigned_votes",
        ],
    )


def save_per_factor_metrics_csv(path, per_factor_metrics, factor_names):
    rows = []
    for factor_name in factor_names:
        rows.append({"factor": factor_name, **per_factor_metrics[factor_name]})
    write_csv(
        path,
        rows,
        [
            "factor",
            "probe_accuracy",
            "mig",
            "entropy",
            "top1_mi",
            "top2_mi",
            "best_latent_dim",
            "dci_informativeness",
            "dci_completeness",
            "sap",
            "sap_top1",
            "sap_top2",
            "sap_best_latent_dim",
            "best_group_probe_accuracy",
            "best_group_by_probe",
            "locality_ratio",
            "locality_interpretation",
            "best_group_by_mi",
            "best_group_mi",
            "best_group_mi_fraction",
            "dims_for_50_mi",
            "dims_for_80_mi",
            "dims_for_90_mi",
            "total_mi",
        ],
    )


def save_per_group_probe_accuracy_csv(path, group_probe_accuracy, factor_names):
    rows = []
    for group_name, metrics in group_probe_accuracy.items():
        row = {
            "group": group_name,
            "group_index": int(group_name.split("_")[-1]),
            "macro_accuracy": float(np.mean([metrics[factor_name] for factor_name in factor_names])),
        }
        for factor_name in factor_names:
            row[factor_name] = float(metrics[factor_name])
        rows.append(row)

    rows.sort(key=lambda row: row["group_index"])
    write_csv(
        path,
        rows,
        ["group", "group_index", "macro_accuracy", *factor_names],
    )


def build_per_group_metrics(group_probe_accuracy, group_mi_summary, factor_names):
    per_group_metrics = {}
    for group_name, probe_metrics in group_probe_accuracy.items():
        mi_metrics = group_mi_summary["per_group"][group_name]
        macro_probe_accuracy = float(np.mean([probe_metrics[factor_name] for factor_name in factor_names]))
        total_group_mi = float(np.sum([mi_metrics[factor_name] for factor_name in factor_names]))
        best_factor_by_probe = max(factor_names, key=lambda factor_name: probe_metrics[factor_name])
        best_factor_by_mi = max(factor_names, key=lambda factor_name: mi_metrics[factor_name])
        per_group_metrics[group_name] = {
            "group_index": int(group_name.split("_")[-1]),
            "macro_probe_accuracy": macro_probe_accuracy,
            "probe_accuracy": {
                factor_name: float(probe_metrics[factor_name]) for factor_name in factor_names
            },
            "mi": {
                factor_name: float(mi_metrics[factor_name]) for factor_name in factor_names
            },
            "total_mi": total_group_mi,
            "best_factor_by_probe": {
                "factor": str(best_factor_by_probe),
                "accuracy": float(probe_metrics[best_factor_by_probe]),
            },
            "best_factor_by_mi": {
                "factor": str(best_factor_by_mi),
                "mi": float(mi_metrics[best_factor_by_mi]),
            },
        }
    return per_group_metrics


def run_disentanglement_eval(
    args,
    factor_names,
    extract_factor_targets,
    datamodule_overrides=None,
):
    set_deterministic(args.seed)
    args.outdir.mkdir(parents=True, exist_ok=True)

    classifier_device = None
    model_device = torch.device(args.device)
    if args.classifier_device is not None:
        classifier_device = torch.device(args.classifier_device)
        model_device = torch.device("cpu")

    model = load_model_from_config(args.config, args.ckpt, model_device)
    if classifier_device is not None:
        model.concept_classifier = model.concept_classifier.to(classifier_device).eval()

    train_dataset, train_reference_loader = load_datamodule(
        args.config,
        args.split_train,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        data_overrides=datamodule_overrides,
    )
    eval_dataset, eval_reference_loader = load_datamodule(
        args.config,
        args.split_eval,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        data_overrides=datamodule_overrides,
    )

    max_train_samples = normalize_optional_count(args.max_train_samples)
    max_eval_samples = normalize_optional_count(args.max_eval_samples)

    train_loader, _ = build_deterministic_dataloader(
        train_dataset,
        train_reference_loader,
        max_train_samples,
        seed=int(args.seed),
    )
    eval_loader, _ = build_deterministic_dataloader(
        eval_dataset,
        eval_reference_loader,
        max_eval_samples,
        seed=int(args.seed) + 1,
    )

    train_payload = extract_latents_and_factors(
        model=model,
        dataloader=train_loader,
        split_name=args.split_train,
        device=model_device,
        factor_names=factor_names,
        extract_factor_targets=extract_factor_targets,
        classifier_device=classifier_device,
    )
    eval_payload = extract_latents_and_factors(
        model=model,
        dataloader=eval_loader,
        split_name=args.split_eval,
        device=model_device,
        factor_names=factor_names,
        extract_factor_targets=extract_factor_targets,
        classifier_device=classifier_device,
    )

    if train_payload["latent_dim"] != eval_payload["latent_dim"]:
        raise ValueError("Train and eval latent dimensions do not match.")

    probe_accuracy = {}
    for factor_name in factor_names:
        probe_accuracy[factor_name] = fit_probe_accuracy(
            train_payload["latents"],
            train_payload["factors"][factor_name],
            eval_payload["latents"],
            eval_payload["factors"][factor_name],
            seed=int(args.seed),
        )

    macro_probe_accuracy = float(np.mean([probe_accuracy[name] for name in factor_names]))
    group_probe_accuracy, best_group_by_factor = compute_group_probe_accuracy(
        train_payload["latents"],
        train_payload["factors"],
        eval_payload["latents"],
        eval_payload["factors"],
        factor_names,
        train_payload["num_groups"],
        train_payload["concepts_per_group"],
        seed=int(args.seed),
    )
    mi_matrix = compute_mi_matrix(
        eval_payload["latents"],
        eval_payload["factors"],
        factor_names,
        args.mi_bins,
    )
    if not np.isfinite(mi_matrix).all():
        raise ValueError("MI matrix contains non-finite values.")
    mig_by_factor = compute_mig(mi_matrix, eval_payload["factors"], factor_names)
    mean_mig = float(np.mean([mig_by_factor[name]["score"] for name in factor_names]))
    dci_metrics = compute_dci_metrics(
        train_payload["latents"],
        train_payload["factors"],
        eval_payload["latents"],
        eval_payload["factors"],
        factor_names,
        seed=int(args.seed),
    )
    sap_metrics = compute_sap_scores(
        train_payload["latents"],
        train_payload["factors"],
        eval_payload["latents"],
        eval_payload["factors"],
        factor_names,
        seed=int(args.seed),
    )
    group_locality = compute_group_locality(probe_accuracy, best_group_by_factor, factor_names)
    topk_mi_coverage = compute_topk_mi_coverage(mi_matrix, factor_names)
    group_mi_summary = compute_group_mi_summary(
        mi_matrix,
        factor_names,
        train_payload["num_groups"],
        train_payload["concepts_per_group"],
    )
    per_group_metrics = build_per_group_metrics(group_probe_accuracy, group_mi_summary, factor_names)
    modularity_metrics = compute_modularity(mi_matrix)
    beta_vae_metrics = compute_beta_vae_score(
        train_payload["latents"],
        train_payload["factors"],
        eval_payload["latents"],
        eval_payload["factors"],
        factor_names,
        train_samples=int(args.betavae_train_samples),
        eval_samples=int(args.betavae_eval_samples),
        batch_size=int(args.betavae_batch_size),
        seed=int(args.seed) + 11,
    )
    factor_vae_metrics = compute_factor_vae_score(
        train_payload["latents"],
        train_payload["factors"],
        eval_payload["latents"],
        eval_payload["factors"],
        factor_names,
        train_samples=int(args.factorvae_train_samples),
        eval_samples=int(args.factorvae_eval_samples),
        batch_size=int(args.factorvae_batch_size),
        variance_threshold=float(args.factorvae_variance_threshold),
        seed=int(args.seed) + 23,
    )
    per_factor_metrics = {}
    for factor_name in factor_names:
        locality = group_locality["per_factor"][factor_name]
        mi_coverage = topk_mi_coverage[factor_name]
        group_mi = group_mi_summary["best_group_by_factor"][factor_name]
        sap_by_factor = sap_metrics["per_factor"][factor_name]
        mig_metrics = mig_by_factor[factor_name]
        per_factor_metrics[factor_name] = {
            "probe_accuracy": float(probe_accuracy[factor_name]),
            "mig": float(mig_metrics["score"]),
            "entropy": float(mig_metrics["entropy"]),
            "top1_mi": float(mig_metrics["top1_mi"]),
            "top2_mi": float(mig_metrics["top2_mi"]),
            "best_latent_dim": int(mig_metrics["best_latent_dim"]),
            "dci_informativeness": float(
                dci_metrics["informativeness"]["per_factor_accuracy"][factor_name]
            ),
            "dci_completeness": float(dci_metrics["per_factor_completeness"][factor_name]),
            "sap": float(sap_by_factor["score"]),
            "sap_top1": float(sap_by_factor["top1_score"]),
            "sap_top2": float(sap_by_factor["top2_score"]),
            "sap_best_latent_dim": int(sap_by_factor["best_latent_dim"]),
            "best_group_probe_accuracy": float(locality["best_group_accuracy"]),
            "best_group_by_probe": int(locality["best_group"]),
            "locality_ratio": float(locality["ratio"]),
            "locality_interpretation": str(locality["interpretation"]),
            "best_group_by_mi": int(group_mi["group"]),
            "best_group_mi": float(group_mi["mi"]),
            "best_group_mi_fraction": float(group_mi["fraction_of_total_mi"]),
            "dims_for_50_mi": int(mi_coverage["dims_for_50"]),
            "dims_for_80_mi": int(mi_coverage["dims_for_80"]),
            "dims_for_90_mi": int(mi_coverage["dims_for_90"]),
            "total_mi": float(mi_coverage["total_mi"]),
        }

    summary_path = args.outdir / "metrics" / "disentanglement_summary.json"
    mi_matrix_path = args.outdir / "tables" / "mi_matrix.csv"
    group_mi_matrix_path = args.outdir / "tables" / "group_mi_matrix.csv"
    per_factor_metrics_path = args.outdir / "tables" / "per_factor_metrics.csv"
    per_group_probe_accuracy_path = args.outdir / "tables" / "per_group_probe_accuracy.csv"
    dci_importance_matrix_path = args.outdir / "tables" / "dci_importance_matrix.csv"
    topk_mi_coverage_path = args.outdir / "tables" / "topk_mi_coverage.csv"
    factorvae_assignments_path = args.outdir / "tables" / "factorvae_assignments.csv"
    betavae_dataset_stats_path = args.outdir / "metrics" / "betavae_dataset_stats.json"

    save_mi_matrix_csv(mi_matrix_path, mi_matrix, factor_names)
    save_group_mi_matrix_csv(group_mi_matrix_path, group_mi_summary["matrix"], factor_names)
    save_dci_importance_matrix_csv(
        dci_importance_matrix_path,
        dci_metrics["importance_matrix"],
        factor_names,
    )
    save_topk_mi_coverage_csv(topk_mi_coverage_path, topk_mi_coverage, factor_names)
    save_factorvae_assignments_csv(factorvae_assignments_path, factor_vae_metrics["assignments"])
    save_per_factor_metrics_csv(per_factor_metrics_path, per_factor_metrics, factor_names)
    save_per_group_probe_accuracy_csv(
        per_group_probe_accuracy_path,
        group_probe_accuracy,
        factor_names,
    )
    write_json(betavae_dataset_stats_path, {
        "accuracy": float(beta_vae_metrics["accuracy"]),
        "train_samples": int(beta_vae_metrics["train_samples"]),
        "eval_samples": int(beta_vae_metrics["eval_samples"]),
        "batch_size": int(beta_vae_metrics["batch_size"]),
        "train_label_histogram": beta_vae_metrics["train_label_histogram"],
        "eval_label_histogram": beta_vae_metrics["eval_label_histogram"],
        "train_bucket_stats": beta_vae_metrics["train_bucket_stats"],
        "eval_bucket_stats": beta_vae_metrics["eval_bucket_stats"],
    })

    summary = {
        "config": str(args.config),
        "ckpt": str(args.ckpt),
        "train_split": args.split_train,
        "eval_split": args.split_eval,
        "factor_names": list(factor_names),
        "num_train_samples": int(train_payload["num_samples"]),
        "num_eval_samples": int(eval_payload["num_samples"]),
        "latent_dim": int(eval_payload["latent_dim"]),
        "num_groups": int(eval_payload["num_groups"]),
        "concepts_per_group": int(eval_payload["concepts_per_group"]),
        "hyperparameters": {
            "seed": int(args.seed),
            "batch_size": None if args.batch_size is None else int(args.batch_size),
            "num_workers": None if args.num_workers is None else int(args.num_workers),
            "max_train_samples": None if max_train_samples is None else int(max_train_samples),
            "max_eval_samples": None if max_eval_samples is None else int(max_eval_samples),
            "mi_bins": int(args.mi_bins),
            "betavae_train_samples": int(args.betavae_train_samples),
            "betavae_eval_samples": int(args.betavae_eval_samples),
            "betavae_batch_size": int(args.betavae_batch_size),
            "factorvae_train_samples": int(args.factorvae_train_samples),
            "factorvae_eval_samples": int(args.factorvae_eval_samples),
            "factorvae_batch_size": int(args.factorvae_batch_size),
            "factorvae_variance_threshold": float(args.factorvae_variance_threshold),
        },
        "beta_vae_score": float(beta_vae_metrics["accuracy"]),
        "factor_vae_score": float(factor_vae_metrics["eval_accuracy"]),
        "modularity": float(modularity_metrics["mean"]),
        "beta_vae": beta_vae_metrics,
        "factor_vae": factor_vae_metrics,
        "modularity_details": modularity_metrics,
        "metrics": {
            "probe": {
                "per_factor_accuracy": {
                    factor_name: float(probe_accuracy[factor_name]) for factor_name in factor_names
                },
                "macro_accuracy": float(macro_probe_accuracy),
                "per_group_accuracy": group_probe_accuracy,
                "best_group_by_factor": best_group_by_factor,
            },
            "mig": {
                "per_factor": mig_by_factor,
                "mean": float(mean_mig),
            },
            "dci": {
                "disentanglement": float(dci_metrics["disentanglement"]),
                "completeness": float(dci_metrics["completeness"]),
                "informativeness": dci_metrics["informativeness"],
                "per_factor_completeness": dci_metrics["per_factor_completeness"],
                "per_latent_disentanglement": dci_metrics["per_latent_disentanglement"],
            },
            "sap": {
                "per_factor": sap_metrics["per_factor"],
                "mean": float(sap_metrics["mean"]),
            },
            "beta_vae": beta_vae_metrics,
            "factor_vae": factor_vae_metrics,
            "modularity": modularity_metrics,
            "group_locality": group_locality,
            "mi_coverage": {
                "per_factor": topk_mi_coverage,
            },
            "group_mi": {
                "per_group": group_mi_summary["per_group"],
                "best_group_by_factor": group_mi_summary["best_group_by_factor"],
            },
            "per_group_metrics": per_group_metrics,
            "per_factor_metrics": per_factor_metrics,
        },
        "probe": {
            "per_factor_accuracy": {
                factor_name: float(probe_accuracy[factor_name]) for factor_name in factor_names
            },
            "macro_accuracy": float(macro_probe_accuracy),
            "per_group_accuracy": group_probe_accuracy,
            "best_group_by_factor": best_group_by_factor,
        },
        "dci": {
            "disentanglement": float(dci_metrics["disentanglement"]),
            "completeness": float(dci_metrics["completeness"]),
            "informativeness": dci_metrics["informativeness"],
            "per_factor_completeness": dci_metrics["per_factor_completeness"],
            "per_latent_disentanglement": dci_metrics["per_latent_disentanglement"],
        },
        "sap": {
            "per_factor": sap_metrics["per_factor"],
            "mean": float(sap_metrics["mean"]),
        },
        "group_locality": group_locality,
        "mig": {
            "per_factor": mig_by_factor,
            "mean": float(mean_mig),
        },
        "mi_coverage": {
            "per_factor": topk_mi_coverage,
        },
        "group_mi": {
            "per_group": group_mi_summary["per_group"],
            "best_group_by_factor": group_mi_summary["best_group_by_factor"],
        },
        "per_group_metrics": per_group_metrics,
        "per_factor_metrics": per_factor_metrics,
        "artifacts": {
            "summary_json": str(summary_path),
            "mi_matrix_csv": str(mi_matrix_path),
            "group_mi_matrix_csv": str(group_mi_matrix_path),
            "per_factor_metrics_csv": str(per_factor_metrics_path),
            "per_group_probe_accuracy_csv": str(per_group_probe_accuracy_path),
            "dci_importance_matrix_csv": str(dci_importance_matrix_path),
            "topk_mi_coverage_csv": str(topk_mi_coverage_path),
            "factorvae_assignments_csv": str(factorvae_assignments_path),
            "betavae_dataset_stats_json": str(betavae_dataset_stats_path),
        },
    }
    write_json(summary_path, summary)

    print(
        f"train_samples={train_payload['num_samples']} | "
        f"eval_samples={eval_payload['num_samples']} | "
        f"latent_dim={eval_payload['latent_dim']} | "
        f"mi_bins={int(args.mi_bins)}"
    )
    for factor_name in factor_names:
        factor_metrics = per_factor_metrics[factor_name]
        print(
            f"{factor_name}: "
            f"probe_acc={factor_metrics['probe_accuracy']:.4f} | "
            f"MIG={factor_metrics['mig']:.4f} | "
            f"DCI_info={factor_metrics['dci_informativeness']:.4f} | "
            f"SAP={factor_metrics['sap']:.4f} | "
            f"best_group_probe={factor_metrics['best_group_probe_accuracy']:.4f} | "
            f"locality={factor_metrics['locality_ratio']:.4f} | "
            f"best_probe_g={factor_metrics['best_group_by_probe']} | "
            f"best_mi_g={factor_metrics['best_group_by_mi']} | "
            f"mi80={factor_metrics['dims_for_80_mi']}"
        )
    print(
        f"macro_probe_accuracy={macro_probe_accuracy:.4f} | "
        f"mean_MIG={mean_mig:.4f} | "
        f"mean_DCI_disentanglement={dci_metrics['disentanglement']:.4f} | "
        f"mean_DCI_completeness={dci_metrics['completeness']:.4f} | "
        f"macro_DCI_informativeness={dci_metrics['informativeness']['macro_accuracy']:.4f} | "
        f"mean_SAP={sap_metrics['mean']:.4f} | "
        f"mean_group_locality_ratio={group_locality['mean_ratio']:.4f} | "
        f"BetaVAE_score={beta_vae_metrics['accuracy']:.4f} | "
        f"FactorVAE_score={factor_vae_metrics['eval_accuracy']:.4f} | "
        f"modularity={modularity_metrics['mean']:.4f}"
    )

    return summary
