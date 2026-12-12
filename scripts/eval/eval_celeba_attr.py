#!/usr/bin/env python3
"""Evaluate how much CelebA attribute information is present in predicted concept codes.

This script treats the model's predicted concept code as a frozen representation and
measures how well simple linear probes recover CelebA's binary attributes on held-out
data. It reports Average Precision (AP) as the headline metric, plus AUROC,
balanced accuracy, held-out cross-entropy, information gain, and group-locality /
MI-based structure diagnostics.
"""

import argparse
from pathlib import Path
import warnings

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)

from scripts.eval.disentanglement_eval_common import (
    build_deterministic_dataloader,
    compute_group_mi_summary,
    compute_mi_matrix,
    compute_modularity,
    compute_topk_mi_coverage,
    extract_factor_targets_from_batch,
    extract_latents_and_factors,
    interpret_group_locality_ratio,
    normalize_optional_count,
    save_group_mi_matrix_csv,
    save_mi_matrix_csv,
    unflatten_grouped_latents,
)
from scripts.eval.eval_utils import (
    load_datamodule,
    load_model_from_config,
    set_deterministic,
    write_csv,
    write_json,
)


SPLIT_CHOICES = ("train", "val", "test")
SERIALIZATION_EPS = 1e-12


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate how much information CelebA attributes reveal in the predicted concept code."
        )
    )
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
    parser.add_argument("--device", type=str, default="cuda", help="Device used for model inference.")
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
        help="Dataset split used to fit the attribute probes.",
    )
    parser.add_argument(
        "--split_eval",
        type=str,
        default="test",
        choices=SPLIT_CHOICES,
        help="Dataset split used to evaluate the probes.",
    )
    parser.add_argument(
        "--code_mode",
        type=str,
        default="soft",
        choices=("soft", "hard"),
        help="Use grouped concept probabilities or argmax one-hot codes as probe features.",
    )
    parser.add_argument(
        "--attributes",
        type=str,
        default="",
        help="Optional comma-separated subset of CelebA attributes to evaluate. Default uses all 40.",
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
        help="Number of bins used to discretize each feature dimension for MI estimation.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    return parser.parse_args()


def resolve_attr_names(dataset):
    for current in (dataset, getattr(dataset, "dataset", None)):
        if current is None:
            continue
        attr_names = getattr(current, "attr_names", None)
        if attr_names is not None:
            normalized = tuple(
                name
                for name in (str(raw_name).strip() for raw_name in attr_names)
                if name
            )
            if normalized:
                return normalized
    raise ValueError("Could not infer CelebA attribute names from the loaded dataset.")


def select_attribute_names(all_attr_names, requested_attributes):
    if not requested_attributes:
        return tuple(all_attr_names)

    requested = tuple(part.strip() for part in requested_attributes.split(",") if part.strip())
    if not requested:
        return tuple(all_attr_names)

    missing = sorted(set(requested) - set(all_attr_names))
    if missing:
        raise ValueError(
            f"Unknown CelebA attributes requested: {missing}. "
            f"Available attributes: {list(all_attr_names)}"
        )
    return requested


def convert_latents_code_mode(latents, num_groups, concepts_per_group, code_mode):
    grouped = unflatten_grouped_latents(latents, num_groups, concepts_per_group)
    if code_mode == "soft":
        return grouped.reshape(grouped.shape[0], -1).astype(np.float32, copy=False)

    assignments = np.argmax(grouped, axis=-1)
    hard_grouped = np.eye(int(concepts_per_group), dtype=np.float32)[assignments]
    return hard_grouped.reshape(hard_grouped.shape[0], -1)


def make_feature_names(num_groups, concepts_per_group):
    return [
        f"group_{group_idx}_concept_{concept_idx}"
        for group_idx in range(int(num_groups))
        for concept_idx in range(int(concepts_per_group))
    ]


def parse_feature_name(feature_name):
    parts = feature_name.split("_")
    if len(parts) != 4 or parts[0] != "group" or parts[2] != "concept":
        raise ValueError(f"Unexpected feature name format: {feature_name!r}.")
    return int(parts[1]), int(parts[3])


def make_binary_probe(seed):
    return LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        random_state=int(seed),
    )


def binary_entropy(labels):
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    positive_rate = float(labels.mean()) if labels.size > 0 else 0.0
    if positive_rate <= SERIALIZATION_EPS or positive_rate >= 1.0 - SERIALIZATION_EPS:
        return 0.0
    negative_rate = 1.0 - positive_rate
    return float(
        -(positive_rate * np.log(positive_rate) + negative_rate * np.log(negative_rate))
    )


def finite_or_none(value):
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def probability_for_positive_class(classifier, X_eval):
    classes = np.asarray(classifier.classes_, dtype=np.int64)
    if classes.shape[0] != 2 or 1 not in classes:
        raise ValueError(
            "CelebA attribute probes require binary targets with classes {0, 1}. "
            f"Got classes={classes.tolist()}."
        )
    positive_index = int(np.flatnonzero(classes == 1)[0])
    return classifier.predict_proba(X_eval)[:, positive_index]


def fit_and_evaluate_binary_probe(X_train, y_train, X_eval, y_eval, seed):
    y_train = np.asarray(y_train, dtype=np.int64).reshape(-1)
    y_eval = np.asarray(y_eval, dtype=np.int64).reshape(-1)
    unique_train = np.unique(y_train)
    unique_eval = np.unique(y_eval)
    if unique_train.size < 2:
        raise ValueError(
            "Cannot fit a binary CelebA attribute probe when the training split has only one label "
            f"value. Saw labels={unique_train.tolist()}."
        )

    classifier = make_binary_probe(seed)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning)
        classifier.fit(X_train, y_train)

    positive_probability = probability_for_positive_class(classifier, X_eval)
    y_pred = (positive_probability >= 0.5).astype(np.int64, copy=False)

    entropy = binary_entropy(y_eval)
    cross_entropy = log_loss(y_eval, positive_probability, labels=[0, 1])
    information_gain = float(entropy - cross_entropy)
    normalized_information_gain = 0.0
    if entropy > SERIALIZATION_EPS:
        normalized_information_gain = float(information_gain / entropy)

    average_precision = None
    auroc = None
    balanced_accuracy = None
    f1 = None
    if unique_eval.size >= 2:
        average_precision = float(average_precision_score(y_eval, positive_probability))
        auroc = float(roc_auc_score(y_eval, positive_probability))
        balanced_accuracy = float(balanced_accuracy_score(y_eval, y_pred))
        f1 = float(f1_score(y_eval, y_pred, zero_division=0))

    return classifier, {
        "average_precision": average_precision,
        "auroc": auroc,
        "accuracy": float(accuracy_score(y_eval, y_pred)),
        "balanced_accuracy": balanced_accuracy,
        "f1": f1,
        "brier": float(brier_score_loss(y_eval, positive_probability)),
        "cross_entropy_nats": float(cross_entropy),
        "entropy_nats": float(entropy),
        "information_gain_nats": float(information_gain),
        "normalized_information_gain": float(normalized_information_gain),
        "train_positive_rate": float(y_train.mean()),
        "eval_positive_rate": float(y_eval.mean()),
    }


def compute_group_average_precision(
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

    group_ap = {}
    best_group_by_factor = {}

    for group_idx in range(int(num_groups)):
        group_name = f"group_{group_idx}"
        group_ap[group_name] = {}
        X_train_group = train_grouped[:, group_idx, :]
        X_eval_group = eval_grouped[:, group_idx, :]
        for factor_offset, factor_name in enumerate(factor_names):
            _, metrics = fit_and_evaluate_binary_probe(
                X_train_group,
                train_factors[factor_name],
                X_eval_group,
                eval_factors[factor_name],
                seed=int(seed) + factor_offset,
            )
            group_ap[group_name][factor_name] = metrics["average_precision"]

    for factor_name in factor_names:
        candidate_groups = []
        for group_name, metrics in group_ap.items():
            ap = metrics[factor_name]
            if ap is not None and np.isfinite(ap):
                candidate_groups.append((group_name, float(ap)))

        if not candidate_groups:
            best_group_by_factor[factor_name] = {"group": -1, "average_precision": None}
            continue

        best_group_name, best_ap = max(candidate_groups, key=lambda item: item[1])
        best_group_by_factor[factor_name] = {
            "group": int(best_group_name.split("_")[-1]),
            "average_precision": float(best_ap),
        }

    return group_ap, best_group_by_factor


def finite_mean(values):
    finite_values = [float(value) for value in values if value is not None and np.isfinite(value)]
    if not finite_values:
        return None
    return float(np.mean(finite_values))


def save_per_group_average_precision_csv(path, group_average_precision, factor_names):
    rows = []
    for group_name, metrics in group_average_precision.items():
        row = {
            "group": group_name,
            "group_index": int(group_name.split("_")[-1]),
            "macro_average_precision": finite_mean([metrics[factor_name] for factor_name in factor_names]),
        }
        for factor_name in factor_names:
            row[factor_name] = finite_or_none(metrics[factor_name])
        rows.append(row)

    rows.sort(key=lambda row: row["group_index"])
    write_csv(path, rows, ["group", "group_index", "macro_average_precision", *factor_names])


def save_attribute_probe_coefficients(path, attribute_probes, feature_names):
    rows = []
    for attribute_name, classifier in attribute_probes.items():
        coef = np.asarray(classifier.coef_, dtype=np.float64)
        if coef.ndim != 2 or coef.shape[0] != 1:
            raise ValueError(
                "CelebA attribute probe coefficients are expected to have shape [1, D]. "
                f"Got shape {tuple(coef.shape)} for attribute={attribute_name!r}."
            )
        for feature_idx, coefficient in enumerate(coef[0]):
            feature_name = feature_names[feature_idx]
            group_idx, concept_idx = parse_feature_name(feature_name)
            rows.append(
                {
                    "attribute": attribute_name,
                    "feature_idx": int(feature_idx),
                    "feature_name": feature_name,
                    "group_idx": int(group_idx),
                    "concept_idx": int(concept_idx),
                    "coefficient": float(coefficient),
                    "abs_coefficient": float(abs(coefficient)),
                }
            )

    rows.sort(key=lambda row: (row["attribute"], -row["abs_coefficient"], row["feature_idx"]))
    write_csv(
        path,
        rows,
        [
            "attribute",
            "feature_idx",
            "feature_name",
            "group_idx",
            "concept_idx",
            "coefficient",
            "abs_coefficient",
        ],
    )


def run_celeba_attribute_eval(args):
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

    datamodule_overrides = {"include_metadata": True}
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

    all_attr_names = resolve_attr_names(train_dataset)
    factor_names = select_attribute_names(all_attr_names, args.attributes)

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

    def extract_factor_targets(batch):
        return extract_factor_targets_from_batch(batch, factor_names)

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

    X_train = convert_latents_code_mode(
        train_payload["latents"],
        train_payload["num_groups"],
        train_payload["concepts_per_group"],
        args.code_mode,
    )
    X_eval = convert_latents_code_mode(
        eval_payload["latents"],
        eval_payload["num_groups"],
        eval_payload["concepts_per_group"],
        args.code_mode,
    )
    feature_names = make_feature_names(
        train_payload["num_groups"],
        train_payload["concepts_per_group"],
    )

    attribute_probes = {}
    per_attribute_metrics = {}
    for factor_offset, factor_name in enumerate(factor_names):
        classifier, metrics = fit_and_evaluate_binary_probe(
            X_train,
            train_payload["factors"][factor_name],
            X_eval,
            eval_payload["factors"][factor_name],
            seed=int(args.seed) + factor_offset,
        )
        attribute_probes[factor_name] = classifier
        per_attribute_metrics[factor_name] = metrics

    group_average_precision, best_group_by_factor = compute_group_average_precision(
        X_train,
        train_payload["factors"],
        X_eval,
        eval_payload["factors"],
        factor_names,
        train_payload["num_groups"],
        train_payload["concepts_per_group"],
        seed=int(args.seed) + 101,
    )
    mi_matrix = compute_mi_matrix(X_eval, eval_payload["factors"], factor_names, args.mi_bins)
    if not np.isfinite(mi_matrix).all():
        raise ValueError("MI matrix contains non-finite values.")
    topk_mi_coverage = compute_topk_mi_coverage(mi_matrix, factor_names)
    group_mi_summary = compute_group_mi_summary(
        mi_matrix,
        factor_names,
        train_payload["num_groups"],
        train_payload["concepts_per_group"],
    )
    modularity_metrics = compute_modularity(mi_matrix)

    rows = []
    locality_ratios = []
    for factor_name in factor_names:
        metrics = per_attribute_metrics[factor_name]
        best_group = best_group_by_factor[factor_name]
        best_group_ap = best_group["average_precision"]
        full_ap = metrics["average_precision"]
        locality_ratio = None
        locality_interpretation = None
        if (
            best_group_ap is not None
            and full_ap is not None
            and np.isfinite(best_group_ap)
            and np.isfinite(full_ap)
            and full_ap > SERIALIZATION_EPS
        ):
            locality_ratio = float(best_group_ap / full_ap)
            locality_interpretation = interpret_group_locality_ratio(locality_ratio)
            locality_ratios.append(locality_ratio)

        mi_coverage = topk_mi_coverage[factor_name]
        group_mi = group_mi_summary["best_group_by_factor"][factor_name]
        rows.append(
            {
                "attribute": factor_name,
                "average_precision": finite_or_none(metrics["average_precision"]),
                "auroc": finite_or_none(metrics["auroc"]),
                "accuracy": finite_or_none(metrics["accuracy"]),
                "balanced_accuracy": finite_or_none(metrics["balanced_accuracy"]),
                "f1": finite_or_none(metrics["f1"]),
                "brier": finite_or_none(metrics["brier"]),
                "cross_entropy_nats": finite_or_none(metrics["cross_entropy_nats"]),
                "entropy_nats": finite_or_none(metrics["entropy_nats"]),
                "information_gain_nats": finite_or_none(metrics["information_gain_nats"]),
                "normalized_information_gain": finite_or_none(
                    metrics["normalized_information_gain"]
                ),
                "train_positive_rate": finite_or_none(metrics["train_positive_rate"]),
                "eval_positive_rate": finite_or_none(metrics["eval_positive_rate"]),
                "best_group_ap": finite_or_none(best_group_ap),
                "best_group_index": int(best_group["group"]),
                "locality_ratio_ap": finite_or_none(locality_ratio),
                "locality_interpretation": locality_interpretation,
                "best_group_mi": finite_or_none(group_mi["mi"]),
                "best_group_mi_fraction": finite_or_none(group_mi["fraction_of_total_mi"]),
                "best_group_by_mi": int(group_mi["group"]),
                "dims_for_50_mi": int(mi_coverage["dims_for_50"]),
                "dims_for_80_mi": int(mi_coverage["dims_for_80"]),
                "dims_for_90_mi": int(mi_coverage["dims_for_90"]),
                "total_mi": finite_or_none(mi_coverage["total_mi"]),
            }
        )

    per_attribute_metrics_path = args.outdir / "tables" / "per_attribute_metrics.csv"
    per_group_ap_path = args.outdir / "tables" / "per_group_average_precision.csv"
    mi_matrix_path = args.outdir / "tables" / "mi_matrix.csv"
    group_mi_matrix_path = args.outdir / "tables" / "group_mi_matrix.csv"
    coefficient_path = args.outdir / "tables" / "attribute_probe_coefficients.csv"
    summary_path = args.outdir / "metrics" / "celeba_attribute_summary.json"

    write_csv(
        per_attribute_metrics_path,
        rows,
        [
            "attribute",
            "average_precision",
            "auroc",
            "accuracy",
            "balanced_accuracy",
            "f1",
            "brier",
            "cross_entropy_nats",
            "entropy_nats",
            "information_gain_nats",
            "normalized_information_gain",
            "train_positive_rate",
            "eval_positive_rate",
            "best_group_ap",
            "best_group_index",
            "locality_ratio_ap",
            "locality_interpretation",
            "best_group_mi",
            "best_group_mi_fraction",
            "best_group_by_mi",
            "dims_for_50_mi",
            "dims_for_80_mi",
            "dims_for_90_mi",
            "total_mi",
        ],
    )
    save_per_group_average_precision_csv(per_group_ap_path, group_average_precision, factor_names)
    save_mi_matrix_csv(mi_matrix_path, mi_matrix, factor_names)
    save_group_mi_matrix_csv(group_mi_matrix_path, group_mi_summary["matrix"], factor_names)
    save_attribute_probe_coefficients(coefficient_path, attribute_probes, feature_names)

    summary = {
        "config": str(args.config),
        "ckpt": str(args.ckpt),
        "train_split": args.split_train,
        "eval_split": args.split_eval,
        "code_mode": args.code_mode,
        "attributes": list(factor_names),
        "num_train_samples": int(X_train.shape[0]),
        "num_eval_samples": int(X_eval.shape[0]),
        "latent_dim": int(X_eval.shape[1]),
        "num_groups": int(train_payload["num_groups"]),
        "concepts_per_group": int(train_payload["concepts_per_group"]),
        "hyperparameters": {
            "seed": int(args.seed),
            "batch_size": None if args.batch_size is None else int(args.batch_size),
            "num_workers": None if args.num_workers is None else int(args.num_workers),
            "max_train_samples": None if max_train_samples is None else int(max_train_samples),
            "max_eval_samples": None if max_eval_samples is None else int(max_eval_samples),
            "mi_bins": int(args.mi_bins),
        },
        "macro_metrics": {
            "average_precision": finite_mean(
                per_attribute_metrics[name]["average_precision"] for name in factor_names
            ),
            "auroc": finite_mean(per_attribute_metrics[name]["auroc"] for name in factor_names),
            "accuracy": finite_mean(per_attribute_metrics[name]["accuracy"] for name in factor_names),
            "balanced_accuracy": finite_mean(
                per_attribute_metrics[name]["balanced_accuracy"] for name in factor_names
            ),
            "f1": finite_mean(per_attribute_metrics[name]["f1"] for name in factor_names),
            "cross_entropy_nats": finite_mean(
                per_attribute_metrics[name]["cross_entropy_nats"] for name in factor_names
            ),
            "information_gain_nats": finite_mean(
                per_attribute_metrics[name]["information_gain_nats"] for name in factor_names
            ),
            "normalized_information_gain": finite_mean(
                per_attribute_metrics[name]["normalized_information_gain"] for name in factor_names
            ),
            "best_group_average_precision": finite_mean(
                best_group_by_factor[name]["average_precision"] for name in factor_names
            ),
            "locality_ratio_ap": finite_mean(locality_ratios),
            "modularity": finite_or_none(modularity_metrics["mean"]),
        },
        "group_locality": {
            "best_group_by_factor": best_group_by_factor,
            "mean_ratio_ap": finite_mean(locality_ratios),
        },
        "mi_coverage": {
            "per_factor": topk_mi_coverage,
        },
        "group_mi": {
            "per_group": group_mi_summary["per_group"],
            "best_group_by_factor": group_mi_summary["best_group_by_factor"],
        },
        "modularity": modularity_metrics,
        "per_attribute_metrics": {
            row["attribute"]: {
                key: row[key]
                for key in row
                if key != "attribute"
            }
            for row in rows
        },
        "artifacts": {
            "summary_json": str(summary_path),
            "per_attribute_metrics_csv": str(per_attribute_metrics_path),
            "per_group_average_precision_csv": str(per_group_ap_path),
            "mi_matrix_csv": str(mi_matrix_path),
            "group_mi_matrix_csv": str(group_mi_matrix_path),
            "attribute_probe_coefficients_csv": str(coefficient_path),
        },
    }
    write_json(summary_path, summary)

    print(
        f"train_samples={X_train.shape[0]} | "
        f"eval_samples={X_eval.shape[0]} | "
        f"attributes={len(factor_names)} | "
        f"latent_dim={X_eval.shape[1]} | "
        f"code_mode={args.code_mode}"
    )
    for row in rows:
        print(
            f"{row['attribute']}: "
            f"AP={0.0 if row['average_precision'] is None else row['average_precision']:.4f} | "
            f"AUROC={0.0 if row['auroc'] is None else row['auroc']:.4f} | "
            f"info_gain={0.0 if row['information_gain_nats'] is None else row['information_gain_nats']:.4f} | "
            f"best_group_ap={0.0 if row['best_group_ap'] is None else row['best_group_ap']:.4f} | "
            f"locality_ap={0.0 if row['locality_ratio_ap'] is None else row['locality_ratio_ap']:.4f} | "
            f"mi80={row['dims_for_80_mi']}"
        )
    print(
        f"macro_AP={0.0 if summary['macro_metrics']['average_precision'] is None else summary['macro_metrics']['average_precision']:.4f} | "
        f"macro_AUROC={0.0 if summary['macro_metrics']['auroc'] is None else summary['macro_metrics']['auroc']:.4f} | "
        f"macro_info_gain={0.0 if summary['macro_metrics']['information_gain_nats'] is None else summary['macro_metrics']['information_gain_nats']:.4f} | "
        f"mean_locality_ap={0.0 if summary['macro_metrics']['locality_ratio_ap'] is None else summary['macro_metrics']['locality_ratio_ap']:.4f} | "
        f"modularity={0.0 if summary['macro_metrics']['modularity'] is None else summary['macro_metrics']['modularity']:.4f}"
    )

    return summary


def main():
    args = parse_args()
    run_celeba_attribute_eval(args)


if __name__ == "__main__":
    main()
