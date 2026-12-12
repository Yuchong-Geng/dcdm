#!/usr/bin/env python3
"""Non-linear (small MLP) probe for visual predictability of learned concept posteriors.

Mirrors `eval_concept_linear_probe.py` for inputs, baselines, train/eval split, and
output schema, but trains a constrained 2-layer MLP per concept (regression) and per
group (classification) instead of ridge / logistic regression. Compare the resulting
numbers directly with the linear probe to see whether moderate linear R^2 is bounded
by the linear-projection assumption or by the embedding itself.

Reuses cached embedding features when present (the encoder forward passes from the
linear probe run are reused). Does not load the generator or the dataset itself.
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.eval_concept_linear_probe import (
    aggregate_summary,
    chance_accuracy_from_labels,
    confusion_matrix_counts,
    finite_mean,
    finite_median,
    group_hard_assignments,
    hash_indices,
    heldout_r2,
    json_default,
    kmeans_reference_targets,
    load_cached_features,
    macro_accuracy,
    make_feature_cache_path,
    make_train_eval_split,
    normalize_float,
    sanitize_name,
    select_cache_rows,
    shuffled_posterior_baseline,
    summarize_usage,
    write_csv,
)
from scripts.eval.eval_utils import (
    get_code_cache_posterior_mean,
    set_deterministic,
    validate_concept_prediction_cache,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Non-linear (MLP) probes for visual predictability of learned concept posteriors."
    )
    parser.add_argument("--config", type=Path, default=None,
                        help="Recorded for provenance only; the script never loads the model.")
    parser.add_argument("--code_cache_path", type=Path, required=True)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--subset_seed", type=int, default=0)
    parser.add_argument("--eval_fraction", type=float, default=0.2)
    parser.add_argument("--encoders", type=str, default="dinov2,clip")
    parser.add_argument("--feature_cache_dir", type=Path, required=True,
                        help="Directory with cached encoder features from the linear probe run.")
    parser.add_argument("--dinov2_model_name", type=str, default="facebook/dinov2-base")
    parser.add_argument("--clip_model_name", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--skip_kmeans", action="store_true")
    parser.add_argument("--kmeans_n_init", type=int, default=3)
    parser.add_argument("--kmeans_max_iter", type=int, default=100)

    # MLP probe hyperparameters. Capacity is kept small so probes on random targets stay near zero.
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--num_layers", type=int, default=2,
                        help="2 = one hidden layer; 3 = two hidden layers.")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--max_epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--internal_val_fraction", type=float, default=0.1,
                        help="Fraction of train fold held out for early-stopping.")
    parser.add_argument("--mlp_seed_offset", type=int, default=12345,
                        help="Offset added to args.seed for MLP weight init.")
    return parser.parse_args()


def parse_encoder_list(value):
    encoders = []
    for raw in str(value).split(","):
        encoder = raw.strip().lower()
        if not encoder:
            continue
        if encoder not in {"dinov2", "clip"}:
            raise ValueError(f"Unsupported encoder: {encoder}")
        if encoder not in encoders:
            encoders.append(encoder)
    if not encoders:
        raise ValueError("Expected at least one encoder.")
    return encoders


class MLPProbe(nn.Module):
    """Constrained MLP probe.

    Two-layer (one hidden) by default. Hidden dim, dropout, and weight decay
    keep capacity bounded so that random-target probes stay near zero.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=2, dropout=0.1):
        super().__init__()
        layers = []
        last = int(input_dim)
        for _ in range(int(num_layers) - 1):
            layers.append(nn.Linear(last, int(hidden_dim)))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(float(dropout)))
            last = int(hidden_dim)
        layers.append(nn.Linear(last, int(output_dim)))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def split_train_internal_val(train_idx, internal_val_fraction, seed):
    rng = np.random.default_rng(int(seed))
    n = int(train_idx.shape[0])
    val_count = max(1, int(round(n * float(internal_val_fraction))))
    perm = rng.permutation(n)
    val_idx_local = perm[:val_count]
    fit_idx_local = perm[val_count:]
    return train_idx[fit_idx_local], train_idx[val_idx_local]


def train_mlp(
    features,
    targets,
    fit_idx,
    val_idx,
    eval_idx,
    output_dim,
    is_classification,
    args,
    seed,
    device,
):
    """Train one MLP probe with early stopping on internal val. Return predictions on eval_idx."""
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    input_dim = int(features.shape[1])
    model = MLPProbe(
        input_dim=input_dim,
        hidden_dim=int(args.hidden_dim),
        output_dim=int(output_dim),
        num_layers=int(args.num_layers),
        dropout=float(args.dropout),
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=float(args.lr),
        weight_decay=float(args.weight_decay),
    )
    if is_classification:
        criterion = nn.CrossEntropyLoss()
    else:
        criterion = nn.MSELoss()

    x_fit = features[fit_idx].to(device, dtype=torch.float32)
    x_val = features[val_idx].to(device, dtype=torch.float32)
    x_eval = features[eval_idx].to(device, dtype=torch.float32)

    if is_classification:
        y_fit = targets[fit_idx].to(device, dtype=torch.long)
        y_val = targets[val_idx].to(device, dtype=torch.long)
    else:
        y_fit = targets[fit_idx].to(device, dtype=torch.float32).view(-1, int(output_dim))
        y_val = targets[val_idx].to(device, dtype=torch.float32).view(-1, int(output_dim))

    n_fit = x_fit.shape[0]
    batch_size = min(int(args.batch_size), n_fit)
    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for epoch in range(int(args.max_epochs)):
        model.train()
        perm = torch.randperm(n_fit, device=device)
        for start in range(0, n_fit, batch_size):
            idx = perm[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_fit[idx])
            loss = criterion(pred, y_fit[idx])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_pred = model(x_val)
            val_loss = criterion(val_pred, y_val).item()

        if val_loss < best_val - 1e-6:
            best_val = val_loss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad_epochs = 0
        else:
            bad_epochs += 1
            if bad_epochs >= int(args.patience):
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    with torch.no_grad():
        eval_pred = model(x_eval)
        if is_classification:
            return eval_pred.argmax(dim=-1).cpu().numpy()
        return eval_pred.detach().cpu().numpy().reshape(-1)


def evaluate_mlp_regressor_group(features, targets, hard_labels, train_idx, eval_idx, args, group_idx, device):
    """Per-concept regression: train one MLP per concept, predicting q_{g,k}(x)."""
    fit_idx, val_idx = split_train_internal_val(
        train_idx,
        internal_val_fraction=float(args.internal_val_fraction),
        seed=int(args.seed) + 100 * int(group_idx),
    )
    target_rows = []
    r2_values = []
    hard_counts = torch.bincount(hard_labels, minlength=int(targets.shape[1]))
    for concept_idx in range(int(targets.shape[1])):
        y_eval = targets[eval_idx, concept_idx].numpy()
        seed = int(args.seed) + int(args.mlp_seed_offset) + 1000 * int(group_idx) + int(concept_idx)
        pred = train_mlp(
            features,
            targets[:, concept_idx].view(-1, 1),
            fit_idx=fit_idx,
            val_idx=val_idx,
            eval_idx=eval_idx,
            output_dim=1,
            is_classification=False,
            args=args,
            seed=seed,
            device=device,
        )
        score = heldout_r2(torch.from_numpy(y_eval), torch.from_numpy(pred))
        r2_values.append(score)
        target_rows.append({
            "concept_idx": int(concept_idx),
            "r2": score,
            "target_mean": normalize_float(float(targets[:, concept_idx].mean().item())),
            "target_std": normalize_float(float(targets[:, concept_idx].std(unbiased=False).item())),
            "hard_count": int(hard_counts[concept_idx].item()),
            "hard_fraction": normalize_float(float(hard_counts[concept_idx].item()) / max(1, int(hard_labels.numel()))),
        })
    return {
        "mean_r2": finite_mean(r2_values),
        "median_r2": finite_median(r2_values),
        "per_concept": target_rows,
    }


def evaluate_mlp_classifier_group(features, labels, train_idx, eval_idx, num_classes, args, group_idx, device):
    """Per-group classification: one MLP predicting argmax_k q_{g,k}(x)."""
    labels_np = torch.as_tensor(labels, dtype=torch.long).numpy()
    y_train = labels_np[train_idx]
    y_eval = labels_np[eval_idx]
    if np.unique(y_train).size < 2 or np.unique(y_eval).size < 1:
        return {
            "acc": None,
            "acc_adj": None,
            "acc_macro": None,
            "p_chance": chance_accuracy_from_labels(labels, num_classes),
            "num_train": int(train_idx.size),
            "num_eval": int(eval_idx.size),
            "num_train_classes": int(np.unique(y_train).size),
            "num_eval_classes": int(np.unique(y_eval).size),
            "confusion_matrix": np.zeros((int(num_classes), int(num_classes)), dtype=np.int64),
        }

    fit_idx, val_idx = split_train_internal_val(
        train_idx,
        internal_val_fraction=float(args.internal_val_fraction),
        seed=int(args.seed) + 100 * int(group_idx) + 7,
    )
    seed = int(args.seed) + int(args.mlp_seed_offset) + 1000 * int(group_idx) + 999
    pred = train_mlp(
        features,
        torch.as_tensor(labels, dtype=torch.long),
        fit_idx=fit_idx,
        val_idx=val_idx,
        eval_idx=eval_idx,
        output_dim=int(num_classes),
        is_classification=True,
        args=args,
        seed=seed,
        device=device,
    )
    acc = normalize_float(float(np.mean(pred == y_eval)))
    p_chance = chance_accuracy_from_labels(labels, num_classes)
    return {
        "acc": acc,
        "acc_adj": (None if acc is None or p_chance is None or (1.0 - float(p_chance)) <= 1e-12
                    else normalize_float((float(acc) - float(p_chance)) / (1.0 - float(p_chance)))),
        "acc_macro": macro_accuracy(y_eval, pred, num_classes),
        "p_chance": p_chance,
        "num_train": int(train_idx.size),
        "num_eval": int(eval_idx.size),
        "num_train_classes": int(np.unique(y_train).size),
        "num_eval_classes": int(np.unique(y_eval).size),
        "confusion_matrix": confusion_matrix_counts(y_eval, pred, num_classes).numpy(),
    }


def evaluate_probe_targets(features, posterior, hard_labels, encoder_name, baseline_name, args, device):
    num_groups = int(posterior.shape[1])
    concepts_per_group = int(posterior.shape[2])
    concept_rows = []
    class_rows = []
    confusion_matrices = {}
    for group_idx in range(num_groups):
        labels = hard_labels[:, group_idx].long()
        train_idx, eval_idx, stratified = make_train_eval_split(
            labels.numpy(),
            eval_fraction=float(args.eval_fraction),
            seed=int(args.seed) + group_idx,
        )
        regressor = evaluate_mlp_regressor_group(
            features,
            posterior[:, group_idx, :].float(),
            labels,
            train_idx,
            eval_idx,
            args,
            group_idx,
            device,
        )
        classifier = evaluate_mlp_classifier_group(
            features,
            labels,
            train_idx,
            eval_idx,
            concepts_per_group,
            args,
            group_idx,
            device,
        )
        group_counts = torch.bincount(labels, minlength=concepts_per_group)
        group_probs = group_counts.float() / max(1, int(group_counts.sum().item()))
        eff = None
        chance_self = float((group_probs * group_probs).sum().item())
        if chance_self > 1e-12:
            eff = 1.0 / chance_self
        class_rows.append({
            "encoder": encoder_name,
            "baseline": baseline_name,
            "group_idx": int(group_idx),
            "acc": classifier["acc"],
            "acc_adj": classifier["acc_adj"],
            "acc_macro": classifier["acc_macro"],
            "p_chance": classifier["p_chance"],
            "num_train": classifier["num_train"],
            "num_eval": classifier["num_eval"],
            "num_train_classes": classifier["num_train_classes"],
            "num_eval_classes": classifier["num_eval_classes"],
            "stratified_split": bool(stratified),
            "num_active_components": int((group_counts > 0).sum().item()),
            "effective_components": normalize_float(eff),
            "mean_r2": regressor["mean_r2"],
            "median_r2": regressor["median_r2"],
        })
        for row in regressor["per_concept"]:
            concept_rows.append({
                "encoder": encoder_name,
                "baseline": baseline_name,
                "group_idx": int(group_idx),
                **row,
            })
        key = f"{encoder_name}__{baseline_name}__group_{group_idx}"
        confusion_matrices[key] = classifier["confusion_matrix"]
    return class_rows, concept_rows, confusion_matrices


def aggregate_mlp_summary(class_rows, concept_rows):
    """Like aggregate_summary but without ridge_lambda fields."""
    summary = {}
    keys = sorted({(row["encoder"], row["baseline"]) for row in class_rows})
    for encoder_name, baseline_name in keys:
        class_subset = [row for row in class_rows
                        if row["encoder"] == encoder_name and row["baseline"] == baseline_name]
        concept_subset = [row for row in concept_rows
                          if row["encoder"] == encoder_name and row["baseline"] == baseline_name]
        summary.setdefault(encoder_name, {})[baseline_name] = {
            "flavor_a": {
                "mean_r2": finite_mean([row["r2"] for row in concept_subset]),
                "median_r2": finite_median([row["r2"] for row in concept_subset]),
            },
            "flavor_b": {
                "acc": finite_mean([row["acc"] for row in class_subset]),
                "acc_adj": finite_mean([row["acc_adj"] for row in class_subset]),
                "acc_macro": finite_mean([row["acc_macro"] for row in class_subset]),
                "p_chance": finite_mean([row["p_chance"] for row in class_subset]),
                "num_eval": int(sum(row["num_eval"] for row in class_subset)),
            },
            "per_group": class_subset,
        }
    return summary


def find_cached_features(encoder_name, model_name, dataset_indices, feature_cache_dir):
    cache_path = make_feature_cache_path(
        Path(feature_cache_dir),
        encoder_name,
        model_name,
        "train",
        dataset_indices,
    )
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Cached {encoder_name} features not found at {cache_path}. "
            f"Run the linear probe first to populate the feature cache, or run with the same "
            f"dataset_indices subset.")
    features = load_cached_features(cache_path, encoder_name, model_name, dataset_indices)
    if features is None:
        raise RuntimeError(
            f"Cached features at {cache_path} did not validate against expected encoder/model/indices.")
    return features, cache_path


def write_notes(args, encoders, feature_paths):
    notes = [
        f"# Non-linear (MLP) probe concept predictability: {args.run_name}",
        "",
        "## Inputs",
        f"- config: `{args.config}`",
        f"- code cache: `{args.code_cache_path}`",
        f"- feature cache dir: `{args.feature_cache_dir}`",
        f"- split: `{args.split}`",
        f"- max samples: `{args.max_samples}`",
        f"- subset seed: `{args.subset_seed}`",
        "",
        "## MLP probe",
        f"- Architecture: {args.num_layers}-layer MLP, hidden_dim={args.hidden_dim}, GELU, dropout={args.dropout}.",
        f"- Optimizer: Adam, lr={args.lr}, weight_decay={args.weight_decay}.",
        f"- Training: max_epochs={args.max_epochs}, patience={args.patience}, batch_size={args.batch_size}.",
        f"- Internal val fraction: {args.internal_val_fraction} (held out from the train fold for early stopping).",
        f"- Eval fraction: {args.eval_fraction}.",
        "- Same train/eval split as the linear probe (seed-matched) so numbers are directly comparable.",
        "- Calibration: random-baseline rows should stay near zero. If they do not, reduce hidden_dim or increase weight_decay/dropout.",
        "",
        "## References",
        "- `model`: cached posterior means from the concept classifier.",
        "- `random`: per-group shuffled posterior rows; should be near zero if the probe is correctly constrained.",
        "- `kmeans`: one embedding k-means partition with `concepts_per_group` clusters.",
        "",
        "## Encoders",
        f"- requested: `{', '.join(encoders)}`",
    ]
    for encoder_name, path in feature_paths.items():
        notes.append(f"- {encoder_name} feature cache: `{path}`")
    with open(args.outdir / "notes.md", "w") as f:
        f.write("\n".join(notes) + "\n")


def main():
    args = parse_args()
    if args.run_name is None:
        stem = args.code_cache_path.parent.parent.name if args.code_cache_path else "nonlinear_probe"
        args.run_name = f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    args.outdir.mkdir(parents=True, exist_ok=True)
    if not 0.0 < float(args.eval_fraction) < 1.0:
        raise ValueError("--eval_fraction must be in (0, 1).")
    if not 0.0 < float(args.internal_val_fraction) < 0.5:
        raise ValueError("--internal_val_fraction must be in (0, 0.5).")
    set_deterministic(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"[probe] device={device}")

    concept_cache = torch.load(args.code_cache_path, map_location="cpu")
    num_groups = int(concept_cache["num_groups"])
    concepts_per_group = int(concept_cache["concepts_per_group"])
    validate_concept_prediction_cache(concept_cache, num_groups, concepts_per_group)

    probe_rows = select_cache_rows(
        int(concept_cache["num_samples"]),
        args.max_samples,
        args.subset_seed,
    )
    posterior = get_code_cache_posterior_mean(concept_cache).float()[probe_rows]
    hard_labels = group_hard_assignments(posterior)
    dataset_indices = concept_cache["dataset_indices"][probe_rows].long()
    print(f"[probe] num_samples={posterior.shape[0]}  num_groups={num_groups}  concepts_per_group={concepts_per_group}")

    encoder_names = parse_encoder_list(args.encoders)
    feature_paths = {}
    all_class_rows = []
    all_concept_rows = []
    all_confusion_matrices = {}

    for encoder_name in encoder_names:
        model_name = args.dinov2_model_name if encoder_name == "dinov2" else args.clip_model_name
        features, cache_path = find_cached_features(
            encoder_name,
            model_name,
            dataset_indices,
            args.feature_cache_dir,
        )
        feature_paths[encoder_name] = str(cache_path)
        print(f"[probe] {encoder_name}: features {tuple(features.shape)} from {cache_path.name}")

        baselines = [("model", posterior, hard_labels)]
        random_posterior = shuffled_posterior_baseline(posterior, seed=int(args.seed) + 90000)
        baselines.append(("random", random_posterior, group_hard_assignments(random_posterior)))
        if not args.skip_kmeans:
            kmeans_posterior, kmeans_labels = kmeans_reference_targets(
                features,
                num_groups,
                concepts_per_group,
                args,
            )
            baselines.append(("kmeans", kmeans_posterior, kmeans_labels))

        for baseline_name, target_posterior, target_labels in baselines:
            print(f"[probe] {encoder_name}/{baseline_name}: training MLPs ...")
            class_rows, concept_rows, matrices = evaluate_probe_targets(
                features,
                target_posterior,
                target_labels,
                encoder_name,
                baseline_name,
                args,
                device,
            )
            all_class_rows.extend(class_rows)
            all_concept_rows.extend(concept_rows)
            all_confusion_matrices.update(matrices)
            r2_now = finite_mean([row["mean_r2"] for row in class_rows])
            acc_now = finite_mean([row["acc_adj"] for row in class_rows])
            print(f"[probe]   {encoder_name}/{baseline_name}: mean_r2={r2_now}  mean_acc_adj={acc_now}")

    class_fields = [
        "encoder", "baseline", "group_idx",
        "acc", "acc_adj", "acc_macro", "p_chance",
        "num_train", "num_eval", "num_train_classes", "num_eval_classes",
        "stratified_split", "num_active_components", "effective_components",
        "mean_r2", "median_r2",
    ]
    concept_fields = [
        "encoder", "baseline", "group_idx", "concept_idx",
        "r2", "target_mean", "target_std", "hard_count", "hard_fraction",
    ]
    write_csv(args.outdir / "classification_metrics.csv", all_class_rows, class_fields)
    write_csv(args.outdir / "per_concept_r2.csv", all_concept_rows, concept_fields)
    np.savez_compressed(args.outdir / "confusion_matrix.npz", **all_confusion_matrices)

    summary = {
        "run_name": args.run_name,
        "config": str(args.config) if args.config else None,
        "code_cache_path": str(args.code_cache_path),
        "split": str(args.split),
        "num_samples": int(probe_rows.numel()),
        "num_groups": num_groups,
        "concepts_per_group": concepts_per_group,
        "encoders": encoder_names,
        "feature_cache_paths": feature_paths,
        "mlp_hyperparams": {
            "hidden_dim": int(args.hidden_dim),
            "num_layers": int(args.num_layers),
            "dropout": float(args.dropout),
            "weight_decay": float(args.weight_decay),
            "lr": float(args.lr),
            "max_epochs": int(args.max_epochs),
            "patience": int(args.patience),
            "batch_size": int(args.batch_size),
            "internal_val_fraction": float(args.internal_val_fraction),
        },
        "usage": summarize_usage(hard_labels, num_groups, concepts_per_group),
        "aggregate": aggregate_mlp_summary(all_class_rows, all_concept_rows),
    }
    with open(args.outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=json_default)
    write_notes(args, encoder_names, feature_paths)
    print(f"Wrote non-linear probe outputs to {args.outdir}")


if __name__ == "__main__":
    main()
