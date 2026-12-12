#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from scripts.eval.eval_utils import (
    extract_images_and_labels,
    get_class_names,
    infer_soft_codes,
    load_datamodule,
    load_model_from_config,
    set_deterministic,
    write_csv,
    write_json,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Probe predicted concept codes with simple sklearn readout models."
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
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")
    parser.add_argument(
        "--split_train",
        type=str,
        default="train",
        choices=["train", "val", "test"],
        help="Dataset split used to fit the sklearn readouts.",
    )
    parser.add_argument(
        "--split_eval",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split used to evaluate the sklearn readouts.",
    )
    parser.add_argument(
        "--code_mode",
        type=str,
        default="soft",
        choices=["soft", "hard"],
        help="Use grouped concept probabilities or argmax one-hot codes as features.",
    )
    parser.add_argument(
        "--predict_target",
        type=str,
        default="true_label",
        choices=["true_label", "model_pred"],
        help="Prediction target for the probe. model_pred requires the model to expose class predictions.",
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
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--tree_max_depth",
        type=int,
        default=5,
        help="Decision-tree max depth. Use 0 for no depth limit.",
    )
    parser.add_argument(
        "--tree_min_samples_leaf",
        type=int,
        default=5,
        help="Decision-tree min_samples_leaf.",
    )
    parser.add_argument(
        "--rf_n_estimators",
        type=int,
        default=200,
        help="Random-forest number of trees.",
    )
    parser.add_argument(
        "--rf_max_depth",
        type=int,
        default=0,
        help="Random-forest max depth. Use 0 for no depth limit.",
    )
    parser.add_argument(
        "--log_per_class_metrics",
        action="store_true",
        help="Save per-class precision/recall/F1 on the eval split.",
    )
    parser.add_argument(
        "--save_tree_text",
        action="store_true",
        help="Save a text dump of the fitted decision tree.",
    )
    parser.add_argument(
        "--save_tree_plot",
        action="store_true",
        help="Save a matplotlib plot of the fitted decision tree.",
    )
    return parser.parse_args()


def normalize_optional_count(value):
    if value is None:
        return None
    value = int(value)
    return None if value <= 0 else value


def normalize_optional_depth(value):
    if value is None:
        return None
    value = int(value)
    return None if value <= 0 else value


def infer_num_classes(dataset, model, class_names):
    for current in (dataset, getattr(dataset, "dataset", None), model):
        if current is None:
            continue
        current_num_classes = getattr(current, "num_classes", None)
        if current_num_classes is not None:
            return int(current_num_classes)
    if class_names is not None:
        return int(len(class_names))
    raise ValueError("Could not infer the number of classes from the dataset or model.")


def make_feature_names(num_groups, concepts_per_group):
    return [
        f"group_{group_idx}_concept_{concept_idx}"
        for group_idx in range(num_groups)
        for concept_idx in range(concepts_per_group)
    ]


def parse_feature_name(feature_name):
    parts = feature_name.split("_")
    if len(parts) != 4 or parts[0] != "group" or parts[2] != "concept":
        raise ValueError(f"Unexpected feature name format: {feature_name!r}.")
    return int(parts[1]), int(parts[3])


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


def convert_soft_codes_to_features(soft_codes, code_mode):
    if soft_codes.dim() != 3:
        raise ValueError(
            "Expected inferred soft codes with shape [N, G, K], "
            f"got shape {tuple(soft_codes.shape)}."
        )
    if code_mode == "soft":
        grouped_codes = soft_codes
    else:
        assignments = soft_codes.argmax(dim=-1)
        grouped_codes = F.one_hot(assignments, num_classes=soft_codes.size(-1)).to(
            dtype=soft_codes.dtype
        )
    return flatten_grouped_codes(grouped_codes)


def select_prediction_tensor(output, num_classes):
    if torch.is_tensor(output):
        if output.dim() == 1:
            return output
        if output.dim() >= 2 and output.size(-1) == int(num_classes):
            return output
        return None
    if isinstance(output, dict):
        for key in (
            "logits",
            "label_logits",
            "class_logits",
            "probs",
            "probabilities",
            "predictions",
            "preds",
        ):
            if key in output:
                candidate = select_prediction_tensor(output[key], num_classes)
                if candidate is not None:
                    return candidate
        for value in output.values():
            candidate = select_prediction_tensor(value, num_classes)
            if candidate is not None:
                return candidate
        return None
    if isinstance(output, (list, tuple)):
        for item in output:
            candidate = select_prediction_tensor(item, num_classes)
            if candidate is not None:
                return candidate
    return None


@torch.no_grad()
def infer_model_predictions(model, images, device):
    num_classes = getattr(model, "num_classes", None)
    if num_classes is None:
        raise ValueError(
            "predict_target=model_pred requires the model to define num_classes."
        )

    images = images.to(device)
    output = None
    for attr_name in ("predict_label_logits", "predict_logits", "classify"):
        if hasattr(model, attr_name):
            output = getattr(model, attr_name)(images)
            break
    if output is None:
        output = model.concept_classifier(images)

    prediction_tensor = select_prediction_tensor(output, num_classes)
    if prediction_tensor is None:
        raise ValueError(
            "predict_target=model_pred is not available for this checkpoint: "
            "the model does not expose class logits/probabilities with dimension num_classes."
        )

    prediction_tensor = prediction_tensor.detach()
    if prediction_tensor.dim() == 1:
        return prediction_tensor.long().cpu().view(-1)
    return prediction_tensor.argmax(dim=-1).long().cpu().view(-1)


def extract_concept_features(
    model,
    dataloader,
    split_name,
    device,
    code_mode,
    predict_target,
):
    model.eval()

    feature_batches = []
    true_label_batches = []
    model_label_batches = []
    num_groups = None
    concepts_per_group = None

    for batch in tqdm(dataloader, desc=f"Extracting {split_name} concept codes", leave=False):
        images, true_labels = extract_images_and_labels(batch)
        soft_codes = infer_soft_codes(model, images, device=device)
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

        feature_batches.append(
            convert_soft_codes_to_features(soft_codes, code_mode).numpy().astype(np.float32, copy=False)
        )
        true_label_batches.append(true_labels.detach().cpu().numpy().astype(np.int64, copy=False))

        if predict_target == "model_pred":
            model_preds = infer_model_predictions(model, images, device=device)
            model_label_batches.append(model_preds.numpy().astype(np.int64, copy=False))

    if not feature_batches:
        raise RuntimeError(f"No samples were extracted from split={split_name}.")

    payload = {
        "X": np.concatenate(feature_batches, axis=0),
        "y_true": np.concatenate(true_label_batches, axis=0),
        "num_groups": int(num_groups),
        "concepts_per_group": int(concepts_per_group),
        "feature_names": make_feature_names(num_groups, concepts_per_group),
    }
    if model_label_batches:
        payload["y_model"] = np.concatenate(model_label_batches, axis=0)
    return payload


def save_feature_archive(path, split_name, feature_payload, class_names, dataset_indices):
    arrays = {
        "X": feature_payload["X"],
        "y_true": feature_payload["y_true"],
        "feature_names": np.asarray(feature_payload["feature_names"], dtype=str),
        "class_names": np.asarray(class_names, dtype=str),
        "dataset_indices": np.asarray(dataset_indices, dtype=np.int64),
        "split": np.asarray(split_name, dtype=str),
        "num_groups": np.asarray(feature_payload["num_groups"], dtype=np.int64),
        "concepts_per_group": np.asarray(feature_payload["concepts_per_group"], dtype=np.int64),
    }
    if "y_model" in feature_payload:
        arrays["y_model"] = feature_payload["y_model"]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def make_linear_probe(seed):
    return LogisticRegression(
        max_iter=2000,
        multi_class="multinomial",
        solver="lbfgs",
        random_state=seed,
    )


def make_decision_tree(args):
    return DecisionTreeClassifier(
        max_depth=normalize_optional_depth(args.tree_max_depth),
        min_samples_leaf=int(args.tree_min_samples_leaf),
        random_state=int(args.seed),
    )


def make_random_forest(args):
    return RandomForestClassifier(
        n_estimators=int(args.rf_n_estimators),
        max_depth=normalize_optional_depth(args.rf_max_depth),
        random_state=int(args.seed),
        n_jobs=-1,
    )


def evaluate_classifier(model_name, classifier, X_eval, y_eval, label_ids, class_names):
    y_pred = classifier.predict(X_eval)
    confusion = confusion_matrix(y_eval, y_pred, labels=label_ids)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_eval,
        y_pred,
        labels=label_ids,
        zero_division=0,
    )

    metrics = {
        "model_name": model_name,
        "accuracy": float(accuracy_score(y_eval, y_pred)),
        "macro_f1": float(f1_score(y_eval, y_pred, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y_eval, y_pred)),
    }

    per_class_rows = []
    for class_id, class_precision, class_recall, class_f1, class_support in zip(
        label_ids, precision, recall, f1, support
    ):
        class_name = class_names[class_id] if 0 <= class_id < len(class_names) else f"class_{class_id}"
        per_class_rows.append(
            {
                "model_name": model_name,
                "class_id": int(class_id),
                "class_name": class_name,
                "precision": float(class_precision),
                "recall": float(class_recall),
                "f1": float(class_f1),
                "support": int(class_support),
            }
        )
    return metrics, confusion, per_class_rows


def save_confusion_matrix_csv(path, matrix, class_names, label_ids):
    fieldnames = ["true_label"] + [class_names[class_id] for class_id in label_ids]
    rows = []
    for row_pos, class_id in enumerate(label_ids):
        row = {"true_label": class_names[class_id]}
        for col_pos, pred_id in enumerate(label_ids):
            row[class_names[pred_id]] = int(matrix[row_pos, col_pos])
        rows.append(row)
    write_csv(path, rows, fieldnames)


def get_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("Matplotlib is required for plot generation.") from exc
    return plt


def save_confusion_matrix_plot(path, matrix, class_names, label_ids, title):
    plt = get_pyplot()
    matrix_np = np.asarray(matrix)
    num_classes = len(label_ids)
    annotate = num_classes <= 20
    width = max(6.0, 0.75 * num_classes)
    height = max(5.0, 0.65 * num_classes)

    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(matrix_np, cmap="Blues", aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("predicted label")
    ax.set_ylabel("true label")
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    tick_labels = [class_names[class_id] for class_id in label_ids]
    ax.set_xticklabels(tick_labels, rotation=45, ha="right", fontsize=8 if num_classes > 12 else 10)
    ax.set_yticklabels(tick_labels, fontsize=8 if num_classes > 12 else 10)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    if annotate:
        threshold = matrix_np.max() * 0.5 if matrix_np.size > 0 else 0.0
        for row_idx in range(num_classes):
            for col_idx in range(num_classes):
                value = int(matrix_np[row_idx, col_idx])
                color = "white" if value > threshold else "black"
                ax.text(col_idx, row_idx, str(value), ha="center", va="center", fontsize=8, color=color)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=250)
    plt.close(fig)


def save_linear_probe_coefficients(path, classifier, feature_names, class_names):
    coef = np.asarray(classifier.coef_)
    class_ids = np.asarray(classifier.classes_)
    if coef.ndim != 2:
        raise ValueError(f"Expected 2D linear-probe coefficients, got shape {tuple(coef.shape)}.")

    if coef.shape[0] == 1 and class_ids.size == 2:
        coefficient_rows = [(int(class_ids[1]), coef[0])]
    elif coef.shape[0] == class_ids.size:
        coefficient_rows = [(int(class_id), coef[row_idx]) for row_idx, class_id in enumerate(class_ids)]
    else:
        raise ValueError(
            "Unexpected coefficient shape for logistic regression. "
            f"coef shape={tuple(coef.shape)}, num classes={int(class_ids.size)}."
        )

    rows = []
    for class_id, class_coef in coefficient_rows:
        class_name = class_names[class_id] if 0 <= class_id < len(class_names) else f"class_{class_id}"
        for feature_idx, (feature_name, coefficient) in enumerate(zip(feature_names, class_coef)):
            group_idx, concept_idx = parse_feature_name(feature_name)
            rows.append(
                {
                    "class_id": int(class_id),
                    "class_name": class_name,
                    "feature_idx": int(feature_idx),
                    "feature_name": feature_name,
                    "group_idx": int(group_idx),
                    "concept_idx": int(concept_idx),
                    "coefficient": float(coefficient),
                    "abs_coefficient": float(abs(coefficient)),
                }
            )
    rows.sort(key=lambda row: (row["class_id"], -row["abs_coefficient"], row["feature_idx"]))

    fieldnames = [
        "class_id",
        "class_name",
        "feature_idx",
        "feature_name",
        "group_idx",
        "concept_idx",
        "coefficient",
        "abs_coefficient",
    ]
    write_csv(path, rows, fieldnames)


def save_feature_importances(path, importances, feature_names):
    rows = []
    if len(feature_names) == 0:
        raise ValueError("feature_names must be non-empty.")
    for feature_idx, (feature_name, importance) in enumerate(zip(feature_names, importances)):
        group_idx, concept_idx = parse_feature_name(feature_name)
        rows.append(
            {
                "feature_idx": int(feature_idx),
                "feature_name": feature_name,
                "group_idx": int(group_idx),
                "concept_idx": int(concept_idx),
                "importance": float(importance),
            }
        )
    rows.sort(key=lambda row: row["importance"], reverse=True)
    write_csv(
        path,
        rows,
        ["feature_idx", "feature_name", "group_idx", "concept_idx", "importance"],
    )


def save_decision_tree_artifacts(outdir, classifier, feature_names, class_names, save_text, save_plot):
    if save_text:
        class_mapping_lines = [
            f"{int(class_id)}: {class_names[int(class_id)] if 0 <= int(class_id) < len(class_names) else f'class_{int(class_id)}'}"
            for class_id in classifier.classes_
        ]
        rules = export_text(
            classifier,
            feature_names=list(feature_names),
            max_depth=normalize_optional_depth(classifier.get_depth()),
        )
        text_path = outdir / "decision_tree_rules.txt"
        text_path.parent.mkdir(parents=True, exist_ok=True)
        with open(text_path, "w") as f:
            f.write("Class mapping:\n")
            for line in class_mapping_lines:
                f.write(f"{line}\n")
            f.write("\nRules:\n")
            f.write(rules)

    if save_plot:
        plt = get_pyplot()
        depth = classifier.get_depth()
        leaves = classifier.get_n_leaves()
        width = max(16.0, 2.5 * max(1, depth))
        height = max(8.0, 0.35 * max(2, leaves))
        fig, ax = plt.subplots(figsize=(width, height))
        tree_class_names = [
            class_names[int(class_id)] if 0 <= int(class_id) < len(class_names) else f"class_{int(class_id)}"
            for class_id in classifier.classes_
        ]
        plot_tree(
            classifier,
            feature_names=list(feature_names),
            class_names=tree_class_names,
            filled=True,
            rounded=True,
            impurity=False,
            proportion=True,
            ax=ax,
        )
        fig.tight_layout()
        plot_path = outdir / "decision_tree.png"
        plot_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(plot_path, dpi=200)
        plt.close(fig)


def build_summary_row(args, model_name, metrics, n_train, n_eval, tree_depth=None, num_leaves=None):
    return {
        "model_name": model_name,
        "train_split": args.split_train,
        "eval_split": args.split_eval,
        "code_mode": args.code_mode,
        "predict_target": args.predict_target,
        "n_train": int(n_train),
        "n_eval": int(n_eval),
        "accuracy": float(metrics["accuracy"]),
        "macro_f1": float(metrics["macro_f1"]),
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "tree_depth": None if tree_depth is None else int(tree_depth),
        "num_leaves": None if num_leaves is None else int(num_leaves),
    }


def main():
    args = parse_args()
    set_deterministic(args.seed)
    args.outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    model = load_model_from_config(args.config, args.ckpt, device)

    train_dataset, train_reference_loader = load_datamodule(
        args.config,
        args.split_train,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
    )
    eval_dataset, eval_reference_loader = load_datamodule(
        args.config,
        args.split_eval,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
    )

    class_names = get_class_names(train_dataset) or get_class_names(eval_dataset)
    num_classes = infer_num_classes(train_dataset, model, class_names)
    class_names = get_class_names(train_dataset, num_classes) or get_class_names(eval_dataset, num_classes)
    label_ids = list(range(num_classes))

    max_train_samples = normalize_optional_count(args.max_train_samples)
    max_eval_samples = normalize_optional_count(args.max_eval_samples)

    train_loader, train_indices = build_deterministic_dataloader(
        train_dataset,
        train_reference_loader,
        max_train_samples,
        seed=int(args.seed),
    )
    eval_loader, eval_indices = build_deterministic_dataloader(
        eval_dataset,
        eval_reference_loader,
        max_eval_samples,
        seed=int(args.seed) + 1,
    )

    train_payload = extract_concept_features(
        model=model,
        dataloader=train_loader,
        split_name=args.split_train,
        device=device,
        code_mode=args.code_mode,
        predict_target=args.predict_target,
    )
    eval_payload = extract_concept_features(
        model=model,
        dataloader=eval_loader,
        split_name=args.split_eval,
        device=device,
        code_mode=args.code_mode,
        predict_target=args.predict_target,
    )

    if train_payload["feature_names"] != eval_payload["feature_names"]:
        raise ValueError("Train and eval feature names do not match.")
    if (
        train_payload["num_groups"] != eval_payload["num_groups"]
        or train_payload["concepts_per_group"] != eval_payload["concepts_per_group"]
    ):
        raise ValueError("Train and eval concept-code shapes do not match.")

    save_feature_archive(
        args.outdir / "train_features.npz",
        args.split_train,
        train_payload,
        class_names,
        train_indices,
    )
    save_feature_archive(
        args.outdir / "eval_features.npz",
        args.split_eval,
        eval_payload,
        class_names,
        eval_indices,
    )

    X_train = train_payload["X"]
    y_train_true = train_payload["y_true"]
    y_eval_true = eval_payload["y_true"]
    y_train = train_payload["y_true"] if args.predict_target == "true_label" else train_payload["y_model"]
    y_eval = eval_payload["y_true"] if args.predict_target == "true_label" else eval_payload["y_model"]

    if X_train.shape[0] != y_train.shape[0]:
        raise ValueError("Training features and targets have mismatched sample counts.")
    if eval_payload["X"].shape[0] != y_eval.shape[0]:
        raise ValueError("Eval features and targets have mismatched sample counts.")
    if np.unique(y_train).size < 2:
        raise ValueError(
            "The selected training target has fewer than two classes after extraction. "
            "Cannot fit the requested readout models."
        )

    feature_names = train_payload["feature_names"]
    num_groups = int(train_payload["num_groups"])
    concepts_per_group = int(train_payload["concepts_per_group"])

    readout_models = {
        "linear_probe": make_linear_probe(args.seed),
        "decision_tree": make_decision_tree(args),
        "random_forest": make_random_forest(args),
    }

    summary_rows = []
    per_class_rows = []
    model_summaries = {}

    for model_name, classifier in readout_models.items():
        print(f"Fitting {model_name} on {X_train.shape[0]} samples from split={args.split_train}.")
        classifier.fit(X_train, y_train)

        metrics, confusion, model_per_class_rows = evaluate_classifier(
            model_name=model_name,
            classifier=classifier,
            X_eval=eval_payload["X"],
            y_eval=y_eval,
            label_ids=label_ids,
            class_names=class_names,
        )

        tree_depth = classifier.get_depth() if model_name == "decision_tree" else None
        num_leaves = classifier.get_n_leaves() if model_name == "decision_tree" else None
        summary_rows.append(
            build_summary_row(
                args=args,
                model_name=model_name,
                metrics=metrics,
                n_train=X_train.shape[0],
                n_eval=eval_payload["X"].shape[0],
                tree_depth=tree_depth,
                num_leaves=num_leaves,
            )
        )

        if args.log_per_class_metrics:
            per_class_rows.extend(model_per_class_rows)

        save_confusion_matrix_csv(
            args.outdir / f"confusion_matrix_{model_name}.csv",
            confusion,
            class_names,
            label_ids,
        )
        save_confusion_matrix_plot(
            args.outdir / f"confusion_matrix_{model_name}.png",
            confusion,
            class_names,
            label_ids,
            title=f"{model_name.replace('_', ' ').title()} confusion matrix",
        )

        model_summary = dict(metrics)
        if model_name == "linear_probe":
            save_linear_probe_coefficients(
                args.outdir / "linear_probe_coefficients.csv",
                classifier,
                feature_names,
                class_names,
            )
            model_summary["classes_seen_in_train"] = [int(class_id) for class_id in classifier.classes_]
        elif model_name == "decision_tree":
            save_feature_importances(
                args.outdir / "decision_tree_feature_importances.csv",
                classifier.feature_importances_,
                feature_names,
            )
            save_decision_tree_artifacts(
                args.outdir,
                classifier,
                feature_names,
                class_names,
                save_text=bool(args.save_tree_text),
                save_plot=bool(args.save_tree_plot),
            )
            model_summary["tree_depth"] = int(classifier.get_depth())
            model_summary["num_leaves"] = int(classifier.get_n_leaves())
        elif model_name == "random_forest":
            save_feature_importances(
                args.outdir / "random_forest_feature_importances.csv",
                classifier.feature_importances_,
                feature_names,
            )

        model_summaries[model_name] = model_summary

    write_csv(
        args.outdir / "summary.csv",
        summary_rows,
        [
            "model_name",
            "train_split",
            "eval_split",
            "code_mode",
            "predict_target",
            "n_train",
            "n_eval",
            "accuracy",
            "macro_f1",
            "balanced_accuracy",
            "tree_depth",
            "num_leaves",
        ],
    )

    if args.log_per_class_metrics:
        write_csv(
            args.outdir / "per_class_metrics.csv",
            per_class_rows,
            ["model_name", "class_id", "class_name", "precision", "recall", "f1", "support"],
        )

    summary = {
        "config": str(args.config),
        "ckpt": str(args.ckpt),
        "code_mode": args.code_mode,
        "predict_target": args.predict_target,
        "train_split": args.split_train,
        "eval_split": args.split_eval,
        "n_train": int(X_train.shape[0]),
        "n_eval": int(eval_payload["X"].shape[0]),
        "num_classes": int(num_classes),
        "class_names": list(class_names),
        "num_groups": num_groups,
        "concepts_per_group": concepts_per_group,
        "num_features": int(len(feature_names)),
        "train_feature_archive": str(args.outdir / "train_features.npz"),
        "eval_feature_archive": str(args.outdir / "eval_features.npz"),
        "hyperparameters": {
            "seed": int(args.seed),
            "batch_size": None if args.batch_size is None else int(args.batch_size),
            "num_workers": None if args.num_workers is None else int(args.num_workers),
            "max_train_samples": None if max_train_samples is None else int(max_train_samples),
            "max_eval_samples": None if max_eval_samples is None else int(max_eval_samples),
            "tree_max_depth": None
            if normalize_optional_depth(args.tree_max_depth) is None
            else int(normalize_optional_depth(args.tree_max_depth)),
            "tree_min_samples_leaf": int(args.tree_min_samples_leaf),
            "rf_n_estimators": int(args.rf_n_estimators),
            "rf_max_depth": None
            if normalize_optional_depth(args.rf_max_depth) is None
            else int(normalize_optional_depth(args.rf_max_depth)),
        },
        "target_distributions": {
            "train_true_label_counts": {
                str(class_id): int((y_train_true == class_id).sum())
                for class_id in range(num_classes)
            },
            "eval_true_label_counts": {
                str(class_id): int((y_eval_true == class_id).sum())
                for class_id in range(num_classes)
            },
        },
        "models": model_summaries,
    }
    if "y_model" in train_payload and "y_model" in eval_payload:
        summary["target_distributions"]["train_model_pred_counts"] = {
            str(class_id): int((train_payload["y_model"] == class_id).sum())
            for class_id in range(num_classes)
        }
        summary["target_distributions"]["eval_model_pred_counts"] = {
            str(class_id): int((eval_payload["y_model"] == class_id).sum())
            for class_id in range(num_classes)
        }
    write_json(args.outdir / "summary.json", summary)

    print(
        f"Train split={args.split_train} ({X_train.shape[0]} samples) | "
        f"Eval split={args.split_eval} ({eval_payload['X'].shape[0]} samples) | "
        f"code_mode={args.code_mode} | target={args.predict_target}"
    )
    for row in summary_rows:
        if row["model_name"] == "decision_tree":
            print(
                "decision_tree: "
                f"accuracy={row['accuracy']:.4f}, macro_f1={row['macro_f1']:.4f}, "
                f"balanced_accuracy={row['balanced_accuracy']:.4f}, "
                f"depth={row['tree_depth']}, leaves={row['num_leaves']}"
            )
        else:
            print(
                f"{row['model_name']}: "
                f"accuracy={row['accuracy']:.4f}, "
                f"macro_f1={row['macro_f1']:.4f}, "
                f"balanced_accuracy={row['balanced_accuracy']:.4f}"
            )


if __name__ == "__main__":
    main()
