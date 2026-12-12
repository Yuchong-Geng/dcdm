#!/usr/bin/env python3
import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import lightning as L
import torch
import yaml
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from tqdm import tqdm

from dcdm.nn import EvalClassifier, LDCD
from dcdm.utils import instantiate_from_config
from scripts.eval.eval_utils import (
    LABEL_KEYS,
    ensure_bchw,
    get_eval_ema_scope,
    infer_soft_codes,
    load_model_from_config,
    set_deterministic,
)


ASSET_ROOT = Path(__file__).resolve().parent / "assets" / "eval_classifier"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare classifier accuracy on real validation images versus generated images from predicted concept codes."
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to the trained generative model checkpoint.")
    parser.add_argument("--config", type=Path, required=True, help="Path to the model config YAML.")
    parser.add_argument("--outdir", type=Path, required=True, help="Output directory for eval artifacts.")
    parser.add_argument("--device", type=str, default="cuda", help="Device to use.")
    parser.add_argument("--split", type=str, default="val", choices=["val", "test"], help="Evaluation split.")
    parser.add_argument(
        "--classifier_train_batch_size",
        type=int,
        default=128,
        help="Batch size used when training the eval classifier.",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=128,
        help="Batch size used for classifier comparison on each dataloader batch.",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Optional dataloader num_workers override.",
    )
    parser.add_argument(
        "--classifier_ckpt",
        type=Path,
        default=None,
        help="Optional explicit classifier checkpoint path. Defaults to a config-derived path under scripts/eval/assets.",
    )
    parser.add_argument(
        "--force_retrain_classifier",
        action="store_true",
        help="Retrain the eval classifier even if a matching checkpoint already exists.",
    )
    parser.add_argument("--classifier_max_epochs", type=int, default=50, help="Max epochs for classifier training.")
    parser.add_argument(
        "--classifier_patience",
        type=int,
        default=5,
        help="Early stopping patience on validation accuracy.",
    )
    parser.add_argument(
        "--classifier_min_delta",
        type=float,
        default=1.0e-3,
        help="Minimum validation-accuracy improvement to reset early stopping.",
    )
    parser.add_argument(
        "--classifier_learning_rate",
        type=float,
        default=1.0e-4,
        help="Learning rate for the eval classifier.",
    )
    parser.add_argument(
        "--classifier_weight_decay",
        type=float,
        default=1.0e-4,
        help="Weight decay for the eval classifier.",
    )
    parser.add_argument(
        "--classifier_weights",
        type=str,
        default="DEFAULT",
        help="Torchvision ResNet-18 weights enum name used to initialize the classifier backbone.",
    )
    parser.add_argument(
        "--classifier_crop_size",
        type=int,
        default=224,
        help="Input crop size used by the classifier.",
    )
    parser.add_argument(
        "--classifier_dropout",
        type=float,
        default=0.0,
        help="Dropout applied before the classifier head.",
    )
    parser.add_argument(
        "--classifier_label_smoothing",
        type=float,
        default=0.0,
        help="Optional label smoothing for classifier training.",
    )
    parser.add_argument(
        "--classifier_freeze_backbone",
        action="store_true",
        help="Freeze the ResNet backbone during classifier training.",
    )
    parser.add_argument(
        "--use_first_stage_reconstructions_for_real_eval",
        action="store_true",
        help="For LDCD only, evaluate real-image accuracy on deterministic first-stage reconstructions.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    return parser.parse_args()


def load_yaml_config(config_path):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def instantiate_datamodule_from_config(config, num_workers=None, batch_size=None):
    data_cfg = config["data"]
    target = data_cfg.get("target") or data_cfg.get("class_path")
    params = dict(data_cfg.get("params", data_cfg.get("init_args", {})))
    datamodule = instantiate_from_config({"target": target, "params": params})
    if num_workers is not None:
        setattr(datamodule, "num_workers", int(num_workers))
    if batch_size is not None:
        setattr(datamodule, "batch_size", int(batch_size))
    datamodule.prepare_data()
    return datamodule


def load_dataset_and_dataloader_from_config(config, split, num_workers=None, batch_size=None):
    datamodule = instantiate_datamodule_from_config(
        config,
        num_workers=num_workers,
        batch_size=batch_size,
    )
    if split == "train":
        datamodule.setup("fit")
        return datamodule.train_dataset, datamodule.train_dataloader()
    if split == "val":
        datamodule.setup("fit")
        return datamodule.val_dataset, datamodule.val_dataloader()
    datamodule.setup("test")
    return datamodule.test_dataset, datamodule.test_dataloader()
def sanitize_token(value):
    value = str(value)
    sanitized = "".join(ch if ch.isalnum() else "_" for ch in value)
    sanitized = sanitized.strip("_")
    return sanitized or "default"


def get_class_names(dataset, num_classes):
    if hasattr(dataset, "classes"):
        names = list(dataset.classes)
    elif hasattr(dataset, "class_names"):
        names = list(dataset.class_names)
    elif hasattr(dataset, "class_to_idx"):
        items = sorted(dataset.class_to_idx.items(), key=lambda item: item[1])
        names = [name for name, _ in items]
    else:
        names = [f"class_{idx}" for idx in range(num_classes)]

    if len(names) != num_classes:
        return [f"class_{idx}" for idx in range(num_classes)]
    return names


def infer_num_classes(dataset, generative_model):
    dataset_num_classes = getattr(dataset, "num_classes", None)
    if dataset_num_classes is not None:
        return int(dataset_num_classes)

    model_num_classes = getattr(generative_model, "num_classes", None)
    if model_num_classes is not None:
        return int(model_num_classes)
    raise ValueError("Could not infer the dataset number of classes.")


def extract_images_and_labels(batch):
    images = None
    labels = None

    if isinstance(batch, dict):
        for image_key in ("image", "images", "x", "x_start"):
            if image_key in batch:
                images = batch[image_key]
                break
        for label_key in LABEL_KEYS:
            if label_key in batch:
                labels = batch[label_key]
                break
    elif isinstance(batch, (list, tuple)):
        if len(batch) > 0:
            images = batch[0]
        if len(batch) > 1:
            labels = batch[1]

    if images is None:
        raise KeyError("Batch does not contain images.")
    if labels is None:
        raise KeyError("Batch does not contain labels.")

    if not torch.is_tensor(images):
        images = torch.as_tensor(images)
    if not torch.is_tensor(labels):
        labels = torch.as_tensor(labels)

    images = ensure_bchw(images.float())
    labels = labels.long().view(-1)
    return images, labels


def resolve_classifier_asset_paths(config, num_classes, args):
    if args.classifier_ckpt is not None:
        ckpt_path = Path(args.classifier_ckpt)
        metadata_path = ckpt_path.with_suffix(".json")
        return ckpt_path, metadata_path

    data_cfg = config["data"]
    data_target = data_cfg.get("target") or data_cfg.get("class_path") or "dataset"
    data_params = dict(data_cfg.get("params", data_cfg.get("init_args", {})))
    data_root = data_params.get("root") or data_params.get("data_dir") or data_params.get("dataset_path") or "dataset"

    dataset_tag = sanitize_token(Path(str(data_root)).name or data_target.split(".")[-1])
    signature_payload = {
        "data_target": data_target,
        "data_root": str(data_root),
        "num_classes": int(num_classes),
        "classifier_crop_size": int(args.classifier_crop_size),
        "classifier_dropout": float(args.classifier_dropout),
        "classifier_freeze_backbone": bool(args.classifier_freeze_backbone),
        "classifier_label_smoothing": float(args.classifier_label_smoothing),
        "classifier_weights": str(args.classifier_weights),
    }
    signature = hashlib.sha1(json.dumps(signature_payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]

    ASSET_ROOT.mkdir(parents=True, exist_ok=True)
    ckpt_path = ASSET_ROOT / f"{dataset_tag}_{num_classes}cls_{signature}.ckpt"
    metadata_path = ASSET_ROOT / f"{dataset_tag}_{num_classes}cls_{signature}.json"
    return ckpt_path, metadata_path


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def load_eval_classifier_from_checkpoint(ckpt_path, device):
    classifier = EvalClassifier.load_from_checkpoint(
        str(ckpt_path),
        map_location="cpu",
        weights=None,
    )
    classifier = classifier.to(device).eval()
    return classifier


def train_eval_classifier(
    config,
    ckpt_path,
    metadata_path,
    num_classes,
    args,
):
    datamodule = instantiate_datamodule_from_config(
        config,
        num_workers=args.num_workers,
        batch_size=args.classifier_train_batch_size,
    )
    datamodule.setup("fit")
    data_cfg = config["data"]
    data_target = data_cfg.get("target") or data_cfg.get("class_path")
    data_params = dict(data_cfg.get("params", data_cfg.get("init_args", {})))
    data_root = data_params.get("root") or data_params.get("data_dir") or data_params.get("dataset_path")

    classifier = EvalClassifier(
        num_classes=num_classes,
        learning_rate=args.classifier_learning_rate,
        weight_decay=args.classifier_weight_decay,
        weights=args.classifier_weights,
        crop_size=args.classifier_crop_size,
        dropout=args.classifier_dropout,
        freeze_backbone=args.classifier_freeze_backbone,
        label_smoothing=args.classifier_label_smoothing,
    )

    training_root = args.outdir / "classifier_training"
    training_root.mkdir(parents=True, exist_ok=True)
    logger = CSVLogger(save_dir=str(training_root), name=ckpt_path.stem)

    checkpoint_callback = ModelCheckpoint(
        dirpath=str(ckpt_path.parent),
        filename=ckpt_path.stem,
        monitor="val/acc",
        mode="max",
        save_top_k=1,
        save_last=False,
        auto_insert_metric_name=False,
    )
    early_stopping = EarlyStopping(
        monitor="val/acc",
        mode="max",
        patience=int(args.classifier_patience),
        min_delta=float(args.classifier_min_delta),
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")

    trainer = L.Trainer(
        max_epochs=int(args.classifier_max_epochs),
        logger=logger,
        callbacks=[checkpoint_callback, early_stopping, lr_monitor],
        default_root_dir=str(training_root),
        log_every_n_steps=10,
        deterministic=True,
    )
    trainer.fit(classifier, datamodule=datamodule)

    best_model_path = checkpoint_callback.best_model_path
    if not best_model_path:
        raise RuntimeError("Classifier training finished without producing a best checkpoint.")

    best_model_path = Path(best_model_path)
    if best_model_path.resolve() != ckpt_path.resolve():
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_model_path, ckpt_path)

    metadata = {
        "classifier_checkpoint": str(ckpt_path),
        "best_model_path": str(best_model_path),
        "best_val_acc": None if checkpoint_callback.best_model_score is None else float(checkpoint_callback.best_model_score.item()),
        "num_classes": int(num_classes),
        "data_target": data_target,
        "data_root": None if data_root is None else str(data_root),
        "classifier_train_batch_size": int(args.classifier_train_batch_size),
        "max_epochs": int(args.classifier_max_epochs),
        "patience": int(args.classifier_patience),
        "learning_rate": float(args.classifier_learning_rate),
        "weight_decay": float(args.classifier_weight_decay),
        "weights": str(args.classifier_weights),
        "crop_size": int(args.classifier_crop_size),
        "dropout": float(args.classifier_dropout),
        "freeze_backbone": bool(args.classifier_freeze_backbone),
        "label_smoothing": float(args.classifier_label_smoothing),
    }
    write_json(metadata_path, metadata)


def load_or_train_eval_classifier(
    config,
    ckpt_path,
    metadata_path,
    num_classes,
    device,
    args,
):
    should_train = args.force_retrain_classifier or not ckpt_path.exists()
    if should_train:
        train_eval_classifier(
            config=config,
            ckpt_path=ckpt_path,
            metadata_path=metadata_path,
            num_classes=num_classes,
            args=args,
        )

    classifier = load_eval_classifier_from_checkpoint(ckpt_path, device=device)
    classifier.eval()
    return classifier, should_train


def compute_confusion_increment(targets, preds, num_classes):
    flat_indices = targets * num_classes + preds
    counts = torch.bincount(flat_indices, minlength=num_classes * num_classes)
    return counts.view(num_classes, num_classes)


def save_confusion_matrix_csv(path, matrix, class_names):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["true_label"] + list(class_names)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row_idx, class_name in enumerate(class_names):
            row = {"true_label": class_name}
            for col_idx, pred_name in enumerate(class_names):
                row[pred_name] = int(matrix[row_idx, col_idx].item())
            writer.writerow(row)


def get_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("Matplotlib is required for confusion-matrix plots.") from exc
    return plt


def save_confusion_matrix_plot(path, matrix, class_names, title):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt = get_pyplot()
    matrix_np = matrix.cpu().numpy()
    num_classes = matrix.size(0)
    width = max(6.0, 0.75 * num_classes)
    height = max(5.0, 0.65 * num_classes)
    annotate = num_classes <= 20

    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(matrix_np, cmap="Blues", aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("predicted label")
    ax.set_ylabel("true label")
    ax.set_xticks(range(num_classes))
    ax.set_yticks(range(num_classes))
    ax.set_xticklabels(class_names, rotation=45, ha="right", fontsize=8 if num_classes > 12 else 10)
    ax.set_yticklabels(class_names, fontsize=8 if num_classes > 12 else 10)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)

    if annotate:
        threshold = matrix.max().item() * 0.5 if matrix.numel() > 0 else 0.0
        for row_idx in range(num_classes):
            for col_idx in range(num_classes):
                value = int(matrix[row_idx, col_idx].item())
                color = "white" if value > threshold else "black"
                ax.text(col_idx, row_idx, str(value), ha="center", va="center", fontsize=8, color=color)

    fig.tight_layout()
    fig.savefig(path, dpi=250)
    plt.close(fig)


@torch.no_grad()
def predict_with_classifier(classifier, images):
    images = ensure_bchw(images).float()
    logits = classifier(images)
    return logits.argmax(dim=-1)


@torch.no_grad()
def generate_from_codes(model, concept_codes):
    concept_codes = concept_codes.to(model.device).float()
    concept_cond = None
    if hasattr(model, "_build_concept_cond_from_probs"):
        concept_cond = model._build_concept_cond_from_probs(concept_codes)
    with get_eval_ema_scope(model):
        return model.sample_from_concept_code(
            concept_codes,
            concept_cond=concept_cond,
            return_intermediates=False,
            verbose=False,
        ).float()


@torch.no_grad()
def reconstruct_with_first_stage(model, images):
    if not isinstance(model, LDCD):
        raise ValueError(
            "use_first_stage_reconstructions_for_real_eval requires an LDCD model."
        )

    encoder_posterior = model.encode_first_stage(images)
    if torch.is_tensor(encoder_posterior):
        z = model.get_first_stage_encoding(encoder_posterior).detach()
    elif hasattr(encoder_posterior, "mode"):
        z = (model.scale_factor * encoder_posterior.mode()).detach()
    else:
        raise TypeError(
            f"Unsupported first-stage posterior type: {type(encoder_posterior)!r}."
        )
    return model.decode_first_stage(z).float()


@torch.no_grad()
def evaluate_real_and_generated(
    generative_model,
    classifier,
    dataloader,
    num_classes,
    class_names,
    device,
    use_first_stage_reconstructions_for_real_eval=False,
):
    real_confusion = torch.zeros((num_classes, num_classes), dtype=torch.long)
    generated_confusion = torch.zeros((num_classes, num_classes), dtype=torch.long)

    total = 0
    real_correct = 0
    generated_correct = 0

    for batch in tqdm(dataloader, desc="Classifier comparison", leave=False):
        images, labels = extract_images_and_labels(batch)

        batch_size = labels.size(0)
        if batch_size == 0:
            continue

        max_label = int(labels.max().item())
        if max_label >= num_classes:
            raise ValueError(
                f"Encountered label {max_label}, but num_classes={num_classes}."
            )

        images = images.to(device)
        real_eval_images = images
        if use_first_stage_reconstructions_for_real_eval:
            real_eval_images = reconstruct_with_first_stage(generative_model, images)

        concept_codes = infer_soft_codes(generative_model, images, device=device)
        generated_images = generate_from_codes(generative_model, concept_codes)

        real_preds = predict_with_classifier(classifier, real_eval_images).detach().cpu()
        generated_preds = predict_with_classifier(classifier, generated_images).detach().cpu()

        real_confusion += compute_confusion_increment(labels, real_preds, num_classes)
        generated_confusion += compute_confusion_increment(labels, generated_preds, num_classes)

        real_correct += int((real_preds == labels).sum().item())
        generated_correct += int((generated_preds == labels).sum().item())
        total += int(labels.numel())

    if total == 0:
        raise RuntimeError("No labeled samples were evaluated.")

    summary = {
        "num_images": int(total),
        "num_classes": int(num_classes),
        "class_names": list(class_names),
        "use_first_stage_reconstructions_for_real_eval": bool(
            use_first_stage_reconstructions_for_real_eval
        ),
        "real_accuracy": float(real_correct / total),
        "generated_accuracy": float(generated_correct / total),
        "accuracy_gap_generated_minus_real": float((generated_correct - real_correct) / total),
    }
    return summary, real_confusion, generated_confusion


def main():
    args = parse_args()
    set_deterministic(args.seed)

    args.outdir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    config = load_yaml_config(args.config)
    generative_model = load_model_from_config(args.config, args.ckpt, device)
    if args.use_first_stage_reconstructions_for_real_eval and not isinstance(
        generative_model, LDCD
    ):
        raise ValueError(
            "use_first_stage_reconstructions_for_real_eval is only supported for LDCD."
        )

    eval_dataset, eval_dataloader = load_dataset_and_dataloader_from_config(
        config,
        args.split,
        num_workers=args.num_workers,
        batch_size=max(1, int(args.eval_batch_size)),
    )

    num_classes = infer_num_classes(eval_dataset, generative_model)
    class_names = get_class_names(eval_dataset, num_classes)

    classifier_ckpt_path, classifier_metadata_path = resolve_classifier_asset_paths(config, num_classes, args)
    classifier, classifier_trained = load_or_train_eval_classifier(
        config=config,
        ckpt_path=classifier_ckpt_path,
        metadata_path=classifier_metadata_path,
        num_classes=num_classes,
        device=device,
        args=args,
    )

    summary, real_confusion, generated_confusion = evaluate_real_and_generated(
        generative_model=generative_model,
        classifier=classifier,
        dataloader=eval_dataloader,
        num_classes=num_classes,
        class_names=class_names,
        device=device,
        use_first_stage_reconstructions_for_real_eval=bool(
            args.use_first_stage_reconstructions_for_real_eval
        ),
    )

    real_csv_path = args.outdir / "real_confusion_matrix.csv"
    real_png_path = args.outdir / "real_confusion_matrix.png"
    generated_csv_path = args.outdir / "generated_confusion_matrix.csv"
    generated_png_path = args.outdir / "generated_confusion_matrix.png"

    save_confusion_matrix_csv(real_csv_path, real_confusion, class_names)
    save_confusion_matrix_csv(generated_csv_path, generated_confusion, class_names)
    save_confusion_matrix_plot(real_png_path, real_confusion, class_names, "Classifier on real images")
    save_confusion_matrix_plot(generated_png_path, generated_confusion, class_names, "Classifier on generated images")

    summary.update(
        {
            "config": str(args.config),
            "ckpt": str(args.ckpt),
            "split": args.split,
            "classifier_checkpoint": str(classifier_ckpt_path),
            "classifier_metadata": str(classifier_metadata_path),
            "classifier_trained_in_this_run": bool(classifier_trained),
            "classifier_train_batch_size": int(args.classifier_train_batch_size),
            "eval_batch_size": int(args.eval_batch_size),
            "use_first_stage_reconstructions_for_real_eval": bool(
                args.use_first_stage_reconstructions_for_real_eval
            ),
            "real_confusion_matrix_csv": str(real_csv_path),
            "real_confusion_matrix_png": str(real_png_path),
            "generated_confusion_matrix_csv": str(generated_csv_path),
            "generated_confusion_matrix_png": str(generated_png_path),
        }
    )
    write_json(args.outdir / "summary.json", summary)

    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
