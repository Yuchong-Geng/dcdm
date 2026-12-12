#!/usr/bin/env python3
import argparse
import csv
import json
import re
from datetime import datetime
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.eval_utils import (
    encode_images_with_clip,
    extract_images,
    get_code_cache_posterior_mean,
    hash_indices,
    load_clip_model,
    load_datamodule,
    set_deterministic,
    to_unit_range,
    validate_concept_prediction_cache,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Linear probes for visual predictability of learned concept posteriors."
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--code_cache_path", type=Path, default=None)
    parser.add_argument("--generated_bank_path", type=Path, default=None)
    parser.add_argument("--generated_image_tensor_path", type=Path, default=None)
    parser.add_argument("--generated_clip_feature_path", type=Path, default=None)
    parser.add_argument("--real_clip_feature_path", type=Path, default=None)
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--subset_seed", type=int, default=0)
    parser.add_argument("--eval_fraction", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--image_batch_size", type=int, default=128)
    parser.add_argument("--encoders", type=str, default="dinov2,clip")
    parser.add_argument("--feature_cache_dir", type=Path, default=None)
    parser.add_argument("--force_feature_recompute", action="store_true")
    parser.add_argument("--dinov2_model_name", type=str, default="facebook/dinov2-base")
    parser.add_argument("--dinov2_batch_size", type=int, default=64)
    parser.add_argument("--clip_model_name", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--clip_batch_size", type=int, default=128)
    parser.add_argument("--allow_encoder_downloads", action="store_true")
    parser.add_argument(
        "--ridge_alphas",
        type=str,
        default="1.0",
        help="Comma-separated ridge alphas. One value uses fixed-alpha ridge; multiple values use RidgeCV.",
    )
    parser.add_argument("--logreg_c", type=float, default=1.0)
    parser.add_argument("--logreg_max_iter", type=int, default=1000)
    parser.add_argument("--skip_kmeans", action="store_true")
    parser.add_argument("--kmeans_n_init", type=int, default=3)
    parser.add_argument("--kmeans_max_iter", type=int, default=100)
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


def parse_float_list(value):
    floats = []
    for raw in str(value).split(","):
        raw = raw.strip()
        if raw:
            floats.append(float(raw))
    if not floats:
        raise ValueError("Expected at least one float.")
    return floats


def normalize_float(value):
    if value is None:
        return None
    value = float(value)
    return value if np.isfinite(value) else None


def finite_mean(values):
    finite = [float(value) for value in values if value is not None and np.isfinite(float(value))]
    return normalize_float(np.mean(finite) if finite else None)


def finite_median(values):
    finite = [float(value) for value in values if value is not None and np.isfinite(float(value))]
    return normalize_float(np.median(finite) if finite else None)


def group_hard_assignments(posterior):
    posterior = torch.as_tensor(posterior)
    if posterior.dim() != 3:
        raise ValueError("Expected posterior with shape [N, G, K_per_group].")
    return posterior.argmax(dim=-1).long()


def chance_accuracy_from_labels(labels, num_classes):
    labels = torch.as_tensor(labels, dtype=torch.long).view(-1)
    if labels.numel() == 0:
        return None
    counts = torch.bincount(labels, minlength=int(num_classes)).float()
    probs = counts / counts.sum().clamp_min(1.0)
    return normalize_float((probs * probs).sum().item())


def adjusted_accuracy(acc, p_chance):
    if acc is None or p_chance is None:
        return None
    denom = 1.0 - float(p_chance)
    if denom <= 1e-12:
        return None
    return normalize_float((float(acc) - float(p_chance)) / denom)


def heldout_r2(y_true, y_pred, eps=1e-12):
    y_true = torch.as_tensor(y_true, dtype=torch.float32).view(-1)
    y_pred = torch.as_tensor(y_pred, dtype=torch.float32).view(-1)
    residual = ((y_true - y_pred) ** 2).sum()
    total = ((y_true - y_true.mean()) ** 2).sum()
    if float(total.item()) <= float(eps):
        return None
    return normalize_float(1.0 - residual.item() / total.item())


def summarize_usage(hard_labels, num_groups, concepts_per_group):
    hard_labels = torch.as_tensor(hard_labels, dtype=torch.long)
    usage = {}
    for group_idx in range(int(num_groups)):
        counts = torch.bincount(
            hard_labels[:, group_idx],
            minlength=int(concepts_per_group),
        ).long()
        total = counts.sum().item()
        probs = counts.float() / max(1, total)
        chance = float((probs * probs).sum().item())
        effective = None if chance <= 1e-12 else 1.0 / chance
        usage[f"group_{group_idx}"] = {
            "counts": [int(x) for x in counts.tolist()],
            "fractions": [float(x) for x in probs.tolist()],
            "num_active_components": int((counts > 0).sum().item()),
            "effective_components": normalize_float(effective),
            "chance_accuracy": normalize_float(chance),
        }
    return usage


def select_cache_rows(num_samples, max_samples, subset_seed):
    num_samples = int(num_samples)
    if max_samples is None or int(max_samples) <= 0 or int(max_samples) >= num_samples:
        return torch.arange(num_samples, dtype=torch.long)
    rng = np.random.default_rng(int(subset_seed))
    rows = rng.choice(num_samples, size=int(max_samples), replace=False)
    rows.sort()
    return torch.from_numpy(rows.astype(np.int64, copy=False))


class DatasetIndexView(Dataset):
    def __init__(self, dataset, dataset_indices):
        self.dataset = dataset
        self.dataset_indices = torch.as_tensor(dataset_indices, dtype=torch.long).view(-1)

    def __len__(self):
        return int(self.dataset_indices.numel())

    def __getitem__(self, index):
        dataset_index = int(self.dataset_indices[int(index)].item())
        sample = self.dataset[dataset_index]
        if isinstance(sample, dict):
            sample = dict(sample)
            sample["index"] = dataset_index
            return sample
        if isinstance(sample, (list, tuple)) and len(sample) >= 2:
            return {
                "image": sample[0],
                "target": sample[1],
                "index": dataset_index,
            }
        if torch.is_tensor(sample):
            return {
                "image": sample,
                "index": dataset_index,
            }
        raise TypeError("Dataset samples must be dicts, image/label tuples, or image tensors.")


class TensorImageDataset(Dataset):
    def __init__(self, images):
        self.images = images

    def __len__(self):
        return int(self.images.size(0))

    def __getitem__(self, index):
        image = self.images[int(index)]
        if image.dtype == torch.uint8:
            image = image.float() / 255.0
        return {
            "image": image,
            "index": int(index),
        }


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
    for start in range(0, images.size(0), int(batch_size)):
        batch = images[start : start + int(batch_size)]
        pixel_values = preprocess_for_dinov2(processor, batch).to(device=device, dtype=torch.float32)
        outputs = model(pixel_values=pixel_values)
        feats = outputs.last_hidden_state[:, 0].float()
        features.append(F.normalize(feats, dim=-1))
    return torch.cat(features, dim=0)


def load_encoder(encoder_name, args, device):
    if encoder_name == "dinov2":
        model, processor = load_dinov2_model(
            args.dinov2_model_name,
            device,
            local_files_only=not bool(args.allow_encoder_downloads),
        )
        return {
            "model": model,
            "processor": processor,
            "model_name": args.dinov2_model_name,
            "batch_size": int(args.dinov2_batch_size),
        }
    if encoder_name == "clip":
        model, processor = load_clip_model(
            args.clip_model_name,
            device,
            local_files_only=not bool(args.allow_encoder_downloads),
        )
        return {
            "model": model,
            "processor": processor,
            "model_name": args.clip_model_name,
            "batch_size": int(args.clip_batch_size),
        }
    raise ValueError(f"Unsupported encoder: {encoder_name}")


@torch.no_grad()
def encode_batch(encoder_name, encoder_payload, images, device):
    if encoder_name == "dinov2":
        return encode_images_with_dinov2(
            encoder_payload["model"],
            encoder_payload["processor"],
            images,
            device,
            batch_size=encoder_payload["batch_size"],
        )
    if encoder_name == "clip":
        return encode_images_with_clip(
            encoder_payload["model"],
            encoder_payload["processor"],
            images,
            device,
            batch_size=encoder_payload["batch_size"],
        )
    raise ValueError(f"Unsupported encoder: {encoder_name}")


def sanitize_name(value):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-")


def make_feature_cache_path(feature_cache_dir, encoder_name, model_name, split, dataset_indices):
    digest = hash_indices(torch.as_tensor(dataset_indices, dtype=torch.long).numpy())[:12]
    model_slug = sanitize_name(model_name)
    return Path(feature_cache_dir) / f"{encoder_name}_{model_slug}_{split}_n{len(dataset_indices)}_{digest}.pt"


def load_cached_features(cache_path, encoder_name, model_name, dataset_indices):
    if not cache_path.exists():
        return None
    payload = torch.load(cache_path, map_location="cpu")
    expected_hash = hash_indices(torch.as_tensor(dataset_indices, dtype=torch.long).numpy())
    if payload.get("encoder") != encoder_name:
        return None
    if payload.get("model_name") != model_name:
        return None
    if payload.get("indices_hash") != expected_hash:
        return None
    return F.normalize(payload["features"].float(), dim=-1)


def save_cached_features(cache_path, features, encoder_name, model_name, split, dataset_indices):
    dataset_indices = torch.as_tensor(dataset_indices, dtype=torch.long).view(-1)
    payload = {
        "encoder": encoder_name,
        "model_name": model_name,
        "split": str(split),
        "num_samples": int(dataset_indices.numel()),
        "dataset_indices": dataset_indices,
        "indices_hash": hash_indices(dataset_indices.numpy()),
        "features": F.normalize(features.detach().cpu().float(), dim=-1),
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, cache_path)


def compute_or_load_features(encoder_name, dataset, dataset_indices, args, device, feature_rows=None):
    model_name = args.dinov2_model_name if encoder_name == "dinov2" else args.clip_model_name
    if encoder_name == "clip" and args.real_clip_feature_path is not None and not args.force_feature_recompute:
        clip_path = Path(args.real_clip_feature_path)
        if clip_path.exists():
            feature_rows = dataset_indices if feature_rows is None else feature_rows
            features = load_indexed_feature_payload(clip_path, feature_rows)
            return features, clip_path

    cache_path = make_feature_cache_path(
        args.feature_cache_dir,
        encoder_name,
        model_name,
        args.split,
        dataset_indices,
    )
    if not args.force_feature_recompute:
        cached = load_cached_features(cache_path, encoder_name, model_name, dataset_indices)
        if cached is not None:
            print(f"Loaded cached {encoder_name} features: {cache_path}")
            return cached, cache_path

    encoder_payload = load_encoder(encoder_name, args, device)
    indexed_dataset = DatasetIndexView(dataset, dataset_indices)
    loader = DataLoader(
        indexed_dataset,
        batch_size=int(args.image_batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available() and device.type == "cuda",
    )
    batches = []
    for batch in tqdm(loader, desc=f"Encoding {encoder_name}", leave=False):
        images = extract_images(batch)
        features = encode_batch(encoder_name, encoder_payload, images, device)
        batches.append(features.detach().cpu().float())
    encoded = F.normalize(torch.cat(batches, dim=0), dim=-1)
    save_cached_features(cache_path, encoded, encoder_name, model_name, args.split, dataset_indices)
    print(f"Saved cached {encoder_name} features: {cache_path}")
    return encoded, cache_path


def load_feature_payload(path):
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict):
        features = payload.get("features")
    else:
        features = payload
    if features is None:
        raise ValueError(f"Feature payload has no `features`: {path}")
    return F.normalize(features.float(), dim=-1)


def load_indexed_feature_payload(path, row_indices):
    row_indices = torch.as_tensor(row_indices, dtype=torch.long).view(-1)
    return load_feature_payload(path)[row_indices]


def resolve_path(value, anchor=None):
    if value is None:
        return None
    path = Path(value)
    if path.is_absolute() or path.exists():
        return path
    if anchor is not None:
        anchored = Path(anchor) / path
        if anchored.exists():
            return anchored
    return path


def infer_generated_clip_feature_path(generated_bank_path, model_name):
    tensor_dir = Path(generated_bank_path).parent
    candidates = sorted(tensor_dir.glob("generated_bank_clip_features_*.pt"))
    if len(candidates) == 1:
        return candidates[0]
    model_key = sanitize_name(str(model_name).replace("/", "_").replace("-", "_")).replace("-", "_")
    for path in candidates:
        if model_key.lower() in path.name.lower():
            return path
    return None


def load_generated_images(generated_bank_path, generated_bank, explicit_path):
    if explicit_path is not None:
        image_path = Path(explicit_path)
    else:
        image_path = resolve_path(
            generated_bank.get("generated_images_tensor_path"),
            anchor=REPO_ROOT,
        )
        if image_path is not None and not image_path.exists():
            sibling = Path(generated_bank_path).parent / "generated_images_uint8.pt"
            image_path = sibling if sibling.exists() else image_path
    if image_path is None or not image_path.exists():
        if generated_bank.get("images") is not None:
            return generated_bank["images"], None
        raise FileNotFoundError("Generated-image tensor is required to compute uncached image features.")
    payload = torch.load(image_path, map_location="cpu")
    images = payload.get("images") if isinstance(payload, dict) else payload
    if images is None:
        raise ValueError(f"Generated image payload has no images: {image_path}")
    return images, image_path


def compute_or_load_generated_features(encoder_name, generated_bank, row_indices, args, device):
    row_indices = torch.as_tensor(row_indices, dtype=torch.long).view(-1)
    model_name = args.dinov2_model_name if encoder_name == "dinov2" else args.clip_model_name
    if encoder_name == "clip" and not args.force_feature_recompute:
        clip_path = args.generated_clip_feature_path or infer_generated_clip_feature_path(
            args.generated_bank_path,
            args.clip_model_name,
        )
        if clip_path is not None and Path(clip_path).exists():
            features = load_feature_payload(clip_path)[row_indices]
            return features, Path(clip_path)

    cache_path = make_feature_cache_path(
        args.feature_cache_dir,
        encoder_name,
        model_name,
        "generated",
        row_indices,
    )
    if not args.force_feature_recompute:
        cached = load_cached_features(cache_path, encoder_name, model_name, row_indices)
        if cached is not None:
            print(f"Loaded cached {encoder_name} generated features: {cache_path}")
            return cached, cache_path

    images, image_path = load_generated_images(
        args.generated_bank_path,
        generated_bank,
        args.generated_image_tensor_path,
    )
    dataset = TensorImageDataset(images[row_indices])
    loader = DataLoader(
        dataset,
        batch_size=int(args.image_batch_size),
        shuffle=False,
        num_workers=int(args.num_workers),
        pin_memory=torch.cuda.is_available() and device.type == "cuda",
    )
    encoder_payload = load_encoder(encoder_name, args, device)
    batches = []
    for batch in tqdm(loader, desc=f"Encoding generated {encoder_name}", leave=False):
        features = encode_batch(encoder_name, encoder_payload, extract_images(batch), device)
        batches.append(features.detach().cpu().float())
    encoded = F.normalize(torch.cat(batches, dim=0), dim=-1)
    save_cached_features(cache_path, encoded, encoder_name, model_name, "generated", row_indices)
    print(f"Saved cached {encoder_name} generated features: {cache_path}")
    if image_path is not None:
        print(f"Used generated image tensor: {image_path}")
    return encoded, cache_path


def make_train_eval_split(labels, eval_fraction, seed, group_ids=None):
    from sklearn.model_selection import ShuffleSplit, StratifiedShuffleSplit

    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    indices = np.arange(labels.shape[0])
    split_labels = labels
    split_indices = indices
    inverse_groups = None
    if group_ids is not None:
        group_ids = np.asarray(group_ids, dtype=np.int64).reshape(-1)
        if group_ids.shape[0] != labels.shape[0]:
            raise ValueError("group_ids must have the same length as labels.")
        unique_groups, first_indices, inverse_groups = np.unique(
            group_ids,
            return_index=True,
            return_inverse=True,
        )
        split_labels = labels[first_indices]
        split_indices = np.arange(unique_groups.shape[0])

    eval_count = int(round(labels.shape[0] * float(eval_fraction)))
    if group_ids is not None:
        eval_count = int(round(split_indices.shape[0] * float(eval_fraction)))
    unique, counts = np.unique(split_labels, return_counts=True)
    can_stratify = (
        unique.size > 1
        and counts.min() >= 2
        and eval_count >= unique.size
        and split_indices.shape[0] - eval_count >= unique.size
    )
    if can_stratify:
        splitter = StratifiedShuffleSplit(
            n_splits=1,
            test_size=float(eval_fraction),
            random_state=int(seed),
        )
        train_idx, eval_idx = next(splitter.split(split_indices, split_labels))
    else:
        splitter = ShuffleSplit(
            n_splits=1,
            test_size=float(eval_fraction),
            random_state=int(seed),
        )
        train_idx, eval_idx = next(splitter.split(split_indices))
    if inverse_groups is not None:
        train_mask = np.isin(inverse_groups, train_idx)
        eval_mask = np.isin(inverse_groups, eval_idx)
        train_idx = indices[train_mask]
        eval_idx = indices[eval_mask]
    return train_idx.astype(np.int64), eval_idx.astype(np.int64), bool(can_stratify)


def evaluate_ridge_group(features, targets, hard_labels, train_idx, eval_idx, alphas):
    from sklearn.linear_model import Ridge, RidgeCV

    x_train = features[train_idx].numpy()
    x_eval = features[eval_idx].numpy()
    target_rows = []
    r2_values = []
    selected_alphas = []
    hard_counts = torch.bincount(hard_labels, minlength=targets.shape[1])
    for concept_idx in range(targets.shape[1]):
        y_train = targets[train_idx, concept_idx].numpy()
        y_eval = targets[eval_idx, concept_idx].numpy()
        if len(alphas) == 1:
            model = Ridge(alpha=float(alphas[0]), fit_intercept=True)
        else:
            model = RidgeCV(alphas=np.asarray(alphas, dtype=np.float64), fit_intercept=True)
        model.fit(x_train, y_train)
        pred = model.predict(x_eval)
        score = heldout_r2(torch.from_numpy(y_eval), torch.from_numpy(pred))
        selected_alpha = float(getattr(model, "alpha_", float(alphas[0])))
        selected_alphas.append(selected_alpha)
        r2_values.append(score)
        target_rows.append(
            {
                "concept_idx": int(concept_idx),
                "r2": score,
                "ridge_lambda": selected_alpha,
                "target_mean": normalize_float(float(targets[:, concept_idx].mean().item())),
                "target_std": normalize_float(float(targets[:, concept_idx].std(unbiased=False).item())),
                "hard_count": int(hard_counts[concept_idx].item()),
                "hard_fraction": normalize_float(float(hard_counts[concept_idx].item()) / max(1, int(hard_labels.numel()))),
            }
        )
    return {
        "mean_r2": finite_mean(r2_values),
        "median_r2": finite_median(r2_values),
        "ridge_lambda_mean": finite_mean(selected_alphas),
        "per_concept": target_rows,
    }


def macro_accuracy(y_true, y_pred, num_classes):
    per_class = []
    for class_idx in range(int(num_classes)):
        mask = y_true == class_idx
        if np.any(mask):
            per_class.append(float(np.mean(y_pred[mask] == class_idx)))
    return normalize_float(np.mean(per_class) if per_class else None)


def confusion_matrix_counts(y_true, y_pred, num_classes):
    y_true = torch.as_tensor(y_true, dtype=torch.long).view(-1)
    y_pred = torch.as_tensor(y_pred, dtype=torch.long).view(-1)
    matrix = torch.zeros((int(num_classes), int(num_classes)), dtype=torch.long)
    for true_label, pred_label in zip(y_true.tolist(), y_pred.tolist()):
        if 0 <= true_label < int(num_classes) and 0 <= pred_label < int(num_classes):
            matrix[int(true_label), int(pred_label)] += 1
    return matrix


def evaluate_logistic_group(features, labels, train_idx, eval_idx, num_classes, args):
    from sklearn.linear_model import LogisticRegression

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
    model = LogisticRegression(
        C=float(args.logreg_c),
        solver="lbfgs",
        max_iter=int(args.logreg_max_iter),
    )
    model.fit(features[train_idx].numpy(), y_train)
    pred = model.predict(features[eval_idx].numpy())
    acc = normalize_float(float(np.mean(pred == y_eval)))
    p_chance = chance_accuracy_from_labels(labels, num_classes)
    return {
        "acc": acc,
        "acc_adj": adjusted_accuracy(acc, p_chance),
        "acc_macro": macro_accuracy(y_eval, pred, num_classes),
        "p_chance": p_chance,
        "num_train": int(train_idx.size),
        "num_eval": int(eval_idx.size),
        "num_train_classes": int(np.unique(y_train).size),
        "num_eval_classes": int(np.unique(y_eval).size),
        "confusion_matrix": confusion_matrix_counts(y_eval, pred, num_classes).numpy(),
    }


def evaluate_probe_targets(features, posterior, hard_labels, encoder_name, baseline_name, args, split_group_ids=None):
    num_groups = int(posterior.shape[1])
    concepts_per_group = int(posterior.shape[2])
    alphas = parse_float_list(args.ridge_alphas)
    concept_rows = []
    class_rows = []
    confusion_matrices = {}
    for group_idx in range(num_groups):
        labels = hard_labels[:, group_idx].long()
        train_idx, eval_idx, stratified = make_train_eval_split(
            labels.numpy(),
            eval_fraction=float(args.eval_fraction),
            seed=int(args.seed) + group_idx,
            group_ids=None if split_group_ids is None else np.asarray(split_group_ids),
        )
        ridge = evaluate_ridge_group(
            features,
            posterior[:, group_idx, :].float(),
            labels,
            train_idx,
            eval_idx,
            alphas,
        )
        logistic = evaluate_logistic_group(
            features,
            labels,
            train_idx,
            eval_idx,
            concepts_per_group,
            args,
        )
        group_counts = torch.bincount(labels, minlength=concepts_per_group)
        group_probs = group_counts.float() / max(1, int(group_counts.sum().item()))
        class_rows.append(
            {
                "encoder": encoder_name,
                "baseline": baseline_name,
                "group_idx": int(group_idx),
                "acc": logistic["acc"],
                "acc_adj": logistic["acc_adj"],
                "acc_macro": logistic["acc_macro"],
                "p_chance": logistic["p_chance"],
                "num_train": logistic["num_train"],
                "num_eval": logistic["num_eval"],
                "num_train_classes": logistic["num_train_classes"],
                "num_eval_classes": logistic["num_eval_classes"],
                "stratified_split": bool(stratified),
                "num_active_components": int((group_counts > 0).sum().item()),
                "effective_components": normalize_float(
                    None if float((group_probs * group_probs).sum().item()) <= 1e-12 else 1.0 / float((group_probs * group_probs).sum().item())
                ),
                "mean_r2": ridge["mean_r2"],
                "median_r2": ridge["median_r2"],
                "ridge_lambda_mean": ridge["ridge_lambda_mean"],
            }
        )
        for row in ridge["per_concept"]:
            concept_rows.append(
                {
                    "encoder": encoder_name,
                    "baseline": baseline_name,
                    "group_idx": int(group_idx),
                    **row,
                }
            )
        key = f"{encoder_name}__{baseline_name}__group_{group_idx}"
        confusion_matrices[key] = logistic["confusion_matrix"]
    return class_rows, concept_rows, confusion_matrices


def shuffled_posterior_baseline(posterior, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    shuffled = posterior.clone()
    for group_idx in range(posterior.shape[1]):
        order = torch.randperm(posterior.shape[0], generator=generator)
        shuffled[:, group_idx, :] = posterior[order, group_idx, :]
    return shuffled


def one_hot_from_labels(labels, num_classes):
    labels = torch.as_tensor(labels, dtype=torch.long)
    return F.one_hot(labels, num_classes=int(num_classes)).float()


def kmeans_reference_targets(features, num_groups, concepts_per_group, args):
    from sklearn.cluster import KMeans

    model = KMeans(
        n_clusters=int(concepts_per_group),
        n_init=int(args.kmeans_n_init),
        max_iter=int(args.kmeans_max_iter),
        random_state=int(args.seed),
    )
    labels = torch.from_numpy(model.fit_predict(features.numpy())).long()
    group_labels = labels[:, None].repeat(1, int(num_groups))
    posterior = one_hot_from_labels(group_labels, int(concepts_per_group))
    return posterior, group_labels


def load_generated_probe_inputs(args):
    generated_bank = torch.load(args.generated_bank_path, map_location="cpu")
    if "posterior_mean_codes" not in generated_bank:
        raise ValueError(f"Generated bank has no posterior_mean_codes: {args.generated_bank_path}")
    posterior_all = generated_bank["posterior_mean_codes"].float()
    if posterior_all.dim() != 3:
        raise ValueError("Expected generated posterior_mean_codes with shape [N, G, K_per_group].")
    row_indices = select_cache_rows(
        int(posterior_all.shape[0]),
        args.max_samples,
        args.subset_seed,
    )
    posterior = posterior_all[row_indices]
    hard_labels = group_hard_assignments(posterior)
    split_group_ids = None
    if "source_cache_indices" in generated_bank:
        split_group_ids = generated_bank["source_cache_indices"][row_indices].long().numpy()
    return generated_bank, row_indices, posterior, hard_labels, split_group_ids


def aggregate_summary(class_rows, concept_rows):
    summary = {}
    keys = sorted({(row["encoder"], row["baseline"]) for row in class_rows})
    for encoder_name, baseline_name in keys:
        class_subset = [
            row for row in class_rows
            if row["encoder"] == encoder_name and row["baseline"] == baseline_name
        ]
        concept_subset = [
            row for row in concept_rows
            if row["encoder"] == encoder_name and row["baseline"] == baseline_name
        ]
        summary.setdefault(encoder_name, {})[baseline_name] = {
            "flavor_a": {
                "mean_r2": finite_mean([row["r2"] for row in concept_subset]),
                "median_r2": finite_median([row["r2"] for row in concept_subset]),
                "ridge_lambda_mean": finite_mean([row["ridge_lambda"] for row in concept_subset]),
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


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return normalize_float(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable.")


def write_notes(args, encoders, feature_paths):
    notes = [
        f"# Linear probe concept predictability: {args.run_name}",
        "",
        "## Inputs",
        f"- config: `{args.config}`",
        f"- code cache: `{args.code_cache_path}`",
        f"- generated bank: `{args.generated_bank_path}`",
        f"- generated image tensor: `{args.generated_image_tensor_path}`",
        f"- generated CLIP feature tensor: `{args.generated_clip_feature_path}`",
        f"- real CLIP feature tensor: `{args.real_clip_feature_path}`",
        f"- split: `{args.split}`",
        f"- max samples: `{args.max_samples}`",
        f"- subset seed: `{args.subset_seed}`",
        "",
        "## Probe",
        "- Primary target uses all selected cache rows, not top-k concept exemplars.",
        "- Classification is group-wise: `argmax_k q_g(x)` for each concept group.",
        "- Regression is per component: ridge predicts `q_{g,k}(x)` from frozen image embeddings.",
        "- Desired trend: higher R2, adjusted accuracy, and macro accuracy; random baseline should stay near zero.",
        f"- Eval fraction: `{args.eval_fraction}`.",
        f"- Ridge alphas: `{args.ridge_alphas}`.",
        f"- Logistic C: `{args.logreg_c}`.",
        "",
        "## References",
        "- `model`: cached posterior means from the concept classifier.",
        "- `random`: per-group shuffled posterior rows; scores should be near zero.",
        "- `kmeans`: one embedding k-means partition with `concepts_per_group` clusters, reused as a per-group reference.",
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
    if args.generated_bank_path is None and (args.config is None or args.code_cache_path is None):
        raise ValueError("Provide either --generated_bank_path or both --config and --code_cache_path.")
    if args.run_name is None:
        stem = args.generated_bank_path.parent.parent.name if args.generated_bank_path is not None else args.config.stem
        args.run_name = f"{stem}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.feature_cache_dir is None:
        args.feature_cache_dir = args.outdir / "features"
    if not 0.0 < float(args.eval_fraction) < 1.0:
        raise ValueError("--eval_fraction must be in (0, 1).")
    set_deterministic(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    generated_bank = None
    split_group_ids = None
    if args.generated_bank_path is not None:
        generated_bank, probe_rows, posterior, hard_labels, split_group_ids = load_generated_probe_inputs(args)
        num_groups = int(posterior.shape[1])
        concepts_per_group = int(posterior.shape[2])
        dataset = None
        dataset_indices = probe_rows.long()
    else:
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

        dataset, _ = load_datamodule(
            args.config,
            args.split,
            num_workers=args.num_workers,
            batch_size=args.image_batch_size,
            shuffle_override=False,
        )

    encoder_names = parse_encoder_list(args.encoders)
    feature_paths = {}
    all_class_rows = []
    all_concept_rows = []
    all_confusion_matrices = {}
    for encoder_name in encoder_names:
        if generated_bank is not None:
            features, cache_path = compute_or_load_generated_features(
                encoder_name,
                generated_bank,
                probe_rows,
                args,
                device,
            )
        else:
            features, cache_path = compute_or_load_features(
                encoder_name,
                dataset,
                dataset_indices,
                args,
                device,
                feature_rows=probe_rows,
            )
        feature_paths[encoder_name] = str(cache_path)
        baselines = [
            ("model", posterior, hard_labels),
        ]
        random_posterior = shuffled_posterior_baseline(
            posterior,
            seed=int(args.seed) + 90000,
        )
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
            class_rows, concept_rows, matrices = evaluate_probe_targets(
                features,
                target_posterior,
                target_labels,
                encoder_name,
                baseline_name,
                args,
                split_group_ids=split_group_ids,
            )
            all_class_rows.extend(class_rows)
            all_concept_rows.extend(concept_rows)
            all_confusion_matrices.update(matrices)

    class_fields = [
        "encoder",
        "baseline",
        "group_idx",
        "acc",
        "acc_adj",
        "acc_macro",
        "p_chance",
        "num_train",
        "num_eval",
        "num_train_classes",
        "num_eval_classes",
        "stratified_split",
        "num_active_components",
        "effective_components",
        "mean_r2",
        "median_r2",
        "ridge_lambda_mean",
    ]
    concept_fields = [
        "encoder",
        "baseline",
        "group_idx",
        "concept_idx",
        "r2",
        "ridge_lambda",
        "target_mean",
        "target_std",
        "hard_count",
        "hard_fraction",
    ]
    write_csv(args.outdir / "classification_metrics.csv", all_class_rows, class_fields)
    write_csv(args.outdir / "per_concept_r2.csv", all_concept_rows, concept_fields)
    np.savez_compressed(args.outdir / "confusion_matrix.npz", **all_confusion_matrices)

    summary = {
        "run_name": args.run_name,
        "config": str(args.config),
        "code_cache_path": str(args.code_cache_path),
        "generated_bank_path": str(args.generated_bank_path),
        "generated_image_tensor_path": str(args.generated_image_tensor_path),
        "generated_clip_feature_path": str(args.generated_clip_feature_path),
        "real_clip_feature_path": str(args.real_clip_feature_path),
        "split": str(args.split),
        "num_samples": int(probe_rows.numel()),
        "num_groups": num_groups,
        "concepts_per_group": concepts_per_group,
        "encoders": encoder_names,
        "feature_cache_paths": feature_paths,
        "usage": summarize_usage(hard_labels, num_groups, concepts_per_group),
        "aggregate": aggregate_summary(all_class_rows, all_concept_rows),
    }
    with open(args.outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=json_default)
    write_notes(args, encoder_names, feature_paths)
    print(f"Wrote linear probe outputs to {args.outdir}")


if __name__ == "__main__":
    main()
