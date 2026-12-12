#!/usr/bin/env python3
import argparse
import itertools
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from scripts.eval.eval_utils import (
    build_generation_conditioning,
    compute_dominant_cluster_metadata,
    encode_images_with_clip,
    compute_lpips_batch,
    compute_ms_ssim_batch,
    extract_images_and_labels,
    generate_from_concept_code,
    get_code_cache_posterior_mean,
    get_class_names,
    get_default_code_cache_path,
    infer_soft_codes_and_group_logits,
    load_clip_model,
    load_datamodule,
    load_lpips_metric,
    load_model_from_config,
    load_ms_ssim_metric,
    load_or_build_concept_prediction_cache,
    resolve_batch_dataset_indices,
    set_deterministic,
    to_unit_range,
    write_csv,
    write_json,
)


FEATURE_CACHE_ENABLED = True
SAVE_PNGS = False
FID_COV_EPS = 1e-6
MIN_FID_SAMPLES = 2
INCEPTION_INPUT_SIZE = 299
INCEPTION_MEAN = (0.485, 0.456, 0.406)
INCEPTION_STD = (0.229, 0.224, 0.225)
KID_SUBSET_SIZE = 1000
KID_NUM_SUBSETS = 100
INCEPTION_SCORE_NUM_SPLITS = 10
PRECISION_RECALL_K = 3
PRECISION_RECALL_MAX_SAMPLES = 5000
PRECISION_RECALL_MEMBERSHIP_BATCH = 256
LPIPS_MS_SSIM_SUBSET_SIZE = 256
LPIPS_MS_SSIM_NUM_PAIRS = 1024
LPIPS_MS_SSIM_BATCH_SIZE = 64
MAX_GENERATED_IMAGE_CACHE_BYTES = 512 * 1024 * 1024
DEFAULT_GENERATED_IMAGE_TENSOR_MAX_BYTES = 512 * 1024 * 1024

SUMMARY_FIELDNAMES = [
    "checkpoint",
    "config",
    "split",
    "sampler",
    "num_ddim_steps",
    "ddim_eta",
    "num_gen",
    "num_cached_codes",
    "batch_size",
    "feature_batch_size",
    "max_samples",
    "subset_seed",
    "subset_source_size",
    "subset_num_samples",
    "subset_indices_hash",
    "subset_indices_path",
    "seed",
    "fid",
    "kid_mean",
    "kid_std",
    "precision",
    "recall",
    "is_mean",
    "is_std",
    "feature_avg_pairwise_distance",
    "feature_mean_variance",
    "lpips_mean",
    "lpips_std",
    "ms_ssim_mean",
    "ms_ssim_std",
    "label_grouped_fid_mean",
    "label_grouped_precision_mean",
    "label_grouped_recall_mean",
    "cluster_grouped_fid_mean",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate generation-heavy metrics from a shared bank of concept-conditioned samples."
    )
    parser.add_argument(
        "--checkpoint",
        "--ckpt",
        dest="checkpoint",
        type=Path,
        required=True,
        help="Path to the Lightning checkpoint.",
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to the model config YAML.")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size for caching and generation.")
    parser.add_argument(
        "--feature_batch_size",
        type=int,
        default=0,
        help="Optional smaller batch size for real-bank Inception feature extraction. Defaults to --batch_size.",
    )
    parser.add_argument(
        "--clip_model_name",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="CLIP model name used for cached semantic image embeddings.",
    )
    parser.add_argument(
        "--clip_batch_size",
        type=int,
        default=0,
        help="Optional smaller batch size for CLIP feature extraction. Defaults to --feature_batch_size.",
    )
    parser.add_argument(
        "--skip_clip_feature_cache",
        action="store_true",
        help="Disable CLIP image embedding caching for generated and real banks.",
    )
    parser.add_argument(
        "--export_generated_images_tensor",
        action="store_true",
        help=(
            "Save the full generated image bank as a compact uint8 tensor sidecar when it fits "
            "within --generated_image_tensor_max_bytes."
        ),
    )
    parser.add_argument(
        "--generated_image_tensor_max_bytes",
        type=int,
        default=DEFAULT_GENERATED_IMAGE_TENSOR_MAX_BYTES,
        help=(
            "Maximum serialized size budget for the exported generated image tensor sidecar. "
            "Ignored unless --export_generated_images_tensor is set."
        ),
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--output_dir",
        "--outdir",
        dest="output_dir",
        type=Path,
        required=True,
        help="Output directory.",
    )
    parser.add_argument(
        "--code_cache_path",
        type=Path,
        default=None,
        help="Optional path to a shared cached split code-logit tensor file.",
    )
    parser.add_argument(
        "--cache_only",
        action="store_true",
        help="Build and validate the concept-code cache, write its provenance, and exit.",
    )
    parser.add_argument(
        "--bank_only",
        action="store_true",
        help=(
            "Build the generated and real source-aligned banks (including image/feature caches) "
            "and exit before FID/KID/precision/recall computation."
        ),
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "val"],
        help="Dataset split used for code caching, generation, and reference metrics.",
    )
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Optional deterministic subset size for the selected split. Use <=0 for the full split.",
    )
    parser.add_argument(
        "--subset_seed",
        type=int,
        default=0,
        help="Seed used when --max_samples selects a deterministic split subset.",
    )
    parser.add_argument(
        "--use_ddim",
        action="store_true",
        help="Use DDIM sampling instead of the default DDPM schedule for generated-bank sampling.",
    )
    parser.add_argument(
        "--num_ddim_steps",
        type=int,
        default=50,
        help="Number of DDIM steps to use when --use_ddim is enabled.",
    )
    parser.add_argument(
        "--ddim_eta",
        type=float,
        default=0.0,
        help="DDIM eta. Use 0.0 for deterministic sampling.",
    )
    return parser.parse_args()


def resolve_feature_batch_size(args):
    return int(args.batch_size) if int(args.feature_batch_size) <= 0 else int(args.feature_batch_size)


def resolve_clip_batch_size(args, feature_batch_size):
    return int(feature_batch_size) if int(args.clip_batch_size) <= 0 else int(args.clip_batch_size)


def get_artifact_path(output_dir, artifact_group, filename):
    path = output_dir / str(artifact_group) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def sanitize_name(value):
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")


def get_clip_feature_cache_path(output_dir, space_name, clip_model_name):
    safe_name = sanitize_name(clip_model_name)
    return get_artifact_path(output_dir, "tensors", f"{space_name}_clip_features_{safe_name}.pt")


def get_generated_image_tensor_path(output_dir):
    return get_artifact_path(output_dir, "tensors", "generated_images_uint8.pt")


def cache_header_matches(cache_payload, expected_header):
    actual_header = cache_payload.get("cache_header", {})
    for key, expected_value in expected_header.items():
        if actual_header.get(key) != expected_value:
            return False
    return True


def load_cached_clip_feature_payload(cache_path, expected_header):
    if cache_path is None or not cache_path.exists():
        return None
    cache_payload = torch.load(cache_path, map_location="cpu")
    if not cache_header_matches(cache_payload, expected_header):
        return None
    return cache_payload


def save_clip_feature_payload(cache_path, expected_header, features):
    torch.save(
        {
            "cache_header": expected_header,
            "features": features.detach().cpu().float(),
        },
        cache_path,
    )
    return cache_path


def load_cached_generated_image_tensor_payload(cache_path, expected_header):
    if cache_path is None or not cache_path.exists():
        return None
    cache_payload = torch.load(cache_path, map_location="cpu")
    if not cache_header_matches(cache_payload, expected_header):
        return None
    return cache_payload


def save_generated_image_tensor_payload(cache_path, expected_header, images):
    torch.save(
        {
            "cache_header": expected_header,
            "images": images.detach().cpu().contiguous(),
            "storage_dtype": str(images.dtype),
            "shape": [int(dim) for dim in images.shape],
        },
        cache_path,
    )
    return cache_path


def tensor_to_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def to_json_scalar(value):
    if value is None:
        return None
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def to_lpips_range(images):
    images = images.float()
    if images.min() >= 0:
        images = images * 2.0 - 1.0
    return images.clamp(-1.0, 1.0)


def quantize_images_to_uint8(images):
    unit_images = to_unit_range(images).detach().cpu().float().clamp(0.0, 1.0)
    return torch.round(unit_images * 255.0).to(torch.uint8)


def load_model_and_datamodule(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_from_config(args.config, args.checkpoint, device)
    dataset, dataloader = load_datamodule(
        args.config,
        args.split,
        batch_size=args.batch_size,
        shuffle_override=False,
        max_samples=args.max_samples,
        subset_seed=args.subset_seed,
    )
    class_names = get_class_names(dataset)
    return model, device, dataset, dataloader, class_names


def load_inception_feature_extractor(device):
    try:
        from torchvision.models import Inception_V3_Weights, inception_v3
    except Exception as exc:
        raise RuntimeError("torchvision is required for generation-metric feature extraction.") from exc

    try:
        model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
    except Exception as exc:
        raise RuntimeError(
            "Could not load pretrained Inception v3 weights. "
            "Ensure torchvision weights are available in the runtime environment."
        ) from exc

    model.fc = nn.Identity()
    model.eval()
    model = model.to(device)
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def load_inception_classifier(device):
    try:
        from torchvision.models import Inception_V3_Weights, inception_v3
    except Exception as exc:
        raise RuntimeError("torchvision is required for Inception Score computation.") from exc

    try:
        model = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, transform_input=False)
    except Exception as exc:
        raise RuntimeError(
            "Could not load pretrained Inception v3 weights. "
            "Ensure torchvision weights are available in the runtime environment."
        ) from exc

    model.eval()
    model = model.to(device)
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def preprocess_for_inception(images, device):
    images = to_unit_range(images)
    if images.size(1) == 1:
        images = images.repeat(1, 3, 1, 1)
    if images.size(1) != 3:
        raise ValueError("Expected images with 1 or 3 channels for Inception feature extraction.")
    images = images.to(device=device, dtype=torch.float32)
    images = F.interpolate(
        images,
        size=(INCEPTION_INPUT_SIZE, INCEPTION_INPUT_SIZE),
        mode="bilinear",
        align_corners=False,
    )
    mean = torch.tensor(INCEPTION_MEAN, device=device, dtype=images.dtype).view(1, 3, 1, 1)
    std = torch.tensor(INCEPTION_STD, device=device, dtype=images.dtype).view(1, 3, 1, 1)
    return (images - mean) / std


@torch.no_grad()
def extract_features(feature_extractor, images, device, batch_size):
    features = []
    for start in range(0, images.size(0), batch_size):
        batch = preprocess_for_inception(images[start:start + batch_size], device)
        feats = feature_extractor(batch)
        if isinstance(feats, tuple):
            feats = feats[0]
        if hasattr(feats, "logits"):
            feats = feats.logits
        features.append(feats.detach().cpu().float())
    return torch.cat(features, dim=0)


@torch.no_grad()
def extract_inception_probabilities(classifier, images, device, batch_size):
    probabilities = []
    for start in range(0, images.size(0), batch_size):
        batch = preprocess_for_inception(images[start:start + batch_size], device)
        logits = classifier(batch)
        if isinstance(logits, tuple):
            logits = logits[0]
        if hasattr(logits, "logits"):
            logits = logits.logits
        probabilities.append(torch.softmax(logits, dim=1).detach().cpu().float())
    return torch.cat(probabilities, dim=0)


def covariance_matrix(features):
    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2:
        raise ValueError("Expected features with shape [N, D].")
    if features.shape[0] < 2:
        raise ValueError("At least two samples are required to estimate covariance.")
    centered = features - features.mean(axis=0, keepdims=True)
    return (centered.T @ centered) / float(features.shape[0] - 1)


def matrix_sqrt_psd(matrix):
    matrix = np.asarray(matrix, dtype=np.float64)
    matrix = 0.5 * (matrix + matrix.T)
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    eigenvalues = np.clip(eigenvalues, a_min=0.0, a_max=None)
    return (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.T


def compute_fid_from_features(fake_features, real_features, eps=FID_COV_EPS):
    fake_features = tensor_to_numpy(fake_features).astype(np.float64, copy=False)
    real_features = tensor_to_numpy(real_features).astype(np.float64, copy=False)
    if fake_features.shape[0] < MIN_FID_SAMPLES or real_features.shape[0] < MIN_FID_SAMPLES:
        raise ValueError("Need at least two generated and two real features to compute FID.")

    mu_fake = fake_features.mean(axis=0)
    mu_real = real_features.mean(axis=0)
    cov_fake = covariance_matrix(fake_features) + float(eps) * np.eye(fake_features.shape[1], dtype=np.float64)
    cov_real = covariance_matrix(real_features) + float(eps) * np.eye(real_features.shape[1], dtype=np.float64)
    sqrt_cov_fake = matrix_sqrt_psd(cov_fake)
    middle = sqrt_cov_fake @ cov_real @ sqrt_cov_fake
    middle = 0.5 * (middle + middle.T)
    cov_sqrt = matrix_sqrt_psd(middle)

    diff = mu_fake - mu_real
    fid = diff.dot(diff) + np.trace(cov_fake) + np.trace(cov_real) - 2.0 * np.trace(cov_sqrt)
    return float(max(fid, 0.0))


def polynomial_kernel(x, y):
    dim = x.shape[1]
    return ((x @ y.T) / float(dim) + 1.0) ** 3


def compute_kid_from_features(fake_features, real_features, subset_size, num_subsets, seed):
    fake_features = tensor_to_numpy(fake_features).astype(np.float64, copy=False)
    real_features = tensor_to_numpy(real_features).astype(np.float64, copy=False)
    if fake_features.shape[0] < 2 or real_features.shape[0] < 2:
        raise ValueError("Need at least two generated and two real features to compute KID.")

    subset_size = min(int(subset_size), fake_features.shape[0], real_features.shape[0])
    if subset_size < 2:
        raise ValueError("KID subset_size must be at least two after clipping to available samples.")

    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(int(num_subsets)):
        fake_indices = rng.choice(fake_features.shape[0], size=subset_size, replace=False)
        real_indices = rng.choice(real_features.shape[0], size=subset_size, replace=False)
        fake_subset = fake_features[fake_indices]
        real_subset = real_features[real_indices]

        k_xx = polynomial_kernel(fake_subset, fake_subset)
        k_yy = polynomial_kernel(real_subset, real_subset)
        k_xy = polynomial_kernel(fake_subset, real_subset)

        m = subset_size
        kid = (
            (k_xx.sum() - np.trace(k_xx)) / float(m * (m - 1))
            + (k_yy.sum() - np.trace(k_yy)) / float(m * (m - 1))
            - 2.0 * k_xy.mean()
        )
        scores.append(float(kid))

    return float(np.mean(scores)), float(np.std(scores))


def subsample_features(features, max_samples, seed):
    features = tensor_to_numpy(features)
    if features.shape[0] <= int(max_samples):
        return features
    rng = np.random.default_rng(seed)
    indices = rng.choice(features.shape[0], size=int(max_samples), replace=False)
    return features[indices]


def compute_manifold_radii(features, k):
    try:
        from sklearn.neighbors import NearestNeighbors
    except Exception as exc:
        raise RuntimeError("scikit-learn is required for precision/recall computation.") from exc

    features = np.asarray(features, dtype=np.float32)
    if features.shape[0] <= 1:
        raise ValueError("Need at least two samples to compute manifold radii.")
    n_neighbors = min(int(k) + 1, features.shape[0])
    nn_model = NearestNeighbors(metric="euclidean", n_neighbors=n_neighbors, n_jobs=-1)
    nn_model.fit(features)
    distances, _ = nn_model.kneighbors(features, return_distance=True)
    return distances[:, -1].astype(np.float32, copy=False)


def compute_manifold_membership(query_features, ref_features, ref_radii, device, batch_size):
    query_features = torch.as_tensor(query_features, dtype=torch.float32, device=device)
    ref_features = torch.as_tensor(ref_features, dtype=torch.float32, device=device)
    ref_radii_sq = torch.as_tensor(ref_radii ** 2, dtype=torch.float32, device=device)
    ref_norm = (ref_features * ref_features).sum(dim=1)

    memberships = []
    for start in range(0, query_features.size(0), batch_size):
        batch = query_features[start:start + batch_size]
        batch_norm = (batch * batch).sum(dim=1, keepdim=True)
        distance_sq = batch_norm + ref_norm.unsqueeze(0) - 2.0 * (batch @ ref_features.t())
        distance_sq = distance_sq.clamp_min(0.0)
        memberships.append((distance_sq <= ref_radii_sq.unsqueeze(0)).any(dim=1).float().cpu())
    return float(torch.cat(memberships, dim=0).mean().item())


def compute_precision_recall_from_features(fake_features, real_features, seed, device):
    fake_features = subsample_features(fake_features, PRECISION_RECALL_MAX_SAMPLES, seed)
    real_features = subsample_features(real_features, PRECISION_RECALL_MAX_SAMPLES, seed + 1)
    if fake_features.shape[0] < 2 or real_features.shape[0] < 2:
        raise ValueError("Need at least two generated and two real features to compute precision/recall.")

    real_radii = compute_manifold_radii(real_features, PRECISION_RECALL_K)
    fake_radii = compute_manifold_radii(fake_features, PRECISION_RECALL_K)
    precision = compute_manifold_membership(
        fake_features,
        real_features,
        real_radii,
        device=device,
        batch_size=PRECISION_RECALL_MEMBERSHIP_BATCH,
    )
    recall = compute_manifold_membership(
        real_features,
        fake_features,
        fake_radii,
        device=device,
        batch_size=PRECISION_RECALL_MEMBERSHIP_BATCH,
    )
    return precision, recall


def compute_inception_score_from_probabilities(probabilities, num_splits=INCEPTION_SCORE_NUM_SPLITS):
    probabilities = tensor_to_numpy(probabilities).astype(np.float64, copy=False)
    if probabilities.ndim != 2 or probabilities.shape[0] < 2:
        raise ValueError("Need at least two generated probability vectors to compute Inception Score.")

    probabilities = np.clip(probabilities, a_min=1e-16, a_max=1.0)
    split_count = max(1, min(int(num_splits), int(probabilities.shape[0])))
    split_scores = []
    for split in np.array_split(probabilities, split_count, axis=0):
        marginal = split.mean(axis=0, keepdims=True)
        kl = split * (np.log(split) - np.log(np.clip(marginal, a_min=1e-16, a_max=1.0)))
        split_scores.append(float(np.exp(np.sum(kl, axis=1).mean())))
    return float(np.mean(split_scores)), float(np.std(split_scores))


def choose_ms_ssim_settings(images):
    min_side = int(min(images.size(-2), images.size(-1)))
    if min_side >= 160:
        return 11, (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)
    if min_side >= 96:
        return 9, (0.0448, 0.2856, 0.3001, 0.2363)
    if min_side >= 48:
        return 7, (0.0448, 0.2856, 0.3001)
    return 5, (0.0448, 0.2856)


def sample_pair_indices(num_items, num_pairs, seed):
    if num_items < 2:
        raise ValueError("Need at least two generated images to sample diversity pairs.")
    all_pairs = np.asarray(list(itertools.combinations(range(int(num_items)), 2)), dtype=np.int64)
    num_pairs = min(int(num_pairs), int(all_pairs.shape[0]))
    rng = np.random.default_rng(seed)
    if num_pairs == int(all_pairs.shape[0]):
        return torch.from_numpy(all_pairs)
    selected = rng.choice(all_pairs.shape[0], size=num_pairs, replace=False)
    return torch.from_numpy(all_pairs[selected])


def build_diversity_subset_plan(num_generated, seed):
    subset_size = min(int(num_generated), int(LPIPS_MS_SSIM_SUBSET_SIZE))
    rng = np.random.default_rng(seed + 17)
    subset_indices = rng.choice(int(num_generated), size=subset_size, replace=False)
    subset_indices = torch.from_numpy(subset_indices.astype(np.int64, copy=False))
    pair_indices = sample_pair_indices(subset_size, LPIPS_MS_SSIM_NUM_PAIRS, seed + 29)
    return subset_indices, pair_indices


def get_subset_metadata_from_dataset(dataset):
    subset_metadata = getattr(dataset, "subset_metadata", None)
    if subset_metadata is None:
        return None, None
    subset_indices = getattr(dataset, "subset_indices", None)
    if subset_indices is None:
        raise ValueError("Subset dataset is missing subset_indices.")
    return dict(subset_metadata), subset_indices.detach().cpu().long()


def add_subset_metadata_to_header(header, concept_cache):
    subset_metadata = concept_cache.get("subset_metadata")
    if subset_metadata is not None:
        header["subset_metadata"] = dict(subset_metadata)
    return header


def write_subset_artifacts(output_dir, split_name, concept_cache):
    subset_metadata = concept_cache.get("subset_metadata")
    if subset_metadata is None:
        return None

    subset_indices_path = get_artifact_path(output_dir, "tensors", f"{split_name}_subset_indices.pt")
    torch.save(
        {
            "subset_metadata": dict(subset_metadata),
            "subset_indices": concept_cache["subset_indices"].detach().cpu().long(),
        },
        subset_indices_path,
    )
    metadata_path = get_artifact_path(output_dir, "summaries", f"{split_name}_subset_selection.json")
    write_json(
        metadata_path,
        {
            **dict(subset_metadata),
            "subset_indices_path": str(subset_indices_path),
        },
    )
    return subset_indices_path


def cache_concept_predictions(
    model,
    dataloader,
    device,
    output_dir,
    split_name,
    cache_path=None,
    subset_metadata=None,
    subset_indices=None,
):
    cache_path = (
        Path(cache_path)
        if cache_path is not None
        else get_default_code_cache_path(output_dir, split_name)
    )
    concept_cache, cache_path = load_or_build_concept_prediction_cache(
        model,
        dataloader,
        cache_path=cache_path,
        split_name=split_name,
        max_batches=None,
        force_recompute=False,
        device=device,
        subset_metadata=subset_metadata,
        subset_indices=subset_indices,
    )
    return concept_cache, cache_path


def write_generated_metadata_csv(output_dir, generated_bank):
    csv_path = get_artifact_path(output_dir, "csv", "generated_bank_metadata.csv")
    fieldnames = [
        "generated_index",
        "source_cache_index",
        "source_dataset_index",
        "source_label",
        "source_dominant_cluster",
        "source_dominant_group",
        "source_dominant_concept",
        "posterior_mean_dominant_cluster",
        "posterior_mean_dominant_group",
        "posterior_mean_dominant_concept",
    ]
    rows = []
    num_rows = int(generated_bank["features"].size(0))
    for idx in range(num_rows):
        rows.append(
            {
                "generated_index": idx,
                "source_cache_index": int(generated_bank["source_cache_indices"][idx].item()),
                "source_dataset_index": int(generated_bank["source_dataset_indices"][idx].item()),
                "source_label": int(generated_bank["source_labels"][idx].item()),
                "source_dominant_cluster": int(generated_bank["source_dominant_cluster"][idx].item()),
                "source_dominant_group": int(generated_bank["source_dominant_group"][idx].item()),
                "source_dominant_concept": int(generated_bank["source_dominant_concept"][idx].item()),
                "posterior_mean_dominant_cluster": int(generated_bank["posterior_mean_dominant_cluster"][idx].item()),
                "posterior_mean_dominant_group": int(generated_bank["posterior_mean_dominant_group"][idx].item()),
                "posterior_mean_dominant_concept": int(generated_bank["posterior_mean_dominant_concept"][idx].item()),
            }
        )
    write_csv(csv_path, rows, fieldnames)
    return csv_path


@torch.no_grad()
def generate_from_cached_predictions(
    model,
    concept_cache,
    feature_extractor,
    device,
    output_dir,
    checkpoint,
    config,
    batch_size,
    seed,
    clip_model=None,
    clip_processor=None,
    clip_model_name=None,
    clip_batch_size=None,
    export_generated_images_tensor=False,
    generated_image_tensor_max_bytes=DEFAULT_GENERATED_IMAGE_TENSOR_MAX_BYTES,
    use_ddim=False,
    num_ddim_steps=50,
    ddim_eta=0.0,
):
    num_generated = int(concept_cache["num_samples"])
    if num_generated < 2:
        raise ValueError(
            "Need at least two cached concept predictions to compute the generation metrics."
        )

    generated_bank_path = get_artifact_path(output_dir, "tensors", "generated_bank.pt")
    diversity_subset_indices, diversity_pair_indices = build_diversity_subset_plan(num_generated, seed)
    expected_header = add_subset_metadata_to_header(
        {
            "checkpoint": str(checkpoint),
            "config": str(config),
            "num_gen": int(num_generated),
            "batch_size": int(batch_size),
            "inception_batch_size": int(batch_size),
            "clip_model_name": str(clip_model_name) if clip_model is not None else None,
            "clip_batch_size": int(clip_batch_size) if clip_model is not None else None,
            "split": str(concept_cache["split_name"]),
            "generation_code_source": "posterior_mean_from_group_logits",
            "has_inception_probabilities": True,
            "seed": int(seed),
            "sampler": "ddim" if use_ddim else "ddpm",
            "num_ddim_steps": int(num_ddim_steps) if use_ddim else None,
            "ddim_eta": float(ddim_eta) if use_ddim else None,
            "code_cache_num_samples": int(concept_cache["num_samples"]),
            "diversity_subset_size": int(diversity_subset_indices.numel()),
            "diversity_pair_count": int(diversity_pair_indices.size(0)),
        },
        concept_cache,
    )
    clip_cache_path = None
    clip_expected_header = None
    if clip_model is not None:
        if clip_processor is None or clip_model_name is None or clip_batch_size is None:
            raise ValueError("CLIP caching requires clip_processor, clip_model_name, and clip_batch_size.")
        clip_cache_path = get_clip_feature_cache_path(output_dir, "generated_bank", clip_model_name)
        clip_expected_header = add_subset_metadata_to_header(
            {
                "space_name": "generated",
                "clip_model_name": str(clip_model_name),
                "checkpoint": str(checkpoint),
                "config": str(config),
                "num_samples": int(num_generated),
                "batch_size": int(clip_batch_size),
            },
            concept_cache,
        )
    generated_image_tensor_path = None
    generated_image_tensor_expected_header = None
    if export_generated_images_tensor:
        generated_image_tensor_path = get_generated_image_tensor_path(output_dir)
        generated_image_tensor_expected_header = add_subset_metadata_to_header(
            {
                "checkpoint": str(checkpoint),
                "config": str(config),
                "num_gen": int(num_generated),
                "split": str(concept_cache["split_name"]),
                "generation_code_source": "posterior_mean_from_group_logits",
                "seed": int(seed),
                "storage_dtype": "torch.uint8",
            },
            concept_cache,
        )

    if FEATURE_CACHE_ENABLED and generated_bank_path.exists():
        generated_bank = torch.load(generated_bank_path, map_location="cpu")
        if cache_header_matches(generated_bank, expected_header):
            clip_cache_ready = (
                clip_expected_header is None
                or load_cached_clip_feature_payload(clip_cache_path, clip_expected_header) is not None
            )
            generated_image_tensor_saved = False
            generated_image_tensor_shape = None
            generated_image_tensor_dtype = None
            generated_image_tensor_skip_reason = None
            generated_image_tensor_ready = True

            if generated_image_tensor_expected_header is not None:
                cached_image_payload = load_cached_generated_image_tensor_payload(
                    generated_image_tensor_path,
                    generated_image_tensor_expected_header,
                )
                if cached_image_payload is not None:
                    generated_image_tensor_saved = True
                    generated_image_tensor_shape = list(cached_image_payload.get("shape", []))
                    generated_image_tensor_dtype = str(
                        cached_image_payload.get("storage_dtype", "torch.uint8")
                    )
                elif generated_bank.get("images") is not None:
                    quantized_images = quantize_images_to_uint8(generated_bank["images"])
                    save_generated_image_tensor_payload(
                        generated_image_tensor_path,
                        generated_image_tensor_expected_header,
                        quantized_images,
                    )
                    generated_image_tensor_saved = True
                    generated_image_tensor_shape = [int(dim) for dim in quantized_images.shape]
                    generated_image_tensor_dtype = str(quantized_images.dtype)
                else:
                    generated_image_tensor_ready = False

            if clip_cache_ready and generated_image_tensor_ready:
                generated_bank["generated_images_tensor_path"] = (
                    str(generated_image_tensor_path) if generated_image_tensor_saved else None
                )
                generated_bank["generated_images_tensor_saved"] = bool(generated_image_tensor_saved)
                generated_bank["generated_images_tensor_shape"] = generated_image_tensor_shape
                generated_bank["generated_images_tensor_dtype"] = generated_image_tensor_dtype
                generated_bank["generated_images_tensor_skip_reason"] = generated_image_tensor_skip_reason
                write_generated_metadata_csv(output_dir, generated_bank)
                return generated_bank, generated_bank_path

    source_cache_indices = torch.arange(num_generated, dtype=torch.long)
    subset_lookup = {
        int(global_idx.item()): subset_pos
        for subset_pos, global_idx in enumerate(diversity_subset_indices)
    }
    diversity_images = None
    feature_batches = []
    posterior_mean_code_batches = []
    source_group_logit_batches = []
    posterior_mean_dominant_cluster_batches = []
    posterior_mean_dominant_group_batches = []
    posterior_mean_dominant_concept_batches = []
    inception_probability_batches = []
    source_dataset_index_batches = []
    source_label_batches = []
    source_dominant_cluster_batches = []
    source_dominant_group_batches = []
    source_dominant_concept_batches = []
    clip_feature_batches = [] if clip_model is not None else None
    generated_images = None
    should_cache_generated_images = None
    generated_images_uint8 = None
    should_export_generated_images_tensor = None
    generated_images_tensor_saved = False
    generated_images_tensor_skip_reason = None
    inception_classifier = load_inception_classifier(device)
    cached_posterior_mean = get_code_cache_posterior_mean(concept_cache)

    for start in tqdm(range(0, num_generated, batch_size), desc="Generating shared image bank", leave=False):
        end = min(start + int(batch_size), int(num_generated))
        batch_source_indices = source_cache_indices[start:end]
        posterior_mean_codes = cached_posterior_mean[batch_source_indices].to(device)
        concept_cond = build_generation_conditioning(model, posterior_mean_codes)
        batch_images = generate_from_concept_code(
            model,
            posterior_mean_codes,
            num_samples=None,
            batch_size=batch_size,
            concept_cond=concept_cond,
            use_ddim=use_ddim,
            num_ddim_steps=num_ddim_steps,
            ddim_eta=ddim_eta,
        )
        batch_features = extract_features(
            feature_extractor,
            batch_images,
            device,
            batch_size=batch_size,
        )
        batch_inception_probabilities = extract_inception_probabilities(
            inception_classifier,
            batch_images,
            device,
            batch_size=batch_size,
        )
        if should_cache_generated_images is None:
            estimated_bytes = int(num_generated) * int(batch_images[0].numel()) * 4
            should_cache_generated_images = estimated_bytes <= int(MAX_GENERATED_IMAGE_CACHE_BYTES)
            if should_cache_generated_images:
                generated_images = torch.empty(
                    (num_generated, *batch_images.shape[1:]),
                    dtype=torch.float32,
                )
        if should_export_generated_images_tensor is None and export_generated_images_tensor:
            estimated_bytes = int(num_generated) * int(batch_images[0].numel())
            should_export_generated_images_tensor = estimated_bytes <= int(generated_image_tensor_max_bytes)
            if should_export_generated_images_tensor:
                generated_images_uint8 = torch.empty(
                    (num_generated, *batch_images.shape[1:]),
                    dtype=torch.uint8,
                )
            else:
                generated_images_tensor_skip_reason = (
                    "estimated_bytes_exceeded_limit:"
                    f"{estimated_bytes}>{int(generated_image_tensor_max_bytes)}"
                )
        if generated_images is not None:
            generated_images[start:end] = batch_images.detach().cpu()
        if generated_images_uint8 is not None:
            generated_images_uint8[start:end] = quantize_images_to_uint8(batch_images)
        posterior_mean_dominant = compute_dominant_cluster_metadata(posterior_mean_codes.detach().cpu())
        if clip_feature_batches is not None:
            clip_feature_batches.append(
                encode_images_with_clip(
                    clip_model,
                    clip_processor,
                    batch_images,
                    device,
                    batch_size=clip_batch_size,
                ).detach().cpu().float()
            )

        feature_batches.append(batch_features)
        inception_probability_batches.append(batch_inception_probabilities)
        posterior_mean_code_batches.append(posterior_mean_codes.detach().cpu())
        source_group_logit_batches.append(concept_cache["group_logits"][batch_source_indices].detach().cpu())
        posterior_mean_dominant_cluster_batches.append(posterior_mean_dominant["dominant_cluster"])
        posterior_mean_dominant_group_batches.append(posterior_mean_dominant["dominant_group"])
        posterior_mean_dominant_concept_batches.append(posterior_mean_dominant["dominant_concept"])
        source_dataset_index_batches.append(concept_cache["dataset_indices"][batch_source_indices].detach().cpu())
        source_label_batches.append(concept_cache["labels"][batch_source_indices].detach().cpu())
        source_dominant_cluster_batches.append(
            concept_cache["dominant_cluster"][batch_source_indices].detach().cpu()
        )
        source_dominant_group_batches.append(
            concept_cache["dominant_group"][batch_source_indices].detach().cpu()
        )
        source_dominant_concept_batches.append(
            concept_cache["dominant_concept"][batch_source_indices].detach().cpu()
        )

        for local_idx, global_idx in enumerate(range(start, end)):
            subset_pos = subset_lookup.get(int(global_idx))
            if subset_pos is None:
                continue
            if diversity_images is None:
                diversity_images = torch.empty(
                    (diversity_subset_indices.numel(), *batch_images.shape[1:]),
                    dtype=torch.float32,
                )
            diversity_images[subset_pos] = batch_images[local_idx].detach().cpu()

    if diversity_images is None or diversity_images.size(0) != diversity_subset_indices.numel():
        raise RuntimeError("Failed to cache the generated diversity subset needed for LPIPS/MS-SSIM.")

    if generated_images_uint8 is not None and generated_image_tensor_path is not None:
        save_generated_image_tensor_payload(
            generated_image_tensor_path,
            generated_image_tensor_expected_header,
            generated_images_uint8,
        )
        generated_images_tensor_saved = True

    generated_bank = {
        "cache_header": expected_header,
        "features": torch.cat(feature_batches, dim=0),
        "inception_probabilities": torch.cat(inception_probability_batches, dim=0),
        "posterior_mean_codes": torch.cat(posterior_mean_code_batches, dim=0),
        "source_group_logits": torch.cat(source_group_logit_batches, dim=0),
        "source_cache_indices": source_cache_indices.detach().cpu(),
        "source_dataset_indices": torch.cat(source_dataset_index_batches, dim=0),
        "source_labels": torch.cat(source_label_batches, dim=0),
        "source_dominant_cluster": torch.cat(source_dominant_cluster_batches, dim=0),
        "source_dominant_group": torch.cat(source_dominant_group_batches, dim=0),
        "source_dominant_concept": torch.cat(source_dominant_concept_batches, dim=0),
        "posterior_mean_dominant_cluster": torch.cat(posterior_mean_dominant_cluster_batches, dim=0),
        "posterior_mean_dominant_group": torch.cat(posterior_mean_dominant_group_batches, dim=0),
        "posterior_mean_dominant_concept": torch.cat(posterior_mean_dominant_concept_batches, dim=0),
        "diversity_subset_indices": diversity_subset_indices.detach().cpu(),
        "diversity_pair_indices": diversity_pair_indices.detach().cpu(),
        "diversity_images": diversity_images,
        "images": generated_images,
        "generated_images_tensor_path": (
            str(generated_image_tensor_path) if generated_images_tensor_saved else None
        ),
        "generated_images_tensor_saved": bool(generated_images_tensor_saved),
        "generated_images_tensor_shape": (
            [int(dim) for dim in generated_images_uint8.shape] if generated_images_tensor_saved else None
        ),
        "generated_images_tensor_dtype": (
            str(generated_images_uint8.dtype) if generated_images_tensor_saved else None
        ),
        "generated_images_tensor_skip_reason": generated_images_tensor_skip_reason,
    }
    if FEATURE_CACHE_ENABLED:
        torch.save(generated_bank, generated_bank_path)
        if clip_feature_batches is not None:
            save_clip_feature_payload(
                clip_cache_path,
                clip_expected_header,
                torch.cat(clip_feature_batches, dim=0),
            )
    write_generated_metadata_csv(output_dir, generated_bank)
    return generated_bank, generated_bank_path


@torch.no_grad()
def collect_real_features_and_metadata(
    split_name,
    model,
    dataloader,
    feature_extractor,
    device,
    output_dir,
    checkpoint,
    config,
    batch_size,
    feature_batch_size,
    concept_cache=None,
    clip_model=None,
    clip_processor=None,
    clip_model_name=None,
    clip_batch_size=None,
):
    cache_path = get_artifact_path(output_dir, "tensors", f"real_{split_name}_bank.pt")
    expected_header = {
        "checkpoint": str(checkpoint),
        "config": str(config),
        "split_name": str(split_name),
        "batch_size": int(batch_size),
        "feature_batch_size": int(feature_batch_size),
        "clip_model_name": str(clip_model_name) if clip_model is not None else None,
        "clip_batch_size": int(clip_batch_size) if clip_model is not None else None,
        "num_samples": int(concept_cache["num_samples"]) if concept_cache is not None else None,
    }
    if concept_cache is not None:
        expected_header = add_subset_metadata_to_header(expected_header, concept_cache)
    clip_cache_path = None
    clip_expected_header = None
    if clip_model is not None:
        if clip_processor is None or clip_model_name is None or clip_batch_size is None:
            raise ValueError("CLIP caching requires clip_processor, clip_model_name, and clip_batch_size.")
        clip_cache_path = get_clip_feature_cache_path(output_dir, f"real_{split_name}_bank", clip_model_name)
        clip_expected_header = {
            "space_name": f"real_{split_name}",
            "clip_model_name": str(clip_model_name),
            "config": str(config),
            "num_samples": int(concept_cache["num_samples"]) if concept_cache is not None else None,
            "batch_size": int(clip_batch_size),
        }
        if concept_cache is not None:
            clip_expected_header = add_subset_metadata_to_header(clip_expected_header, concept_cache)

    if FEATURE_CACHE_ENABLED and cache_path.exists():
        real_bank = torch.load(cache_path, map_location="cpu")
        if cache_header_matches(real_bank, expected_header):
            if clip_expected_header is None or load_cached_clip_feature_payload(clip_cache_path, clip_expected_header) is not None:
                return real_bank, cache_path

    feature_batches = []
    label_batches = []
    dataset_index_batches = []
    dominant_cluster_batches = []
    dominant_group_batches = []
    dominant_concept_batches = []
    clip_feature_batches = [] if clip_model is not None else None
    sample_offset = 0
    concept_offset = 0

    for batch in tqdm(dataloader, desc=f"Collecting {split_name} real features", leave=False):
        images, labels = extract_images_and_labels(batch)
        batch_size_actual = int(images.size(0))
        feature_batches.append(
            extract_features(
                feature_extractor,
                images,
                device,
                batch_size=feature_batch_size,
            )
        )
        if clip_feature_batches is not None:
            clip_feature_batches.append(
                encode_images_with_clip(
                    clip_model,
                    clip_processor,
                    images,
                    device,
                    batch_size=clip_batch_size,
                ).detach().cpu().float()
            )
        dataset_indices = resolve_batch_dataset_indices(batch, batch_size_actual, sample_offset)

        if concept_cache is None:
            group_probs, _ = infer_soft_codes_and_group_logits(model, images, device)
            dominant = compute_dominant_cluster_metadata(group_probs)
            label_batches.append(labels.detach().cpu().long().view(-1))
            dataset_index_batches.append(dataset_indices.detach().cpu().long().view(-1))
            dominant_cluster_batches.append(dominant["dominant_cluster"].detach().cpu())
            dominant_group_batches.append(dominant["dominant_group"].detach().cpu())
            dominant_concept_batches.append(dominant["dominant_concept"].detach().cpu())
        else:
            current_slice = slice(concept_offset, concept_offset + batch_size_actual)
            cached_indices = concept_cache["dataset_indices"][current_slice].detach().cpu().long().view(-1)
            if cached_indices.numel() == dataset_indices.numel() and not torch.equal(cached_indices, dataset_indices.long().view(-1)):
                raise RuntimeError(
                    f"{split_name} dataloader order changed while reusing the cached concept predictions."
                )
            label_batches.append(concept_cache["labels"][current_slice].detach().cpu().long().view(-1))
            dataset_index_batches.append(cached_indices)
            dominant_cluster_batches.append(concept_cache["dominant_cluster"][current_slice].detach().cpu())
            dominant_group_batches.append(concept_cache["dominant_group"][current_slice].detach().cpu())
            dominant_concept_batches.append(concept_cache["dominant_concept"][current_slice].detach().cpu())
            concept_offset += batch_size_actual

        sample_offset += batch_size_actual

    real_bank = {
        "cache_header": expected_header,
        "features": torch.cat(feature_batches, dim=0),
        "labels": torch.cat(label_batches, dim=0),
        "dataset_indices": torch.cat(dataset_index_batches, dim=0),
        "dominant_cluster": torch.cat(dominant_cluster_batches, dim=0),
        "dominant_group": torch.cat(dominant_group_batches, dim=0),
        "dominant_concept": torch.cat(dominant_concept_batches, dim=0),
    }
    if FEATURE_CACHE_ENABLED:
        torch.save(real_bank, cache_path)
        if clip_feature_batches is not None:
            save_clip_feature_payload(
                clip_cache_path,
                clip_expected_header,
                torch.cat(clip_feature_batches, dim=0),
            )
    return real_bank, cache_path


def compute_feature_diversity(all_features, subset_features, pair_indices):
    diffs = subset_features[pair_indices[:, 0]] - subset_features[pair_indices[:, 1]]
    distances = torch.linalg.norm(diffs, dim=1)
    return {
        "feature_avg_pairwise_distance": float(distances.mean().item()),
        "feature_mean_variance": float(all_features.var(dim=0, unbiased=False).mean().item()),
    }


def compute_lpips_diversity(lpips_metric, images, pair_indices, device):
    scores = compute_lpips_batch(
        lpips_metric,
        to_lpips_range(images[pair_indices[:, 0]]).to(device),
        to_lpips_range(images[pair_indices[:, 1]]).to(device),
        batch_size=LPIPS_MS_SSIM_BATCH_SIZE,
    ).detach().cpu()
    return {
        "lpips_mean": float(scores.mean().item()),
        "lpips_std": float(scores.std(unbiased=False).item()),
    }


def compute_ms_ssim_diversity(images, pair_indices, device):
    kernel_size, betas = choose_ms_ssim_settings(images)
    ms_ssim_metric = load_ms_ssim_metric(
        device,
        data_range=1.0,
        kernel_size=kernel_size,
        betas=betas,
    )
    scores = compute_ms_ssim_batch(
        ms_ssim_metric,
        images[pair_indices[:, 0]].to(device),
        images[pair_indices[:, 1]].to(device),
        batch_size=LPIPS_MS_SSIM_BATCH_SIZE,
    ).detach().cpu()
    return {
        "ms_ssim_mean": float(scores.mean().item()),
        "ms_ssim_std": float(scores.std(unbiased=False).item()),
    }


def compute_global_metrics(generated_bank, real_bank, device):
    generated_features = generated_bank["features"].float()
    generated_probabilities = generated_bank["inception_probabilities"].float()
    real_features = real_bank["features"].float()
    pair_indices = generated_bank["diversity_pair_indices"].long()
    subset_indices = generated_bank["diversity_subset_indices"].long()
    subset_features = generated_features[subset_indices]
    diversity_images = generated_bank["diversity_images"].float()

    metrics = {
        "fid": compute_fid_from_features(generated_features, real_features),
    }
    kid_mean, kid_std = compute_kid_from_features(
        generated_features,
        real_features,
        subset_size=KID_SUBSET_SIZE,
        num_subsets=KID_NUM_SUBSETS,
        seed=generated_bank["cache_header"]["seed"] + 101,
    )
    metrics.update(
        {
            "kid_mean": kid_mean,
            "kid_std": kid_std,
        }
    )

    precision, recall = compute_precision_recall_from_features(
        generated_features,
        real_features,
        seed=generated_bank["cache_header"]["seed"] + 201,
        device=device,
    )
    metrics.update(
        {
            "precision": precision,
            "recall": recall,
        }
    )
    is_mean, is_std = compute_inception_score_from_probabilities(generated_probabilities)
    metrics.update(
        {
            "is_mean": is_mean,
            "is_std": is_std,
        }
    )

    metrics.update(compute_feature_diversity(generated_features, subset_features, pair_indices))
    lpips_metric = load_lpips_metric(device)
    metrics.update(compute_lpips_diversity(lpips_metric, diversity_images, pair_indices, device))
    metrics.update(compute_ms_ssim_diversity(diversity_images, pair_indices, device))
    return metrics


def compute_label_grouped_fid(generated_bank, real_bank, label_ids, class_names):
    generated_features = generated_bank["features"].float()
    generated_labels = generated_bank["source_labels"].long()
    real_features = real_bank["features"].float()
    real_labels = real_bank["labels"].long()
    name_map = {
        int(label_id): (class_names[int(label_id)] if class_names is not None and int(label_id) < len(class_names) else str(label_id))
        for label_id in label_ids
    }

    group_rows = []
    for label_id in label_ids:
        gen_mask = generated_labels == int(label_id)
        real_mask = real_labels == int(label_id)
        num_generated = int(gen_mask.sum().item())
        num_real = int(real_mask.sum().item())
        row = {
            "label": int(label_id),
            "class_name": name_map[int(label_id)],
            "num_generated": num_generated,
            "num_real": num_real,
            "fid": None,
            "status": "ok",
            "reason": None,
        }
        if num_generated < MIN_FID_SAMPLES or num_real < MIN_FID_SAMPLES:
            row["status"] = "skipped"
            row["reason"] = (
                f"insufficient samples: generated={num_generated}, real={num_real}, minimum={MIN_FID_SAMPLES}"
            )
        else:
            row["fid"] = compute_fid_from_features(generated_features[gen_mask], real_features[real_mask])
        group_rows.append(row)

    payload = {
        "per_label": {str(row["label"]): row for row in group_rows},
        "mean_fid": float(np.mean([row["fid"] for row in group_rows if row["fid"] is not None]))
        if any(row["fid"] is not None for row in group_rows)
        else None,
        "num_valid_labels": int(sum(row["fid"] is not None for row in group_rows)),
        "num_skipped_labels": int(sum(row["fid"] is None for row in group_rows)),
    }
    return payload


def compute_label_grouped_precision_recall(generated_bank, real_bank, label_ids, class_names, seed, device):
    generated_features = generated_bank["features"].float()
    generated_labels = generated_bank["source_labels"].long()
    real_features = real_bank["features"].float()
    real_labels = real_bank["labels"].long()
    name_map = {
        int(label_id): (class_names[int(label_id)] if class_names is not None and int(label_id) < len(class_names) else str(label_id))
        for label_id in label_ids
    }

    group_rows = []
    for row_index, label_id in enumerate(label_ids):
        gen_mask = generated_labels == int(label_id)
        real_mask = real_labels == int(label_id)
        num_generated = int(gen_mask.sum().item())
        num_real = int(real_mask.sum().item())
        row = {
            "label": int(label_id),
            "class_name": name_map[int(label_id)],
            "num_generated": num_generated,
            "num_real": num_real,
            "precision": None,
            "recall": None,
            "status": "ok",
            "reason": None,
        }
        if num_generated < 2 or num_real < 2:
            row["status"] = "skipped"
            row["reason"] = f"insufficient samples: generated={num_generated}, real={num_real}, minimum=2"
        else:
            precision, recall = compute_precision_recall_from_features(
                generated_features[gen_mask],
                real_features[real_mask],
                seed=seed + row_index,
                device=device,
            )
            row["precision"] = precision
            row["recall"] = recall
        group_rows.append(row)

    valid_rows = [row for row in group_rows if row["precision"] is not None and row["recall"] is not None]
    payload = {
        "per_label": {str(row["label"]): row for row in group_rows},
        "mean_precision": float(np.mean([row["precision"] for row in valid_rows])) if valid_rows else None,
        "mean_recall": float(np.mean([row["recall"] for row in valid_rows])) if valid_rows else None,
        "num_valid_labels": int(len(valid_rows)),
        "num_skipped_labels": int(len(group_rows) - len(valid_rows)),
    }
    return payload


def compute_cluster_grouped_fid(generated_bank, real_bank, cluster_ids):
    generated_features = generated_bank["features"].float()
    generated_clusters = generated_bank["source_dominant_cluster"].long()
    real_features = real_bank["features"].float()
    real_clusters = real_bank["dominant_cluster"].long()

    cluster_rows = []
    for cluster_id in cluster_ids:
        gen_mask = generated_clusters == int(cluster_id)
        real_mask = real_clusters == int(cluster_id)
        num_generated = int(gen_mask.sum().item())
        num_real = int(real_mask.sum().item())
        row = {
            "cluster": int(cluster_id),
            "num_generated": num_generated,
            "num_real": num_real,
            "fid": None,
            "status": "ok",
            "reason": None,
        }
        if num_generated < MIN_FID_SAMPLES or num_real < MIN_FID_SAMPLES:
            row["status"] = "skipped"
            row["reason"] = (
                f"insufficient samples: generated={num_generated}, real={num_real}, minimum={MIN_FID_SAMPLES}"
            )
        else:
            row["fid"] = compute_fid_from_features(generated_features[gen_mask], real_features[real_mask])
        cluster_rows.append(row)

    payload = {
        "per_cluster": {str(row["cluster"]): row for row in cluster_rows},
        "mean_fid": float(np.mean([row["fid"] for row in cluster_rows if row["fid"] is not None]))
        if any(row["fid"] is not None for row in cluster_rows)
        else None,
        "num_valid_clusters": int(sum(row["fid"] is not None for row in cluster_rows)),
        "num_skipped_clusters": int(sum(row["fid"] is None for row in cluster_rows)),
    }
    return payload


def compute_cluster_to_class_fid_matrix(generated_bank, real_bank, cluster_ids, label_ids, class_names):
    generated_features = generated_bank["features"].float()
    generated_clusters = generated_bank["source_dominant_cluster"].long()
    real_features = real_bank["features"].float()
    real_labels = real_bank["labels"].long()

    matrix = np.full((len(cluster_ids), len(label_ids)), np.nan, dtype=np.float64)
    generated_counts = []
    real_counts = []
    for cluster_id in cluster_ids:
        generated_counts.append(int((generated_clusters == int(cluster_id)).sum().item()))
    for label_id in label_ids:
        real_counts.append(int((real_labels == int(label_id)).sum().item()))

    for row_idx, cluster_id in enumerate(cluster_ids):
        gen_mask = generated_clusters == int(cluster_id)
        num_generated = int(gen_mask.sum().item())
        if num_generated < MIN_FID_SAMPLES:
            continue
        cluster_features = generated_features[gen_mask]
        for col_idx, label_id in enumerate(label_ids):
            real_mask = real_labels == int(label_id)
            num_real = int(real_mask.sum().item())
            if num_real < MIN_FID_SAMPLES:
                continue
            matrix[row_idx, col_idx] = compute_fid_from_features(cluster_features, real_features[real_mask])

    best_matches = []
    for row_idx, cluster_id in enumerate(cluster_ids):
        valid_mask = np.isfinite(matrix[row_idx])
        if not valid_mask.any():
            best_matches.append(
                {
                    "cluster": int(cluster_id),
                    "best_label": None,
                    "best_class_name": None,
                    "fid": None,
                }
            )
            continue
        best_col = int(np.nanargmin(matrix[row_idx]))
        label_id = int(label_ids[best_col])
        class_name = class_names[label_id] if class_names is not None and label_id < len(class_names) else str(label_id)
        best_matches.append(
            {
                "cluster": int(cluster_id),
                "best_label": label_id,
                "best_class_name": class_name,
                "fid": float(matrix[row_idx, best_col]),
            }
        )

    matrix_json = []
    for row in matrix:
        matrix_json.append([None if not np.isfinite(value) else float(value) for value in row.tolist()])

    return {
        "cluster_ids": [int(cluster_id) for cluster_id in cluster_ids],
        "label_ids": [int(label_id) for label_id in label_ids],
        "class_names": [
            class_names[int(label_id)] if class_names is not None and int(label_id) < len(class_names) else str(label_id)
            for label_id in label_ids
        ],
        "generated_counts_by_cluster": generated_counts,
        "real_counts_by_label": real_counts,
        "fid_matrix": matrix_json,
        "best_matching_class_per_cluster": best_matches,
    }


def save_results(
    args,
    summary,
    label_grouped,
    label_grouped_precision_recall,
    cluster_grouped,
    cluster_to_class,
):
    summary_json_path = get_artifact_path(args.output_dir, "summaries", "generation_metrics_summary.json")
    summary_csv_path = get_artifact_path(args.output_dir, "csv", "generation_metrics_summary.csv")
    label_grouped_path = get_artifact_path(args.output_dir, "summaries", "label_grouped_fid.json")
    label_grouped_precision_recall_path = get_artifact_path(
        args.output_dir,
        "summaries",
        "label_grouped_precision_recall.json",
    )
    cluster_grouped_path = get_artifact_path(args.output_dir, "summaries", "cluster_grouped_fid.json")
    cluster_to_class_path = get_artifact_path(args.output_dir, "summaries", "cluster_to_class_fid.json")

    write_json(summary_json_path, summary)
    write_csv(summary_csv_path, [{field: summary.get(field) for field in SUMMARY_FIELDNAMES}], SUMMARY_FIELDNAMES)
    write_json(label_grouped_path, label_grouped)
    write_json(label_grouped_precision_recall_path, label_grouped_precision_recall)
    write_json(cluster_grouped_path, cluster_grouped)
    write_json(cluster_to_class_path, cluster_to_class)


def main():
    args = parse_args()
    if args.cache_only and args.bank_only:
        raise ValueError("--cache_only and --bank_only are mutually exclusive.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)
    feature_batch_size = resolve_feature_batch_size(args)
    clip_batch_size = resolve_clip_batch_size(args, feature_batch_size)

    print("Loading model and dataloader...")
    model, device, dataset, dataloader, class_names = load_model_and_datamodule(args)
    print(f"Using device: {device}")
    subset_metadata, subset_indices = get_subset_metadata_from_dataset(dataset)

    print(f"Caching {args.split} concept predictions...")
    concept_cache, cache_path = cache_concept_predictions(
        model,
        dataloader,
        device,
        args.output_dir,
        args.split,
        cache_path=args.code_cache_path,
        subset_metadata=subset_metadata,
        subset_indices=subset_indices,
    )
    subset_indices_path = write_subset_artifacts(args.output_dir, args.split, concept_cache)

    if args.cache_only:
        cache_summary = {
            "checkpoint": str(args.checkpoint),
            "config": str(args.config),
            "output_dir": str(args.output_dir),
            "split": str(args.split),
            "code_cache_path": str(cache_path),
            "num_cached_codes": int(concept_cache["num_samples"]),
            "max_samples": int(args.max_samples) if int(args.max_samples) > 0 else None,
            "subset_seed": int(args.subset_seed) if concept_cache.get("subset_metadata") is not None else None,
            "subset_indices_path": str(subset_indices_path) if subset_indices_path is not None else None,
            "seed": int(args.seed),
        }
        write_json(
            get_artifact_path(args.output_dir, "summaries", "concept_cache_summary.json"),
            cache_summary,
        )
        print("Finished concept-code cache preparation.")
        return

    print("Loading Inception feature extractor...")
    feature_extractor = load_inception_feature_extractor(device)
    clip_model = None
    clip_processor = None
    if not args.skip_clip_feature_cache:
        print(f"Loading CLIP image encoder ({args.clip_model_name})...")
        clip_model, clip_processor = load_clip_model(args.clip_model_name, device)

    print("Generating the shared image bank...")
    generated_bank, generated_bank_path = generate_from_cached_predictions(
        model=model,
        concept_cache=concept_cache,
        feature_extractor=feature_extractor,
        device=device,
        output_dir=args.output_dir,
        checkpoint=args.checkpoint,
        config=args.config,
        batch_size=args.batch_size,
        seed=args.seed,
        clip_model=clip_model,
        clip_processor=clip_processor,
        clip_model_name=args.clip_model_name,
        clip_batch_size=clip_batch_size,
        export_generated_images_tensor=args.export_generated_images_tensor,
        generated_image_tensor_max_bytes=args.generated_image_tensor_max_bytes,
        use_ddim=args.use_ddim,
        num_ddim_steps=args.num_ddim_steps,
        ddim_eta=args.ddim_eta,
    )

    print(f"Collecting real {args.split} features and assignments...")
    real_bank, real_bank_path = collect_real_features_and_metadata(
        args.split,
        model,
        dataloader,
        feature_extractor,
        device,
        args.output_dir,
        args.checkpoint,
        args.config,
        args.batch_size,
        feature_batch_size,
        concept_cache=concept_cache,
        clip_model=clip_model,
        clip_processor=clip_processor,
        clip_model_name=args.clip_model_name,
        clip_batch_size=clip_batch_size,
    )

    if args.bank_only:
        bank_summary = {
            "checkpoint": str(args.checkpoint),
            "config": str(args.config),
            "output_dir": str(args.output_dir),
            "split": str(args.split),
            "sampler": "ddim" if args.use_ddim else "ddpm",
            "num_ddim_steps": int(args.num_ddim_steps) if args.use_ddim else None,
            "ddim_eta": float(args.ddim_eta) if args.use_ddim else None,
            "code_cache_path": str(cache_path),
            "generated_bank_path": str(generated_bank_path),
            "real_bank_path": str(real_bank_path),
            "generated_clip_feature_path": (
                str(get_clip_feature_cache_path(args.output_dir, "generated_bank", args.clip_model_name))
                if clip_model is not None
                else None
            ),
            "real_clip_feature_path": (
                str(get_clip_feature_cache_path(args.output_dir, f"real_{args.split}_bank", args.clip_model_name))
                if clip_model is not None
                else None
            ),
            "num_gen": int(generated_bank["features"].size(0)),
            "num_real": int(real_bank["features"].size(0)),
            "num_cached_codes": int(concept_cache["num_samples"]),
            "batch_size": int(args.batch_size),
            "feature_batch_size": int(feature_batch_size),
            "clip_feature_cache_enabled": bool(clip_model is not None),
            "clip_model_name": str(args.clip_model_name) if clip_model is not None else None,
            "clip_batch_size": int(clip_batch_size) if clip_model is not None else None,
            "generated_images_tensor_saved": bool(generated_bank.get("generated_images_tensor_saved", False)),
            "generated_images_tensor_path": generated_bank.get("generated_images_tensor_path"),
            "generated_images_tensor_dtype": generated_bank.get("generated_images_tensor_dtype"),
            "generated_images_tensor_shape": generated_bank.get("generated_images_tensor_shape"),
            "generated_images_tensor_skip_reason": generated_bank.get("generated_images_tensor_skip_reason"),
            "seed": int(args.seed),
        }
        write_json(
            get_artifact_path(args.output_dir, "summaries", "generation_bank_summary.json"),
            bank_summary,
        )
        print("Finished source-aligned generation-bank preparation.")
        return

    label_ids = sorted({int(label.item()) for label in real_bank["labels"].unique()})
    if class_names is not None:
        label_ids = list(range(len(class_names)))
    cluster_ids = list(range(int(model.num_concepts)))

    print(f"Computing global metrics against {args.split}...")
    global_metrics = compute_global_metrics(generated_bank, real_bank, device)

    print("Computing label-grouped FID...")
    label_grouped = compute_label_grouped_fid(generated_bank, real_bank, label_ids, class_names)

    print("Computing label-grouped precision/recall...")
    label_grouped_precision_recall = compute_label_grouped_precision_recall(
        generated_bank,
        real_bank,
        label_ids,
        class_names,
        seed=args.seed + 301,
        device=device,
    )

    print("Computing cluster-grouped FID...")
    cluster_grouped = compute_cluster_grouped_fid(generated_bank, real_bank, cluster_ids)

    print(f"Computing {args.split} cluster-to-class FID matrix...")
    cluster_to_class = compute_cluster_to_class_fid_matrix(
        generated_bank,
        real_bank,
        cluster_ids,
        label_ids,
        class_names,
    )

    summary = {
        "checkpoint": str(args.checkpoint),
        "config": str(args.config),
        "output_dir": str(args.output_dir),
        "split": str(args.split),
        "sampler": "ddim" if args.use_ddim else "ddpm",
        "num_ddim_steps": int(args.num_ddim_steps) if args.use_ddim else None,
        "ddim_eta": float(args.ddim_eta) if args.use_ddim else None,
        "code_cache_path": str(cache_path),
        "generated_bank_path": str(generated_bank_path),
        "real_bank_path": str(real_bank_path),
        "generated_clip_feature_path": (
            str(get_clip_feature_cache_path(args.output_dir, "generated_bank", args.clip_model_name))
            if clip_model is not None
            else None
        ),
        "real_clip_feature_path": (
            str(get_clip_feature_cache_path(args.output_dir, f"real_{args.split}_bank", args.clip_model_name))
            if clip_model is not None
            else None
        ),
        "num_gen": int(generated_bank["features"].size(0)),
        "num_cached_codes": int(concept_cache["num_samples"]),
        "batch_size": int(args.batch_size),
        "feature_batch_size": int(feature_batch_size),
        "max_samples": int(args.max_samples) if int(args.max_samples) > 0 else None,
        "subset_seed": int(args.subset_seed) if concept_cache.get("subset_metadata") is not None else None,
        "subset_source_size": (
            int(concept_cache["subset_metadata"]["source_size"])
            if concept_cache.get("subset_metadata") is not None
            else None
        ),
        "subset_num_samples": (
            int(concept_cache["subset_metadata"]["num_samples"])
            if concept_cache.get("subset_metadata") is not None
            else None
        ),
        "subset_indices_hash": (
            str(concept_cache["subset_metadata"]["indices_hash"])
            if concept_cache.get("subset_metadata") is not None
            else None
        ),
        "subset_indices_path": str(subset_indices_path) if subset_indices_path is not None else None,
        "clip_feature_cache_enabled": bool(clip_model is not None),
        "clip_model_name": str(args.clip_model_name) if clip_model is not None else None,
        "clip_batch_size": int(clip_batch_size) if clip_model is not None else None,
        "generated_images_cached": generated_bank.get("images") is not None,
        "generated_images_tensor_saved": bool(generated_bank.get("generated_images_tensor_saved", False)),
        "generated_images_tensor_path": generated_bank.get("generated_images_tensor_path"),
        "generated_images_tensor_dtype": generated_bank.get("generated_images_tensor_dtype"),
        "generated_images_tensor_shape": generated_bank.get("generated_images_tensor_shape"),
        "generated_images_tensor_skip_reason": generated_bank.get("generated_images_tensor_skip_reason"),
        "seed": int(args.seed),
        "feature_cache_enabled": bool(FEATURE_CACHE_ENABLED),
        "save_pngs": bool(SAVE_PNGS),
    }
    summary.update(global_metrics)
    summary["label_grouped_fid_mean"] = to_json_scalar(label_grouped["mean_fid"])
    summary["label_grouped_precision_mean"] = to_json_scalar(label_grouped_precision_recall["mean_precision"])
    summary["label_grouped_recall_mean"] = to_json_scalar(label_grouped_precision_recall["mean_recall"])
    summary["cluster_grouped_fid_mean"] = to_json_scalar(cluster_grouped["mean_fid"])

    print("Saving summaries...")
    save_results(
        args,
        summary,
        label_grouped,
        label_grouped_precision_recall,
        cluster_grouped,
        cluster_to_class,
    )
    print("Finished generation-metric evaluation.")


if __name__ == "__main__":
    main()
