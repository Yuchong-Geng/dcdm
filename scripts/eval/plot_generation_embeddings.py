#!/usr/bin/env python3
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.eval.eval_utils import encode_images_with_clip, load_clip_model, set_deterministic, write_json


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot PCA/t-SNE embeddings from cached top-k generated images."
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Directory where embedding plots and metadata will be written.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed.")
    parser.add_argument(
        "--num_points",
        type=int,
        default=0,
        help="Maximum number of representative images to project. Use 0 to keep all points.",
    )
    parser.add_argument(
        "--method",
        type=str,
        default="tsne",
        choices=["pca", "tsne", "both"],
        help="Projection method to use.",
    )
    parser.add_argument(
        "--clip_model_name",
        type=str,
        default="openai/clip-vit-base-patch32",
        help="CLIP model name used to encode the representative images.",
    )
    parser.add_argument(
        "--clip_batch_size",
        type=int,
        default=64,
        help="Batch size used for CLIP feature extraction.",
    )
    parser.add_argument(
        "--representative_dir",
        type=Path,
        default=None,
        help=(
            "Optional path to the conditional_concept_generation output directory that "
            "contains `*_topk_generated_samples.pt`. Defaults to a sibling of --output_dir."
        ),
    )
    parser.add_argument(
        "--representative_limit_per_cluster",
        type=int,
        default=0,
        help="Optional cap on generated top-k images per concept. Use 0 to keep all cached samples.",
    )
    return parser.parse_args()


def get_artifact_path(output_dir, artifact_group, filename):
    path = Path(output_dir) / Path(artifact_group) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def infer_representative_dir(output_dir, requested_dir):
    if requested_dir is not None:
        return Path(requested_dir)

    output_dir = Path(output_dir)
    default_dir = output_dir.parent / "conditional_concept_generation"
    if default_dir.exists():
        return default_dir

    candidates = sorted(
        path
        for path in output_dir.parent.glob("conditional_concept_generation*")
        if path.is_dir()
    )
    if len(candidates) == 1:
        return candidates[0]
    return default_dir


def parse_representative_tensor_name(path):
    match = re.match(r"group_(\d+)_concept_(\d+)_topk_generated_samples\.pt$", path.name)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


@torch.no_grad()
def load_representative_topk_clip_embeddings(representative_dir, clip_model_name, clip_batch_size, limit_per_cluster):
    representative_dir = Path(representative_dir)
    tensor_dir = representative_dir / "tensors"
    if not tensor_dir.exists():
        raise FileNotFoundError(
            "Representative top-k tensors are missing. Expected directory: "
            f"{tensor_dir}"
        )

    records = []
    for path in sorted(tensor_dir.glob("*_topk_generated_samples.pt")):
        parsed = parse_representative_tensor_name(path)
        if parsed is None:
            continue
        group_idx, concept_idx = parsed
        records.append(
            {
                "path": path,
                "group_idx": int(group_idx),
                "concept_idx": int(concept_idx),
            }
        )

    if not records:
        raise FileNotFoundError(
            "No generated top-k tensors were found under "
            f"{tensor_dir}."
        )

    concepts_per_group = max(record["concept_idx"] for record in records) + 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, clip_processor = load_clip_model(clip_model_name, device)

    feature_batches = []
    cluster_batches = []
    group_batches = []
    samples_per_concept = {}

    for record in records:
        samples = torch.load(record["path"], map_location="cpu")
        if not torch.is_tensor(samples) or samples.dim() != 4:
            raise ValueError(
                "Expected generated top-k samples with shape [B, C, H, W] at "
                f"{record['path']}."
            )
        if limit_per_cluster > 0:
            samples = samples[: int(limit_per_cluster)]
        if samples.size(0) <= 0:
            continue

        features = encode_images_with_clip(
            clip_model,
            clip_processor,
            samples.float(),
            device,
            batch_size=clip_batch_size,
        ).detach().cpu()
        flat_cluster_idx = int(record["group_idx"]) * int(concepts_per_group) + int(record["concept_idx"])

        feature_batches.append(features)
        cluster_batches.append(torch.full((features.size(0),), flat_cluster_idx, dtype=torch.long))
        group_batches.append(torch.full((features.size(0),), int(record["group_idx"]), dtype=torch.long))
        samples_per_concept[str(flat_cluster_idx)] = int(features.size(0))

    if not feature_batches:
        raise RuntimeError(
            "Generated top-k tensors were found, but none contained any images to encode."
        )

    return {
        "features": torch.cat(feature_batches, dim=0).float().numpy(),
        "cluster_labels": torch.cat(cluster_batches, dim=0).numpy(),
        "group_labels": torch.cat(group_batches, dim=0).numpy(),
        "metadata": {
            "representative_dir": str(representative_dir),
            "num_concepts": int(len(records)),
            "concepts_per_group_inferred": int(concepts_per_group),
            "samples_per_concept": samples_per_concept,
        },
    }


def subsample_indices(num_samples, num_points, seed):
    num_samples = int(num_samples)
    num_points = int(num_points)
    if num_samples <= 0:
        raise ValueError("Cannot subsample from an empty tensor.")
    if num_points <= 0 or num_samples <= num_points:
        return np.arange(num_samples, dtype=np.int64)

    rng = np.random.default_rng(seed)
    indices = rng.choice(num_samples, size=num_points, replace=False)
    indices.sort()
    return indices.astype(np.int64, copy=False)


def compute_projection(features, method, seed):
    try:
        from sklearn.decomposition import PCA
        from sklearn.manifold import TSNE
    except Exception as exc:
        raise RuntimeError("scikit-learn is required for PCA/t-SNE plotting.") from exc

    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[0] < 2:
        raise ValueError("Need a 2D feature array with at least two samples to compute embeddings.")

    if method == "pca":
        projector = PCA(n_components=2)
        return projector.fit_transform(features)

    perplexity = min(30.0, float(features.shape[0] - 1))
    perplexity = max(1.0, perplexity)
    projector = TSNE(
        n_components=2,
        init="pca",
        learning_rate="auto",
        perplexity=perplexity,
        random_state=int(seed),
    )
    return projector.fit_transform(features)


def save_plot(coords, colors, title, method, path):
    colors = np.asarray(colors)
    unique_count = int(np.unique(colors).size)
    cmap = "tab20" if unique_count <= 20 else "viridis"

    fig, ax = plt.subplots(figsize=(7, 6))
    scatter = ax.scatter(
        coords[:, 0],
        coords[:, 1],
        c=colors,
        cmap=cmap,
        s=16,
        alpha=0.85,
        linewidths=0.0,
    )
    ax.set_title(title)
    if method == "pca":
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
    else:
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")

    if unique_count <= 20:
        fig.colorbar(scatter, ax=ax, shrink=0.9)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main():
    args = parse_args()
    set_deterministic(args.seed)

    if args.clip_batch_size <= 0:
        raise ValueError("--clip_batch_size must be positive.")
    if args.representative_limit_per_cluster < 0:
        raise ValueError("--representative_limit_per_cluster must be >= 0.")

    representative_dir = infer_representative_dir(args.output_dir, args.representative_dir)
    print(f"Loading generated top-k images from {representative_dir}...")
    payload = load_representative_topk_clip_embeddings(
        representative_dir,
        args.clip_model_name,
        int(args.clip_batch_size),
        int(args.representative_limit_per_cluster),
    )

    subset_indices = subsample_indices(payload["features"].shape[0], args.num_points, args.seed)
    subset_features = payload["features"][subset_indices]
    subset_clusters = payload["cluster_labels"][subset_indices]
    subset_groups = payload["group_labels"][subset_indices]
    methods = ["pca", "tsne"] if args.method == "both" else [args.method]

    for method_idx, method in enumerate(methods):
        print(f"Computing {method.upper()} for generated top-k CLIP embeddings...")
        coords = compute_projection(
            subset_features,
            method=method,
            seed=args.seed + method_idx,
        )
        save_plot(
            coords=coords,
            colors=subset_clusters,
            title=f"{'PCA' if method == 'pca' else 't-SNE'} - Top-k Generated CLIP Features (Cluster)",
            method=method,
            path=get_artifact_path(args.output_dir, Path("images") / "clip" / method, "topk_by_cluster.png"),
        )
        save_plot(
            coords=coords,
            colors=subset_groups,
            title=f"{'PCA' if method == 'pca' else 't-SNE'} - Top-k Generated CLIP Features (Group)",
            method=method,
            path=get_artifact_path(args.output_dir, Path("images") / "clip" / method, "topk_by_group.png"),
        )

    metadata = {
        "output_dir": str(args.output_dir),
        "seed": int(args.seed),
        "method": str(args.method),
        "clip_model_name": str(args.clip_model_name),
        "clip_batch_size": int(args.clip_batch_size),
        "num_points_requested": int(args.num_points),
        "num_points_topk": int(subset_indices.size),
        "representative_limit_per_cluster": int(args.representative_limit_per_cluster),
        "generated_topk": payload["metadata"],
    }
    write_json(
        get_artifact_path(args.output_dir, "json", "clip_embedding_plot_metadata.json"),
        metadata,
    )
    print("Finished embedding plots.")


if __name__ == "__main__":
    main()
