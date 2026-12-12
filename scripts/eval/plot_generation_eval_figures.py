#!/usr/bin/env python3
import argparse
import csv
import json
import math
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from matplotlib.patches import Rectangle
from PIL import Image
from sklearn.manifold import MDS, SpectralEmbedding

from scripts.eval.eval_utils import (
    build_concept_activation_matrix,
    compute_concept_correlation_matrix,
    get_code_cache_posterior_mean,
    load_clip_model,
    make_flat_concept_labels,
    preprocess_for_clip,
)


EXISTING_FIGURES = {
    "existing_global_clustered_gallery.png": (
        Path("conditional_concept_generation")
        / "images"
        / "global_concept_clustered_gallery.png"
    ),
    "existing_global_dendrogram.png": (
        Path("conditional_concept_generation")
        / "images"
        / "global_concept_dendrogram.png"
    ),
    "existing_global_correlation_heatmap.png": (
        Path("conditional_concept_generation")
        / "images"
        / "global_concept_correlation_heatmap_reordered.png"
    ),
    "existing_clip_semantics_heatmap.png": (
        Path("clip_semantics")
        / "images"
        / "clip_semantics_single_cluster_heatmap.png"
    ),
    "existing_global_topk_gallery.png": (
        Path("conditional_concept_generation")
        / "images"
        / "global_concept_topk_gallery.png"
    ),
    "existing_global_topk_nested_gallery.png": (
        Path("conditional_concept_generation")
        / "images"
        / "global_concept_topk_nested_gallery.png"
    ),
    "existing_clip_tsne_by_cluster.png": (
        Path("generation_embeddings")
        / "images"
        / "clip"
        / "tsne"
        / "topk_by_cluster.png"
    ),
    "existing_clip_tsne_by_group.png": (
        Path("generation_embeddings")
        / "images"
        / "clip"
        / "tsne"
        / "topk_by_group.png"
    ),
    "existing_clip_pca_by_cluster.png": (
        Path("generation_embeddings")
        / "images"
        / "clip"
        / "pca"
        / "topk_by_cluster.png"
    ),
    "existing_clip_pca_by_group.png": (
        Path("generation_embeddings")
        / "images"
        / "clip"
        / "pca"
        / "topk_by_group.png"
    ),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render generation-evaluation figures from cached eval outputs."
    )
    parser.add_argument(
        "--run_dir",
        type=Path,
        required=True,
        help="Path to the eval run directory, for example outputs/eval/.../num_cluster=16_num_groups=1.",
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to <run_dir>/generation_eval_figures.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Random seed for stochastic layouts.")
    return parser.parse_args()


def load_square_csv(path):
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        labels = list(reader.fieldnames[1:])
        row_labels = []
        rows = []
        for row in reader:
            row_labels.append(row[reader.fieldnames[0]])
            rows.append([float(row[label]) for label in labels])

    matrix = np.asarray(rows, dtype=np.float64)
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"Expected a square matrix in {path}, got shape {matrix.shape}.")
    if row_labels != labels:
        raise ValueError(f"Expected matching row/column labels in {path}.")
    return labels, matrix


def parse_concept_label(label):
    match = re.fullmatch(r"g(\d+)c(\d+)", str(label))
    if match is None:
        raise ValueError(f"Unsupported concept label format: {label}")
    return int(match.group(1)), int(match.group(2))


def concept_image_path(run_dir, label):
    group_idx, concept_idx = parse_concept_label(label)
    topk_path = (
        run_dir
        / "conditional_concept_generation"
        / "images"
        / f"group_{group_idx}_concept_{concept_idx}_topk_gallery.png"
    )
    if topk_path.exists():
        return topk_path

    path = (
        run_dir
        / "conditional_concept_generation"
        / "images"
        / f"group_{group_idx}_concept_{concept_idx}_samples.png"
    )
    if not path.exists():
        raise FileNotFoundError(f"Missing concept sample image for {label}: {path}")
    return path


def build_thumbnail_grid(images, tiles_per_side=3, tile_pad=2):
    if images.dim() != 4:
        raise ValueError("Expected images with shape [N, C, H, W].")
    images = images.detach().cpu().float().clamp(0.0, 1.0)
    num_tiles = tiles_per_side * tiles_per_side
    channels, height, width = images.size(1), images.size(2), images.size(3)
    if images.size(0) < num_tiles:
        pad = torch.ones(
            num_tiles - images.size(0),
            channels,
            height,
            width,
            dtype=images.dtype,
        )
        images = torch.cat([images, pad], dim=0)
    else:
        images = images[:num_tiles]

    canvas_height = tiles_per_side * height + (tiles_per_side - 1) * tile_pad
    canvas_width = tiles_per_side * width + (tiles_per_side - 1) * tile_pad
    canvas = torch.ones(channels, canvas_height, canvas_width, dtype=images.dtype)

    for tile_idx in range(num_tiles):
        row_idx = tile_idx // tiles_per_side
        col_idx = tile_idx % tiles_per_side
        y0 = row_idx * (height + tile_pad)
        x0 = col_idx * (width + tile_pad)
        canvas[:, y0 : y0 + height, x0 : x0 + width] = images[tile_idx]

    return (255.0 * canvas.permute(1, 2, 0).numpy()).round().astype(np.uint8)


def load_proxy_thumbnail_bank(run_dir):
    generated_bank_path = run_dir / "generation_metrics" / "tensors" / "generated_bank.pt"
    if not generated_bank_path.exists():
        raise FileNotFoundError(f"Missing generated bank tensor: {generated_bank_path}")

    generated_bank = torch.load(generated_bank_path, map_location="cpu")
    diversity_images = generated_bank.get("diversity_images")
    diversity_subset_indices = generated_bank.get("diversity_subset_indices")
    dominant_groups = generated_bank.get("source_dominant_group")
    dominant_concepts = generated_bank.get("source_dominant_concept")

    if diversity_images is None or diversity_subset_indices is None:
        raise ValueError("Expected diversity_images and diversity_subset_indices in generated_bank.pt")
    if dominant_groups is None or dominant_concepts is None:
        raise ValueError("Expected dominant group/concept assignments in generated_bank.pt")

    return {
        "images": diversity_images.float(),
        "groups": dominant_groups[diversity_subset_indices].long(),
        "concepts": dominant_concepts[diversity_subset_indices].long(),
    }


def build_proxy_thumbnails(run_dir, labels):
    proxy_bank = load_proxy_thumbnail_bank(run_dir)
    thumbnails = []
    for label in labels:
        group_idx, concept_idx = parse_concept_label(label)
        matches = (proxy_bank["groups"] == group_idx) & (proxy_bank["concepts"] == concept_idx)
        concept_images = proxy_bank["images"][matches]
        if concept_images.numel() == 0:
            concept_images = torch.ones(1, 3, 32, 32)
        thumbnails.append(build_thumbnail_grid(concept_images))
    return thumbnails


def load_thumbnail(path, max_size=240):
    image = Image.open(path).convert("RGB")
    image.thumbnail((int(max_size), int(max_size)))
    return np.asarray(image)


def normalize_coords(coords, pad=0.1):
    # This rescaling is only for display and should not be read as preserving
    # the original quantitative geometry of the layout.
    coords = np.asarray(coords, dtype=np.float64)
    mins = coords.min(axis=0)
    spans = coords.max(axis=0) - mins
    spans[spans < 1e-8] = 1.0
    normalized = (coords - mins) / spans
    return pad + normalized * (1.0 - 2.0 * pad)


def load_concept_layout_inputs(run_dir):
    distance_path = (
        run_dir
        / "conditional_concept_generation"
        / "csv"
        / "global_concept_distance_matrix.csv"
    )
    correlation_path = (
        run_dir
        / "conditional_concept_generation"
        / "csv"
        / "global_concept_correlation_matrix.csv"
    )
    if distance_path.exists() and correlation_path.exists():
        labels, distance_matrix = load_square_csv(distance_path)
        correlation_labels, correlation_matrix = load_square_csv(correlation_path)
        if labels != correlation_labels:
            raise ValueError("Distance/correlation concept labels do not match.")
        thumbnails = [load_thumbnail(concept_image_path(run_dir, label)) for label in labels]
        return labels, distance_matrix, correlation_matrix, thumbnails

    split_cache_paths = sorted((run_dir / "generation_metrics" / "tensors").glob("*_concept_code_cache.pt"))
    if len(split_cache_paths) != 1:
        raise FileNotFoundError(
            "Expected exactly one generation_metrics split code cache matching *_concept_code_cache.pt."
        )
    cache_path = split_cache_paths[0]

    cache_payload = torch.load(cache_path, map_location="cpu")
    soft_codes = get_code_cache_posterior_mean(cache_payload).float()
    num_groups = int(cache_payload["num_groups"])
    concepts_per_group = int(cache_payload["concepts_per_group"])
    labels = make_flat_concept_labels(num_groups, concepts_per_group)
    activation_matrix = build_concept_activation_matrix(soft_codes)
    correlation_matrix = compute_concept_correlation_matrix(activation_matrix).numpy()
    distance_matrix = correlation_to_clipped_distance(correlation_matrix)
    thumbnails = build_proxy_thumbnails(run_dir, labels)
    return labels, distance_matrix, correlation_matrix, thumbnails


def render_embedding_map(coords, labels, thumbnails, title, out_path):
    coords = normalize_coords(coords, pad=0.12)
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_title(title, fontsize=15)
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_facecolor("#f7f5ef")

    for (x_pos, y_pos), label, thumbnail in zip(coords, labels, thumbnails):
        image_box = OffsetImage(thumbnail, zoom=0.42)
        annotation = AnnotationBbox(
            image_box,
            (x_pos, y_pos),
            frameon=True,
            pad=0.18,
            bboxprops={"edgecolor": "#444444", "linewidth": 1.0, "facecolor": "white"},
        )
        ax.add_artist(annotation)
        ax.text(
            x_pos,
            y_pos - 0.085,
            label,
            ha="center",
            va="top",
            fontsize=10,
            fontweight="bold",
            color="#222222",
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def render_concept_mds_layout(distance_matrix, labels, thumbnails, title, out_path, nonmetric, seed):
    model = MDS(
        n_components=2,
        metric=not bool(nonmetric),
        dissimilarity="precomputed",
        random_state=int(seed),
        normalized_stress="auto",
    )
    coords = model.fit_transform(distance_matrix)
    render_embedding_map(coords, labels, thumbnails, title, out_path)


def render_concept_spectral(distance_matrix, labels, thumbnails, out_path, seed):
    nonzero = distance_matrix[distance_matrix > 0]
    sigma = float(np.median(nonzero)) if nonzero.size else 1.0
    sigma = max(sigma, 1e-6)
    affinity = np.exp(-(distance_matrix ** 2) / (2.0 * sigma ** 2))
    np.fill_diagonal(affinity, 1.0)
    model = SpectralEmbedding(
        n_components=2,
        affinity="precomputed",
        random_state=int(seed),
    )
    coords = model.fit_transform(affinity)
    render_embedding_map(
        coords,
        labels,
        thumbnails,
        "Concept-Level Spectral Embedding",
        out_path,
    )


def correlation_to_clipped_distance(correlation_matrix):
    similarity = np.clip(np.asarray(correlation_matrix, dtype=np.float64), -1.0, 1.0)
    similarity = np.maximum(similarity, 0.0)
    distance = np.maximum(0.0, 1.0 - similarity)
    np.fill_diagonal(distance, 0.0)
    return distance


def correlation_to_metric_distance(correlation_matrix):
    similarity = np.clip(np.asarray(correlation_matrix, dtype=np.float64), -1.0, 1.0)
    distance = np.sqrt(np.maximum(0.0, 2.0 * (1.0 - similarity)))
    np.fill_diagonal(distance, 0.0)
    return distance


def cosine_to_one_minus_distance(similarity_matrix):
    similarity = np.clip(np.asarray(similarity_matrix, dtype=np.float64), -1.0, 1.0)
    distance = np.maximum(0.0, 1.0 - similarity)
    np.fill_diagonal(distance, 0.0)
    return distance


def cosine_to_angular_distance(similarity_matrix):
    similarity = np.clip(np.asarray(similarity_matrix, dtype=np.float64), -1.0, 1.0)
    distance = np.arccos(similarity) / math.pi
    np.fill_diagonal(distance, 0.0)
    return distance


def representative_samples_path(run_dir, label):
    group_idx, concept_idx = parse_concept_label(label)
    return (
        run_dir
        / "conditional_concept_generation"
        / "tensors"
        / f"group_{group_idx}_concept_{concept_idx}_topk_gallery_samples.pt"
    )


def load_representative_samples(run_dir, label):
    path = representative_samples_path(run_dir, label)
    if not path.exists():
        return None
    samples = torch.load(path, map_location="cpu")
    if not torch.is_tensor(samples) or samples.dim() != 4:
        return None
    return samples.float()


@torch.no_grad()
def load_clip_cluster_features(run_dir, labels, model_name):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clip_model, clip_processor = load_clip_model(model_name, device)
    features = []
    sources = []
    missing_labels = []

    for label in labels:
        representative_samples = load_representative_samples(run_dir, label)
        if representative_samples is not None and representative_samples.size(0) > 0:
            pixel_values = preprocess_for_clip(clip_processor, representative_samples).to(
                device=device,
                dtype=torch.float32,
            )
            image_features = clip_model.get_image_features(pixel_values=pixel_values).float()
            image_features = image_features / image_features.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            cluster_feature = image_features.mean(dim=0)
            cluster_feature = cluster_feature / cluster_feature.norm().clamp_min(1e-12)
            features.append(cluster_feature.detach().cpu())
            sources.append("representative_samples")
        else:
            missing_labels.append(label)

    if missing_labels:
        missing_str = ", ".join(str(label) for label in missing_labels)
        raise FileNotFoundError(
            "CLIP cluster MDS requires per-concept representative samples; missing "
            f"representative tensors for: {missing_str}"
        )

    return torch.stack(features, dim=0).numpy(), sources


def load_cluster_label_counts(path):
    counts = None
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    max_cluster = max(int(row["source_dominant_cluster"]) for row in rows)
    max_label = max(int(row["source_label"]) for row in rows)
    counts = np.zeros((max_cluster + 1, max_label + 1), dtype=np.int64)

    for row in rows:
        cluster_idx = int(row["source_dominant_cluster"])
        label_idx = int(row["source_label"])
        counts[cluster_idx, label_idx] += 1

    return counts


def load_cluster_to_class_fid(path):
    with open(path, "r") as f:
        payload = json.load(f)

    fid_matrix = np.asarray(payload["fid_matrix"], dtype=np.float64)
    class_names = [str(name) for name in payload["class_names"]]
    cluster_ids = [int(value) for value in payload["cluster_ids"]]
    best_pairs = [
        (int(row["cluster"]), int(row["best_label"]))
        for row in payload.get("best_matching_class_per_cluster", [])
    ]
    return fid_matrix, class_names, cluster_ids, best_pairs


def render_heatmap(
    matrix,
    x_labels,
    y_labels,
    title,
    out_path,
    fmt,
    cmap,
    colorbar_label,
    highlight_pairs=None,
):
    matrix = np.asarray(matrix)
    height = max(6.0, 0.46 * len(y_labels) + 2.0)
    width = max(7.0, 0.62 * len(x_labels) + 2.5)
    fig, ax = plt.subplots(figsize=(width, height))
    image = ax.imshow(matrix, aspect="auto", cmap=cmap)
    ax.set_title(title, fontsize=14)
    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, rotation=45, ha="right")
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels)

    for row_idx in range(matrix.shape[0]):
        for col_idx in range(matrix.shape[1]):
            value = matrix[row_idx, col_idx]
            if fmt == "d":
                text = f"{int(value)}"
            elif fmt == "pct":
                text = f"{100.0 * float(value):.0f}%"
            else:
                text = format(float(value), fmt)
            ax.text(
                col_idx,
                row_idx,
                text,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if float(value) > np.nanmean(matrix) else "black",
            )

    if highlight_pairs:
        for row_idx, col_idx in highlight_pairs:
            ax.add_patch(
                Rectangle(
                    (col_idx - 0.5, row_idx - 0.5),
                    1.0,
                    1.0,
                    fill=False,
                    edgecolor="#111111",
                    linewidth=2.0,
                )
            )

    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(colorbar_label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220)
    plt.close(fig)


def copy_existing_figures(run_dir, out_dir):
    copied = []
    for output_name, relative_path in EXISTING_FIGURES.items():
        src = run_dir / relative_path
        if not src.exists():
            continue
        dst = out_dir / output_name
        shutil.copy2(src, dst)
        copied.append(dst)
    return copied


def maybe_load_cluster_outputs(run_dir):
    metadata_path = run_dir / "generation_metrics" / "csv" / "generated_bank_metadata.csv"
    fid_path = run_dir / "generation_metrics" / "summaries" / "cluster_to_class_fid.json"
    if not metadata_path.exists():
        return None

    counts = load_cluster_label_counts(metadata_path)
    outputs = {
        "counts": counts,
        "class_names": [f"label {label_idx}" for label_idx in range(counts.shape[1])],
        "cluster_ids": list(range(counts.shape[0])),
        "fid_matrix": None,
        "best_pairs": [],
    }
    if fid_path.exists():
        fid_matrix, class_names, cluster_ids, best_pairs = load_cluster_to_class_fid(fid_path)
        outputs.update(
            {
                "fid_matrix": fid_matrix,
                "class_names": class_names,
                "cluster_ids": cluster_ids,
                "best_pairs": best_pairs,
            }
        )
    return outputs


def maybe_render_clip_cluster_mds(run_dir, labels, thumbnails, out_dir, seed):
    metadata_candidates = [
        run_dir / "generation_embeddings" / "json" / "clip_embedding_plot_metadata.json",
        run_dir / "generation_metrics" / "json" / "clip_embedding_plot_metadata.json",
    ]
    clip_model_name = "openai/clip-vit-base-patch32"
    for metadata_path in metadata_candidates:
        if not metadata_path.exists():
            continue
        with open(metadata_path, "r") as f:
            metadata = json.load(f)
        clip_model_name = str(metadata.get("clip_model_name") or clip_model_name)
        break

    try:
        features, sources = load_clip_cluster_features(run_dir, labels, clip_model_name)
    except FileNotFoundError as exc:
        return [], [], [], str(exc)

    similarity = features @ features.T
    generated_paths = []
    overview_specs = []

    cosine_distance = cosine_to_one_minus_distance(similarity)
    cosine_path = out_dir / "candidate_clip_cluster_mds.png"
    render_concept_mds_layout(
        cosine_distance,
        labels,
        thumbnails,
        "CLIP-Based Cluster MDS",
        cosine_path,
        nonmetric=False,
        seed=seed,
    )
    generated_paths.append(cosine_path)
    overview_specs.append({"path": cosine_path, "title": "CLIP Cluster MDS"})

    return generated_paths, overview_specs, sources, None


def render_overview_grid(image_specs, out_path):
    cols = 3
    rows = int(math.ceil(len(image_specs) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 6.0, rows * 4.6))
    axes = np.atleast_1d(axes).reshape(rows, cols)

    for ax in axes.ravel():
        ax.axis("off")

    for ax, spec in zip(axes.ravel(), image_specs):
        image = Image.open(spec["path"]).convert("RGB")
        ax.imshow(np.asarray(image))
        ax.set_title(spec["title"], fontsize=10)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def write_summary(path, payload):
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)


def main():
    args = parse_args()
    run_dir = args.run_dir.resolve()
    out_dir = (args.out_dir or (run_dir / "generation_eval_figures")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    labels, distance_matrix, correlation_matrix, thumbnails = load_concept_layout_inputs(run_dir)

    generated_paths = []
    class_names = []
    overview_specs = []
    clip_cluster_sources = []
    skipped_layouts = {}

    signed_corr_metric_path = out_dir / "candidate_concept_mds_metric_signed_corr.png"
    render_concept_mds_layout(
        correlation_to_metric_distance(correlation_matrix),
        labels,
        thumbnails,
        "Concept Metric MDS From Signed Correlation Distance",
        signed_corr_metric_path,
        nonmetric=False,
        seed=args.seed,
    )
    generated_paths.append(signed_corr_metric_path)
    overview_specs.append({"path": signed_corr_metric_path, "title": "Metric MDS (Signed Corr)"})

    clipped_corr_path = out_dir / "candidate_concept_mds_nonmetric_clipped_corr.png"
    # Clipped correlation distance is heuristic rather than a true metric, so
    # non-metric MDS is used to preserve ordering rather than exact magnitudes.
    render_concept_mds_layout(
        correlation_to_clipped_distance(correlation_matrix),
        labels,
        thumbnails,
        "Concept Non-Metric MDS From Clipped Correlation Distance",
        clipped_corr_path,
        nonmetric=True,
        seed=args.seed,
    )
    generated_paths.append(clipped_corr_path)
    overview_specs.append({"path": clipped_corr_path, "title": "Non-Metric MDS (Clipped Corr)"})

    spectral_path = out_dir / "candidate_concept_spectral_embedding.png"
    render_concept_spectral(distance_matrix, labels, thumbnails, spectral_path, seed=args.seed)
    generated_paths.append(spectral_path)
    overview_specs.append({"path": spectral_path, "title": "Concept Spectral Embedding"})

    clip_generated_paths, clip_overview_specs, clip_cluster_sources, clip_skip_reason = maybe_render_clip_cluster_mds(
        run_dir,
        labels,
        thumbnails,
        out_dir,
        seed=args.seed,
    )
    generated_paths.extend(clip_generated_paths)
    overview_specs.extend(clip_overview_specs)
    if clip_skip_reason is not None:
        skipped_layouts["candidate_clip_cluster_mds.png"] = clip_skip_reason

    cluster_outputs = maybe_load_cluster_outputs(run_dir)
    if cluster_outputs is not None:
        counts = cluster_outputs["counts"]
        fid_matrix = cluster_outputs["fid_matrix"]
        class_names = cluster_outputs["class_names"]
        cluster_ids = cluster_outputs["cluster_ids"]
        best_pairs = cluster_outputs["best_pairs"]
        y_labels = [f"cluster {cluster_idx}" for cluster_idx in cluster_ids]

        counts_path = out_dir / "candidate_cluster_class_counts.png"
        render_heatmap(
            counts,
            class_names,
            y_labels,
            "Cluster x Class Counts (Generated Bank)",
            counts_path,
            fmt="d",
            cmap="Blues",
            colorbar_label="count",
        )
        generated_paths.append(counts_path)
        overview_specs.append({"path": counts_path, "title": "Cluster x Class Counts"})

        row_sums = counts.sum(axis=1, keepdims=True).astype(np.float64)
        row_sums[row_sums == 0.0] = 1.0
        composition = counts.astype(np.float64) / row_sums
        composition_path = out_dir / "candidate_cluster_class_composition.png"
        render_heatmap(
            composition,
            class_names,
            y_labels,
            "Cluster x Class Composition (Row-Normalized)",
            composition_path,
            fmt="pct",
            cmap="YlOrRd",
            colorbar_label="share within cluster",
        )
        generated_paths.append(composition_path)
        overview_specs.append({"path": composition_path, "title": "Cluster x Class Composition"})

        if fid_matrix is not None:
            fid_path = out_dir / "candidate_cluster_to_class_fid.png"
            render_heatmap(
                fid_matrix,
                class_names,
                y_labels,
                "Cluster x Class FID",
                fid_path,
                fmt=".1f",
                cmap="viridis_r",
                colorbar_label="FID",
                highlight_pairs=best_pairs,
            )
            generated_paths.append(fid_path)
            overview_specs.append({"path": fid_path, "title": "Cluster x Class FID"})

    copied_paths = copy_existing_figures(run_dir, out_dir)
    for copied_path in copied_paths:
        overview_specs.append(
            {
                "path": copied_path,
                "title": copied_path.stem.replace("existing_", "").replace("_", " ").title(),
            }
        )

    overview_path = out_dir / "candidate_overview_grid.png"
    render_overview_grid(overview_specs, overview_path)

    summary = {
        "run_dir": str(run_dir),
        "out_dir": str(out_dir),
        "generated": [str(path) for path in generated_paths],
        "copied_existing": [str(path) for path in copied_paths],
        "overview": str(overview_path),
        "labels": labels,
        "class_names": class_names,
        "layout_figures": {
            "candidate_concept_mds_metric_signed_corr.png": "Concept metric MDS from signed correlation distance",
            "candidate_concept_mds_nonmetric_clipped_corr.png": "Concept non-metric MDS from clipped correlation distance",
            "candidate_clip_cluster_mds.png": "CLIP-based cluster MDS from representative images",
            "candidate_concept_spectral_embedding.png": "Concept spectral embedding",
        },
        "measure_notes": {
            "candidate_concept_mds_metric_signed_corr.png": "distance = sqrt(max(0, 2 * (1 - corr)))",
            "candidate_concept_mds_nonmetric_clipped_corr.png": "distance = 1 - max(corr, 0)",
            "candidate_clip_cluster_mds.png": "cluster distance = 1 - cosine(mean normalized CLIP image embeddings)",
            "candidate_concept_spectral_embedding.png": "spectral embedding on the cached concept distance matrix",
        },
        "clip_cluster_embedding_sources": clip_cluster_sources,
        "skipped_layouts": skipped_layouts,
    }
    write_summary(out_dir / "candidate_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
