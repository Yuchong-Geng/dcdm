#!/usr/bin/env python3
import argparse
import json
import math
from pathlib import Path

import torch
from torchvision.utils import make_grid, save_image

from scripts.eval.eval_utils import (
    flatten_concept_index,
    make_flat_concept_labels,
    make_prefixed_artifact_path,
    unflatten_concept_index,
)

DEFAULT_BORDER_WIDTH = 6
DEFAULT_CONCEPT_PADDING = 2
DEFAULT_GLOBAL_PADDING = 12
DEFAULT_BORDER_CMAP = "tab20"
DEFAULT_FILENAME = "global_concept_topk_nested_gallery.png"
DEFAULT_BORDER_COLOR_MODE = "grouped"
DEFAULT_ORDERING = "clustered"
DEFAULT_GROUP_BOUNDARY_MODE = "none"
DEFAULT_GROUP_BOUNDARY_WIDTH = 3
DEFAULT_GROUP_BOUNDARY_DOT_SPACING = 12


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render a paper-style nested concept gallery from cached eval outputs."
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        required=True,
        help="Path to an eval_conditional_concept_generation output directory.",
    )
    parser.add_argument(
        "--out_path",
        type=Path,
        default=None,
        help=(
            "Optional output path for the rendered figure. "
            "Defaults to <output_dir>/images/global_concept_topk_nested_gallery.png."
        ),
    )
    parser.add_argument(
        "--topk_gallery_size",
        type=int,
        default=None,
        help="Optional cap on the number of cached top-k images shown per concept tile.",
    )
    parser.add_argument(
        "--concept_grid_shape",
        type=str,
        default=None,
        help="Optional rowsxcols shape for each concept tile, for example 2x5.",
    )
    parser.add_argument(
        "--global_grid_shape",
        type=str,
        default=None,
        help="Optional rowsxcols shape for the full nested gallery, for example 4x4.",
    )
    parser.add_argument(
        "--border_width",
        type=int,
        default=DEFAULT_BORDER_WIDTH,
        help="Border width in pixels around each concept tile.",
    )
    parser.add_argument(
        "--concept_padding",
        type=int,
        default=DEFAULT_CONCEPT_PADDING,
        help="Padding in pixels between images inside each concept tile.",
    )
    parser.add_argument(
        "--global_padding",
        type=int,
        default=DEFAULT_GLOBAL_PADDING,
        help="Padding in pixels between concept tiles.",
    )
    parser.add_argument(
        "--border_cmap",
        type=str,
        default=DEFAULT_BORDER_CMAP,
        help="Matplotlib colormap name used to assign concept and group colors.",
    )
    parser.add_argument(
        "--border_color_mode",
        type=str,
        default=DEFAULT_BORDER_COLOR_MODE,
        choices=("grouped", "concept"),
        help=(
            "How concept borders are colored. "
            "'grouped' uses one hue family per group; "
            "'concept' uses distinct colors per rendered concept."
        ),
    )
    parser.add_argument(
        "--ordering",
        type=str,
        default=DEFAULT_ORDERING,
        choices=("clustered", "grouped"),
        help=(
            "How to order concept tiles in the global gallery. "
            "'clustered' follows agglomerative clustering; "
            "'grouped' preserves the eval concept order grouped by group."
        ),
    )
    parser.add_argument(
        "--group_boundary_mode",
        type=str,
        default=DEFAULT_GROUP_BOUNDARY_MODE,
        choices=("none", "dotted"),
        help=(
            "Optional group-level outline overlay. "
            "'none' disables it; 'dotted' draws a dotted boundary per group "
            "when more than one group is present."
        ),
    )
    return parser.parse_args()


def get_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        raise RuntimeError("Matplotlib is required for gallery plotting.") from exc
    return plt


def get_scipy_cluster_tools():
    try:
        from scipy.cluster.hierarchy import dendrogram, linkage
        from scipy.spatial.distance import squareform
    except Exception as exc:
        raise RuntimeError("SciPy is required for concept clustering.") from exc
    return linkage, dendrogram, squareform


def parse_grid_shape_arg(raw_value, arg_name):
    if raw_value is None:
        return None

    value = str(raw_value).strip().lower().replace(" ", "")
    if not value:
        return None

    for separator in ("x", ","):
        if separator in value:
            parts = value.split(separator)
            break
    else:
        raise ValueError(f"{arg_name} must be formatted as rowsxcols, for example 2x5.")

    if len(parts) != 2:
        raise ValueError(f"{arg_name} must be formatted as rowsxcols, for example 2x5.")

    try:
        rows, cols = (int(part) for part in parts)
    except ValueError as exc:
        raise ValueError(f"{arg_name} must contain integer rows and columns.") from exc

    if rows <= 0 or cols <= 0:
        raise ValueError(f"{arg_name} must use positive rows and columns.")
    return rows, cols


def infer_grid_shape(num_items):
    if num_items <= 0:
        raise ValueError("num_items must be > 0.")

    cols = int(math.ceil(math.sqrt(num_items)))
    rows = int(math.ceil(float(num_items) / float(cols)))
    return rows, cols


def resolve_grid_shape(requested_shape, required_items, arg_name):
    if required_items <= 0:
        raise ValueError("required_items must be > 0.")

    rows, cols = requested_shape if requested_shape is not None else infer_grid_shape(required_items)
    if rows * cols < int(required_items):
        raise ValueError(
            f"{arg_name}={rows}x{cols} cannot fit {required_items} items. "
            f"Increase the grid size or reduce the number of displayed items."
        )
    return rows, cols


def get_concept_artifact_path(output_dir, group_idx, concept_idx, artifact_group, filename):
    return make_prefixed_artifact_path(
        output_dir,
        artifact_group,
        f"group_{group_idx}_concept_{concept_idx}",
        filename,
    )


def get_global_artifact_path(output_dir, artifact_group, filename):
    path = output_dir / str(artifact_group) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def load_run_config(output_dir):
    path = output_dir / "summaries" / "concept_generation_config.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing eval config summary: {path}")
    with open(path, "r") as f:
        return json.load(f), path


def load_distance_matrix(output_dir):
    path = output_dir / "tensors" / "global_concept_distance_matrix.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing cached global concept distance matrix: {path}")

    distance_matrix = torch.load(path, map_location="cpu")
    if not torch.is_tensor(distance_matrix):
        raise ValueError(f"Expected a tensor at {path}.")
    if distance_matrix.dim() != 2 or distance_matrix.size(0) != distance_matrix.size(1):
        raise ValueError(f"Expected a square distance matrix at {path}.")
    return distance_matrix.detach().cpu().float(), path


def load_topk_gallery_samples(output_dir, group_idx, concept_idx):
    path = get_concept_artifact_path(
        output_dir,
        group_idx,
        concept_idx,
        "tensors",
        "topk_gallery_samples.pt",
    )
    if not path.exists():
        raise FileNotFoundError(
            "Missing cached top-k gallery samples. "
            f"Expected {path}. Rerun eval_conditional_concept_generation.py to cache them."
        )

    samples = torch.load(path, map_location="cpu")
    if not torch.is_tensor(samples):
        raise ValueError(f"Expected a tensor at {path}.")
    if samples.dim() != 4:
        raise ValueError(f"Expected top-k gallery samples with shape [B, C, H, W] at {path}.")
    return samples.detach().cpu().float()


def ensure_three_channel_image_batch(images):
    if images.dim() != 4:
        raise ValueError("Expected image batch with shape [B, C, H, W].")

    images = images.detach().cpu().float().clamp(0.0, 1.0)
    if images.size(1) == 1:
        return images.repeat(1, 3, 1, 1)
    if images.size(1) == 3:
        return images
    raise ValueError(f"Unsupported image channel count for gallery export: {images.size(1)}")


def pad_image_batch(images, target_count, fill_value=1.0):
    if images.dim() != 4:
        raise ValueError("Expected image batch with shape [B, C, H, W].")
    if target_count <= 0:
        raise ValueError("target_count must be > 0.")

    if images.size(0) >= int(target_count):
        return images[: int(target_count)]

    pad = torch.full(
        (
            int(target_count) - images.size(0),
            images.size(1),
            images.size(2),
            images.size(3),
        ),
        float(fill_value),
        dtype=images.dtype,
    )
    return torch.cat([images, pad], dim=0)


def add_color_border(image, color, border_width):
    if image.dim() != 3:
        raise ValueError("Expected image tensor with shape [C, H, W].")
    if border_width < 0:
        raise ValueError("border_width must be >= 0.")
    if int(border_width) == 0:
        return image

    border_color = image.new_tensor(color, dtype=image.dtype).view(image.size(0), 1, 1)
    bordered = border_color.expand(
        image.size(0),
        image.size(1) + 2 * int(border_width),
        image.size(2) + 2 * int(border_width),
    ).clone()
    bordered[
        :,
        int(border_width) : int(border_width) + image.size(1),
        int(border_width) : int(border_width) + image.size(2),
    ] = image
    return bordered


def make_distinct_border_colors(num_colors, cmap_name):
    if num_colors <= 0:
        return []

    plt = get_pyplot()
    cmap = plt.get_cmap(cmap_name)
    if num_colors == 1:
        positions = [0.5]
    else:
        positions = [float(idx) / float(num_colors - 1) for idx in range(num_colors)]

    colors = []
    for position in positions:
        rgba = cmap(position)
        colors.append(tuple(float(channel) for channel in rgba[:3]))
    return colors


def blend_color(color, target_color, amount):
    amount = max(0.0, min(1.0, float(amount)))
    return tuple(
        (1.0 - amount) * float(channel) + amount * float(target_channel)
        for channel, target_channel in zip(color, target_color)
    )


def make_group_base_colors(group_indices, cmap_name):
    unique_group_indices = sorted(set(int(group_idx) for group_idx in group_indices))
    base_colors = make_distinct_border_colors(len(unique_group_indices), cmap_name)
    return {
        int(group_idx): color for group_idx, color in zip(unique_group_indices, base_colors)
    }


def make_group_family_border_colors(ordered_indices, concepts_per_group, group_base_colors):
    selected_concepts_by_group = {}
    for flat_idx in ordered_indices:
        group_idx, concept_idx = unflatten_concept_index(int(flat_idx), int(concepts_per_group))
        selected_concepts_by_group.setdefault(int(group_idx), set()).add(int(concept_idx))

    concept_rank_by_group = {}
    concept_count_by_group = {}
    for group_idx, concept_indices in selected_concepts_by_group.items():
        sorted_concepts = sorted(int(concept_idx) for concept_idx in concept_indices)
        concept_rank_by_group[int(group_idx)] = {
            int(concept_idx): rank for rank, concept_idx in enumerate(sorted_concepts)
        }
        concept_count_by_group[int(group_idx)] = int(len(sorted_concepts))

    border_colors = []
    for flat_idx in ordered_indices:
        group_idx, concept_idx = unflatten_concept_index(int(flat_idx), int(concepts_per_group))
        group_idx = int(group_idx)
        concept_idx = int(concept_idx)
        base_color = group_base_colors[group_idx]
        count = concept_count_by_group[group_idx]
        if count <= 1:
            border_colors.append(base_color)
            continue

        rank = concept_rank_by_group[group_idx][concept_idx]
        position = float(rank) / float(count - 1)
        centered = 2.0 * position - 1.0
        if centered < 0.0:
            border_colors.append(blend_color(base_color, (0.0, 0.0, 0.0), 0.18 * abs(centered)))
        else:
            border_colors.append(blend_color(base_color, (1.0, 1.0, 1.0), 0.18 * centered))
    return border_colors


def resolve_border_colors(ordered_indices, ordered_group_indices, concepts_per_group, cmap_name, color_mode):
    group_base_colors = make_group_base_colors(ordered_group_indices, cmap_name)
    if color_mode == "grouped":
        concept_border_colors = make_group_family_border_colors(
            ordered_indices,
            concepts_per_group,
            group_base_colors,
        )
    elif color_mode == "concept":
        concept_border_colors = make_distinct_border_colors(len(ordered_indices), cmap_name)
    else:
        raise ValueError(f"Unsupported border_color_mode: {color_mode}")

    group_boundary_colors = {
        int(group_idx): blend_color(color, (0.0, 0.0, 0.0), 0.20)
        for group_idx, color in group_base_colors.items()
    }
    return concept_border_colors, group_boundary_colors


def run_concept_agglomerative_clustering(distance_matrix, linkage_name):
    linkage_fn, _, squareform_fn = get_scipy_cluster_tools()
    distance_array = distance_matrix.detach().cpu().numpy().astype("float64", copy=True)
    distance_array = 0.5 * (distance_array + distance_array.T)
    distance_array[range(distance_array.shape[0]), range(distance_array.shape[0])] = 0.0
    condensed_distance = squareform_fn(distance_array, checks=False)
    return linkage_fn(condensed_distance, method=linkage_name)


def compute_ordered_indices(distance_matrix, linkage_name):
    if distance_matrix.size(0) == 1:
        return [0]
    linkage_matrix = run_concept_agglomerative_clustering(distance_matrix, linkage_name)
    _, dendrogram_fn, _ = get_scipy_cluster_tools()
    return [int(flat_idx) for flat_idx in dendrogram_fn(linkage_matrix, no_plot=True)["leaves"]]


def compute_grouped_indices(run_config):
    num_groups = int(run_config["num_groups"])
    concepts_per_group = int(run_config["concepts_per_group"])
    target_group_indices = run_config.get("target_group_indices")
    target_concept_indices = run_config.get("target_concept_indices")
    if target_group_indices is None:
        target_group_indices = list(range(num_groups))
    if target_concept_indices is None:
        target_concept_indices = list(range(concepts_per_group))

    ordered_indices = []
    for group_idx in target_group_indices:
        for concept_idx in target_concept_indices:
            ordered_indices.append(
                int(flatten_concept_index(int(group_idx), int(concept_idx), concepts_per_group))
            )
    return ordered_indices


def draw_dot(image, center_y, center_x, dot_size, color):
    if image.dim() != 3:
        raise ValueError("Expected image tensor with shape [C, H, W].")
    if dot_size <= 0:
        raise ValueError("dot_size must be > 0.")

    height = int(image.size(1))
    width = int(image.size(2))
    radius = int(dot_size) // 2
    top = max(0, int(center_y) - radius)
    left = max(0, int(center_x) - radius)
    bottom = min(height, top + int(dot_size))
    right = min(width, left + int(dot_size))
    if top >= bottom or left >= right:
        return

    dot_color = image.new_tensor(color, dtype=image.dtype).view(image.size(0), 1, 1)
    image[:, top:bottom, left:right] = dot_color


def draw_dotted_horizontal_line(image, y, x0, x1, dot_size, dot_spacing, color):
    start = int(min(x0, x1))
    end = int(max(x0, x1))
    for x in range(start, end + 1, int(dot_spacing)):
        draw_dot(image, int(y), x, int(dot_size), color)
    draw_dot(image, int(y), end, int(dot_size), color)


def draw_dotted_vertical_line(image, x, y0, y1, dot_size, dot_spacing, color):
    start = int(min(y0, y1))
    end = int(max(y0, y1))
    for y in range(start, end + 1, int(dot_spacing)):
        draw_dot(image, y, int(x), int(dot_size), color)
    draw_dot(image, end, int(x), int(dot_size), color)


def add_group_boundaries(
    gallery,
    ordered_group_indices,
    group_boundary_colors,
    group_boundary_mode,
    global_grid_cols,
    tile_height,
    tile_width,
    global_padding,
    border_width,
):
    if gallery.dim() != 3:
        raise ValueError("Expected gallery tensor with shape [C, H, W].")
    if str(group_boundary_mode) == "none":
        return gallery

    unique_groups = sorted(set(int(group_idx) for group_idx in ordered_group_indices))
    if len(unique_groups) <= 1:
        return gallery

    positions_by_group = {}
    for tile_idx, group_idx in enumerate(ordered_group_indices):
        row = int(tile_idx) // int(global_grid_cols)
        col = int(tile_idx) % int(global_grid_cols)
        positions_by_group.setdefault(int(group_idx), set()).add((row, col))

    outlined = gallery.clone()
    dot_size = max(int(DEFAULT_GROUP_BOUNDARY_WIDTH), int(border_width))
    dot_spacing = max(int(DEFAULT_GROUP_BOUNDARY_DOT_SPACING), 2 * int(dot_size))
    padding = int(global_padding)
    tile_height = int(tile_height)
    tile_width = int(tile_width)

    for group_idx, positions in positions_by_group.items():
        group_color = group_boundary_colors[int(group_idx)]
        for row, col in positions:
            top = padding + int(row) * (tile_height + padding)
            left = padding + int(col) * (tile_width + padding)
            bottom = top + tile_height - 1
            right = left + tile_width - 1

            if (row - 1, col) not in positions:
                draw_dotted_horizontal_line(outlined, top, left, right, dot_size, dot_spacing, group_color)
            if (row + 1, col) not in positions:
                draw_dotted_horizontal_line(
                    outlined,
                    bottom,
                    left,
                    right,
                    dot_size,
                    dot_spacing,
                    group_color,
                )
            if (row, col - 1) not in positions:
                draw_dotted_vertical_line(outlined, left, top, bottom, dot_size, dot_spacing, group_color)
            if (row, col + 1) not in positions:
                draw_dotted_vertical_line(
                    outlined,
                    right,
                    top,
                    bottom,
                    dot_size,
                    dot_spacing,
                    group_color,
                )

    return outlined


def collect_cached_concept_rows(output_dir, run_config):
    num_groups = int(run_config["num_groups"])
    concepts_per_group = int(run_config["concepts_per_group"])
    target_group_indices = run_config.get("target_group_indices")
    target_concept_indices = run_config.get("target_concept_indices")
    if target_group_indices is None:
        target_group_indices = list(range(num_groups))
    if target_concept_indices is None:
        target_concept_indices = list(range(concepts_per_group))

    concept_rows_by_flat_idx = {}
    for group_idx in target_group_indices:
        for concept_idx in target_concept_indices:
            flat_idx = flatten_concept_index(group_idx, concept_idx, concepts_per_group)
            concept_rows_by_flat_idx[int(flat_idx)] = load_topk_gallery_samples(
                output_dir,
                int(group_idx),
                int(concept_idx),
            )
    return concept_rows_by_flat_idx


def save_nested_gallery(
    out_path,
    ordered_indices,
    ordered_group_indices,
    concepts_per_group,
    concept_rows_by_flat_idx,
    topk_gallery_size,
    concept_grid_shape,
    global_grid_shape,
    concept_padding,
    global_padding,
    border_width,
    border_cmap,
    border_color_mode,
    group_boundary_mode,
):
    if not ordered_indices:
        raise ValueError("ordered_indices must contain at least one concept.")
    if topk_gallery_size <= 0:
        raise ValueError("topk_gallery_size must be > 0.")
    if concept_padding < 0:
        raise ValueError("concept_padding must be >= 0.")
    if global_padding < 0:
        raise ValueError("global_padding must be >= 0.")
    if border_width < 0:
        raise ValueError("border_width must be >= 0.")

    concept_grid_rows, concept_grid_cols = resolve_grid_shape(
        concept_grid_shape,
        int(topk_gallery_size),
        "--concept_grid_shape",
    )
    global_grid_rows, global_grid_cols = resolve_grid_shape(
        global_grid_shape,
        len(ordered_indices),
        "--global_grid_shape",
    )
    concept_tile_capacity = concept_grid_rows * concept_grid_cols
    global_tile_capacity = global_grid_rows * global_grid_cols

    concept_border_colors, group_boundary_colors = resolve_border_colors(
        ordered_indices,
        ordered_group_indices,
        concepts_per_group,
        border_cmap,
        border_color_mode,
    )
    concept_tiles = []
    for flat_idx, border_color in zip(ordered_indices, concept_border_colors):
        if flat_idx not in concept_rows_by_flat_idx:
            raise KeyError(f"Missing cached top-k gallery samples for concept index {flat_idx}.")

        row_samples = ensure_three_channel_image_batch(concept_rows_by_flat_idx[flat_idx])
        row_samples = row_samples[: int(topk_gallery_size)]
        row_samples = pad_image_batch(row_samples, concept_tile_capacity, fill_value=1.0)
        concept_tile = make_grid(
            row_samples,
            nrow=int(concept_grid_cols),
            padding=int(concept_padding),
            pad_value=1.0,
        )
        concept_tiles.append(add_color_border(concept_tile, border_color, int(border_width)))

    blank_tile = torch.ones_like(concept_tiles[0])
    while len(concept_tiles) < global_tile_capacity:
        concept_tiles.append(blank_tile.clone())

    gallery = make_grid(
        torch.stack(concept_tiles, dim=0),
        nrow=int(global_grid_cols),
        padding=int(global_padding),
        pad_value=1.0,
    )
    gallery = add_group_boundaries(
        gallery,
        ordered_group_indices,
        group_boundary_colors,
        group_boundary_mode,
        global_grid_cols=int(global_grid_cols),
        tile_height=int(concept_tiles[0].size(1)),
        tile_width=int(concept_tiles[0].size(2)),
        global_padding=int(global_padding),
        border_width=int(border_width),
    )
    save_image(gallery, out_path)
    applied_group_boundary_mode = (
        str(group_boundary_mode)
        if len(set(int(group_idx) for group_idx in ordered_group_indices)) > 1
        else "none"
    )
    return {
        "concept_grid_shape": [int(concept_grid_rows), int(concept_grid_cols)],
        "global_grid_shape": [int(global_grid_rows), int(global_grid_cols)],
        "num_rendered_concepts": int(len(ordered_indices)),
        "num_rendered_groups": int(len(set(int(group_idx) for group_idx in ordered_group_indices))),
        "topk_gallery_size": int(topk_gallery_size),
        "border_width": int(border_width),
        "concept_padding": int(concept_padding),
        "global_padding": int(global_padding),
        "border_cmap": str(border_cmap),
        "border_color_mode": str(border_color_mode),
        "group_boundary_mode": str(applied_group_boundary_mode),
        "group_boundary_style": str(applied_group_boundary_mode),
    }


def save_gallery_metadata(output_dir, out_path, ordered_indices, run_config, render_config):
    concepts_per_group = int(run_config["concepts_per_group"])
    num_groups = int(run_config["num_groups"])
    concept_labels = make_flat_concept_labels(num_groups, concepts_per_group)

    ordered_concepts = []
    for flat_idx in ordered_indices:
        group_idx, concept_idx = unflatten_concept_index(flat_idx, concepts_per_group)
        ordered_concepts.append(
            {
                "flat_idx": int(flat_idx),
                "group_idx": int(group_idx),
                "concept_idx": int(concept_idx),
                "label": concept_labels[int(flat_idx)],
            }
        )

    metadata = {
        "output_path": str(out_path),
        "ordered_concepts": ordered_concepts,
    }
    metadata.update(render_config)

    metadata_path = get_global_artifact_path(
        output_dir,
        "summaries",
        "global_concept_topk_nested_gallery_metadata.json",
    )
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    return metadata_path


def main():
    args = parse_args()
    if args.border_width < 0:
        raise ValueError("border_width must be >= 0.")
    if args.concept_padding < 0:
        raise ValueError("concept_padding must be >= 0.")
    if args.global_padding < 0:
        raise ValueError("global_padding must be >= 0.")
    if args.topk_gallery_size is not None and args.topk_gallery_size <= 0:
        raise ValueError("topk_gallery_size must be > 0.")

    concept_grid_shape = parse_grid_shape_arg(args.concept_grid_shape, "--concept_grid_shape")
    global_grid_shape = parse_grid_shape_arg(args.global_grid_shape, "--global_grid_shape")

    run_config, _ = load_run_config(args.output_dir)
    distance_matrix, _ = load_distance_matrix(args.output_dir)
    concept_rows_by_flat_idx = collect_cached_concept_rows(args.output_dir, run_config)
    if args.ordering == "grouped":
        ordered_indices = compute_grouped_indices(run_config)
    else:
        ordered_indices = compute_ordered_indices(
            distance_matrix,
            linkage_name=str(run_config.get("global_clustering_linkage", "average")),
        )
    ordered_indices = [flat_idx for flat_idx in ordered_indices if flat_idx in concept_rows_by_flat_idx]
    if not ordered_indices:
        raise RuntimeError("No cached top-k concept rows were found to plot.")
    concepts_per_group = int(run_config["concepts_per_group"])
    ordered_group_indices = [
        int(unflatten_concept_index(flat_idx, concepts_per_group)[0]) for flat_idx in ordered_indices
    ]

    default_gallery_size = int(run_config.get("topk_gallery_size", 0))
    if default_gallery_size <= 0:
        default_gallery_size = int(next(iter(concept_rows_by_flat_idx.values())).size(0))
    topk_gallery_size = int(args.topk_gallery_size or default_gallery_size)

    out_path = (
        args.out_path
        if args.out_path is not None
        else get_global_artifact_path(args.output_dir, "images", DEFAULT_FILENAME)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    render_config = save_nested_gallery(
        out_path,
        ordered_indices,
        ordered_group_indices,
        concepts_per_group,
        concept_rows_by_flat_idx,
        topk_gallery_size,
        concept_grid_shape=concept_grid_shape,
        global_grid_shape=global_grid_shape,
        concept_padding=args.concept_padding,
        global_padding=args.global_padding,
        border_width=args.border_width,
        border_cmap=args.border_cmap,
        border_color_mode=args.border_color_mode,
        group_boundary_mode=args.group_boundary_mode,
    )
    render_config["ordering"] = str(args.ordering)
    save_gallery_metadata(args.output_dir, out_path, ordered_indices, run_config, render_config)


if __name__ == "__main__":
    main()
