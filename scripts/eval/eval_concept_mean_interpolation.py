#!/usr/bin/env python3
import argparse
import csv
import json
from pathlib import Path

import torch

from scripts.eval.eval_utils import (
    LABEL_KEYS,
    ensure_bchw,
    get_eval_ema_scope,
    get_class_names,
    get_model_device,
    load_datamodule,
    load_model_from_config,
    set_deterministic,
    to_unit_range,
)

DEFAULT_CELEBA_ATTRIBUTES = (
    "Eyeglasses",
    "Wearing_Hat",
    "Bangs",
    "Blond_Hair",
    "Black_Hair",
    "Brown_Hair",
    "Gray_Hair",
    "Male",
    "Young",
    "Heavy_Makeup",
    "Mustache",
    "No_Beard",
    "Wavy_Hair",
    "Straight_Hair",
    "Pale_Skin",
    "Mouth_Slightly_Open",
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Qualitative interpolation between two inferred posterior-mean concept distributions."
    )
    parser.add_argument("--config", type=Path, required=True, help="Path to model config YAML.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to Lightning checkpoint.")
    parser.add_argument("--outdir", type=Path, required=True, help="Output directory.")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val", "test"])
    parser.add_argument(
        "--source_indices",
        type=str,
        default=None,
        help="Comma-separated pair of dataset indices in the chosen split, e.g. 12,345.",
    )
    parser.add_argument(
        "--source_pairs",
        type=str,
        default=None,
        help="Semicolon-separated source pairs, e.g. '12,345;67,890'. Overrides auto pair selection.",
    )
    parser.add_argument(
        "--num_pairs",
        type=int,
        default=6,
        help="Number of automatically selected pairs when no source pair is given.",
    )
    parser.add_argument(
        "--auto_pair_candidates",
        type=int,
        default=0,
        help="Candidate prefix for automatic pair selection. Use 0 to sample from the whole split.",
    )
    parser.add_argument(
        "--pair_selection",
        type=str,
        default="random",
        choices=["random", "farthest", "same_class", "label_pairs", "attribute_pairs"],
        help="Automatic pair selection strategy when no source pair is given.",
    )
    parser.add_argument(
        "--label_pairs",
        type=str,
        default=None,
        help=(
            "Semicolon-separated label pairs for --pair_selection label_pairs, "
            "e.g. 'automobile:truck;cat:dog'. Labels may be class names or integer ids."
        ),
    )
    parser.add_argument(
        "--attribute_pairs",
        type=str,
        default=None,
        help=(
            "Comma- or semicolon-separated binary attribute names for "
            "--pair_selection attribute_pairs. Defaults to a visible CelebA attribute list."
        ),
    )
    parser.add_argument("--num_steps", type=int, default=17, help="Number of interpolation points.")
    parser.add_argument(
        "--num_samples_per_step",
        type=int,
        default=1,
        help="Rows to generate. Each row uses one fixed noise seed across all interpolation steps.",
    )
    parser.add_argument("--num_trace_concepts", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for auto-pair inference.")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--generation_seed", type=int, default=None)
    parser.add_argument("--use_ddim", dest="use_ddim", action="store_true", default=True)
    parser.add_argument("--use_ddpm", dest="use_ddim", action="store_false")
    parser.add_argument("--num_ddim_steps", type=int, default=50)
    parser.add_argument("--ddim_eta", type=float, default=0.0)
    parser.add_argument("--shared_noise", dest="shared_noise", action="store_true", default=True)
    parser.add_argument("--independent_noise", dest="shared_noise", action="store_false")
    parser.add_argument("--no_ema", action="store_true", help="Disable EMA weights for generation.")
    return parser.parse_args()


def parse_source_indices(value):
    if value is None:
        return None
    indices = [int(x) for x in value.split(",") if x.strip()]
    if len(indices) != 2:
        raise ValueError("--source_indices must contain exactly two comma-separated indices.")
    return indices


def parse_source_pairs(source_indices, source_pairs):
    if source_indices is not None and source_pairs is not None:
        raise ValueError("Use only one of --source_indices or --source_pairs.")
    if source_pairs is None:
        pair = parse_source_indices(source_indices)
        return None if pair is None else [pair]

    pairs = []
    for raw_pair in source_pairs.split(";"):
        raw_pair = raw_pair.strip()
        if not raw_pair:
            continue
        pair = parse_source_indices(raw_pair)
        pairs.append(pair)
    if not pairs:
        raise ValueError("--source_pairs did not contain any valid pairs.")
    return pairs


def item_image_to_chw(item):
    if isinstance(item, dict):
        image = item.get("image")
    elif isinstance(item, (tuple, list)) and item:
        image = item[0]
    else:
        image = None
    if image is None:
        raise KeyError("Dataset item does not contain an image.")
    if not torch.is_tensor(image):
        image = torch.as_tensor(image)
    image = image.float()
    if image.dim() != 3:
        raise ValueError("Expected a 3D image tensor.")
    if image.size(0) in (1, 3):
        return image
    if image.size(-1) in (1, 3):
        return image.permute(2, 0, 1).contiguous()
    raise ValueError("Could not infer image channel dimension.")


def item_label(item):
    if isinstance(item, dict):
        for key in LABEL_KEYS:
            if key in item:
                value = item[key]
                if torch.is_tensor(value):
                    return int(value.item())
                return int(value)
    elif isinstance(item, (tuple, list)) and len(item) > 1:
        value = item[1]
        if torch.is_tensor(value):
            return int(value.item())
        return int(value)
    return None


def get_candidate_labels(dataset, candidate_count):
    candidate_count = resolve_candidate_count(dataset, candidate_count)
    candidates = [dataset]
    current = getattr(dataset, "dataset", None)
    while current is not None and current not in candidates:
        candidates.append(current)
        current = getattr(current, "dataset", None)

    for current in candidates:
        column_names = getattr(current, "column_names", None)
        if column_names is None:
            continue
        for key in LABEL_KEYS:
            if key in column_names:
                return [int(value) for value in list(current[key])[:candidate_count]]

    return [item_label(dataset[index]) for index in range(candidate_count)]


def iter_dataset_chain(dataset):
    current = dataset
    seen = set()
    while current is not None and id(current) not in seen:
        yield current
        seen.add(id(current))
        current = getattr(current, "dataset", None)


def normalize_attribute_token(value):
    return str(value).strip().lower().replace("-", "_").replace(" ", "_")


def get_attribute_names(dataset):
    for current in iter_dataset_chain(dataset):
        attr_names = getattr(current, "attr_names", None)
        if attr_names is None:
            continue
        names = tuple(str(name).strip() for name in attr_names if str(name).strip())
        if names:
            return names
    raise ValueError("Could not infer binary attribute names from this dataset.")


def parse_attribute_names(attribute_pairs, available_attributes):
    if attribute_pairs is None:
        requested = DEFAULT_CELEBA_ATTRIBUTES
    else:
        requested = [
            part.strip()
            for chunk in attribute_pairs.split(";")
            for part in chunk.split(",")
            if part.strip()
        ]
    if not requested:
        raise ValueError("--attribute_pairs did not contain any valid attribute names.")

    normalized_to_name = {normalize_attribute_token(name): name for name in available_attributes}
    selected = []
    missing = []
    for token in requested:
        name = normalized_to_name.get(normalize_attribute_token(token))
        if name is None:
            missing.append(token)
            continue
        if name not in selected:
            selected.append(name)
    if missing:
        raise ValueError(
            f"Unknown attributes requested: {missing}. Available attributes: {list(available_attributes)}"
        )
    if not selected:
        raise ValueError("No requested attributes are available.")
    return selected


def get_candidate_attribute_values(dataset, attr_name, candidate_count):
    candidate_count = resolve_candidate_count(dataset, candidate_count)
    subset_indices = getattr(dataset, "subset_indices", None)

    for current in iter_dataset_chain(dataset):
        attr_names = getattr(current, "attr_names", None)
        if attr_names is None or attr_name not in attr_names:
            continue
        attr_idx = list(attr_names).index(attr_name)
        for owner in (current, getattr(current, "dataset", None)):
            attr_table = getattr(owner, "attr", None)
            if attr_table is None:
                continue
            attr_table = torch.as_tensor(attr_table, dtype=torch.long)
            if subset_indices is not None and attr_table.size(0) > int(subset_indices.max().item()):
                attr_table = attr_table[subset_indices]
            return [int(value) for value in attr_table[:candidate_count, attr_idx].tolist()]

    values = []
    for index in range(candidate_count):
        item = dataset[index]
        if not isinstance(item, dict) or attr_name not in item:
            raise ValueError(f"Dataset items do not expose attribute {attr_name!r}.")
        values.append(int(item[attr_name]))
    return values


@torch.no_grad()
def infer_alpha_and_mean(model, images):
    device = get_model_device(model)
    images = ensure_bchw(images).to(device)
    _, concept_logits = model.concept_classifier(images)
    group_logits = model._reshape_concept_groups(concept_logits)
    alpha = model._posterior_alpha(group_logits)
    mean = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return alpha.detach().cpu(), mean.detach().cpu(), group_logits.detach().cpu()


def infer_candidate_means(model, dataset, candidate_count, batch_size):
    candidate_count = resolve_candidate_count(dataset, candidate_count)
    if candidate_count < 2:
        raise ValueError("Need at least two candidate samples to choose an interpolation pair.")

    images = []
    labels = []
    for index in range(candidate_count):
        item = dataset[index]
        images.append(item_image_to_chw(item))
        labels.append(item_label(item))

    mean_batches = []
    for start in range(0, candidate_count, batch_size):
        batch = torch.stack(images[start:start + batch_size], dim=0)
        _, means, _ = infer_alpha_and_mean(model, batch)
        mean_batches.append(means)
    means = torch.cat(mean_batches, dim=0)
    return means, labels


def resolve_candidate_count(dataset, candidate_count):
    candidate_count = int(candidate_count)
    if candidate_count <= 0:
        return len(dataset)
    return min(candidate_count, len(dataset))


def choose_random_pairs(dataset, candidate_count, num_pairs, seed):
    candidate_count = resolve_candidate_count(dataset, candidate_count)
    if candidate_count < 2:
        raise ValueError("Need at least two candidate samples to choose random pairs.")

    requested_pairs = max(1, int(num_pairs))
    generator = torch.Generator().manual_seed(int(seed))
    if candidate_count >= 2 * requested_pairs:
        indices = torch.randperm(candidate_count, generator=generator)[: 2 * requested_pairs].tolist()
        return [[int(indices[2 * idx]), int(indices[2 * idx + 1])] for idx in range(requested_pairs)]

    pairs = []
    for _ in range(requested_pairs):
        pair = torch.randperm(candidate_count, generator=generator)[:2].tolist()
        pairs.append([int(pair[0]), int(pair[1])])
    return pairs


def choose_same_class_pairs(dataset, candidate_count, num_pairs, seed):
    labels = get_candidate_labels(dataset, candidate_count)
    label_to_indices = {}
    for index, label in enumerate(labels):
        if label is None:
            continue
        label_to_indices.setdefault(int(label), []).append(index)

    eligible_labels = [label for label, indices in label_to_indices.items() if len(indices) >= 2]
    if not eligible_labels:
        raise ValueError("Could not find any labels with at least two candidate samples.")

    generator = torch.Generator().manual_seed(int(seed))
    requested_pairs = max(1, int(num_pairs))
    selected = []
    selected_keys = set()
    attempts = 0
    while len(selected) < requested_pairs and attempts < requested_pairs * 100:
        attempts += 1
        label = eligible_labels[int(torch.randint(len(eligible_labels), (1,), generator=generator).item())]
        pool = label_to_indices[label]
        positions = torch.randperm(len(pool), generator=generator)[:2].tolist()
        pair = [int(pool[positions[0]]), int(pool[positions[1]])]
        key = tuple(pair)
        if key in selected_keys:
            continue
        selected.append(pair)
        selected_keys.add(key)
    if len(selected) < requested_pairs:
        raise ValueError(f"Only selected {len(selected)} same-class pairs.")
    return selected


def label_token_to_id(token, class_names):
    token = str(token).strip()
    if not token:
        raise ValueError("Empty label token.")
    try:
        return int(token)
    except ValueError:
        pass
    if class_names is None:
        raise ValueError(f"Label {token!r} is not an integer and class names are unavailable.")
    token_lower = token.lower()
    for label_idx, class_name in enumerate(class_names):
        if str(class_name).lower() == token_lower:
            return int(label_idx)
    raise ValueError(f"Unknown class label {token!r}.")


def parse_label_pair_ids(label_pairs, class_names):
    if label_pairs is None:
        if class_names is None:
            raise ValueError("--label_pairs is required when class names are unavailable.")
        available = {str(name).lower() for name in class_names}
        default_pairs = [
            ("automobile", "truck"),
            ("cat", "dog"),
            ("deer", "horse"),
            ("airplane", "ship"),
        ]
        pairs = [pair for pair in default_pairs if pair[0] in available and pair[1] in available]
        if not pairs:
            raise ValueError("--label_pairs is required for this dataset.")
    else:
        pairs = []
        for raw_pair in label_pairs.split(";"):
            raw_pair = raw_pair.strip()
            if not raw_pair:
                continue
            parts = [part.strip() for part in raw_pair.split(":")]
            if len(parts) != 2:
                raise ValueError("Each --label_pairs entry must have form label_a:label_b.")
            pairs.append((parts[0], parts[1]))
        if not pairs:
            raise ValueError("--label_pairs did not contain any valid label pairs.")
    return [
        (label_token_to_id(label_a, class_names), label_token_to_id(label_b, class_names))
        for label_a, label_b in pairs
    ]


def choose_label_pairs(dataset, candidate_count, num_pairs, seed, class_names, label_pairs):
    labels = get_candidate_labels(dataset, candidate_count)
    label_to_indices = {}
    for index, label in enumerate(labels):
        if label is None:
            continue
        label_to_indices.setdefault(int(label), []).append(index)

    requested_label_pairs = parse_label_pair_ids(label_pairs, class_names)
    eligible_pairs = [
        (label_a, label_b)
        for label_a, label_b in requested_label_pairs
        if label_a in label_to_indices and label_b in label_to_indices
    ]
    if not eligible_pairs:
        raise ValueError("None of the requested label pairs exist in the candidate set.")

    generator = torch.Generator().manual_seed(int(seed))
    requested_pairs = max(1, int(num_pairs))
    selected = []
    selected_keys = set()
    attempts = 0
    while len(selected) < requested_pairs and attempts < requested_pairs * 100:
        attempts += 1
        label_a, label_b = eligible_pairs[len(selected) % len(eligible_pairs)]
        pool_a = label_to_indices[label_a]
        pool_b = label_to_indices[label_b]
        idx_a = int(pool_a[int(torch.randint(len(pool_a), (1,), generator=generator).item())])
        idx_b = int(pool_b[int(torch.randint(len(pool_b), (1,), generator=generator).item())])
        if idx_a == idx_b:
            continue
        pair = [idx_a, idx_b]
        key = tuple(pair)
        if key in selected_keys:
            continue
        selected.append(pair)
        selected_keys.add(key)
    if len(selected) < requested_pairs:
        raise ValueError(f"Only selected {len(selected)} label-pair samples.")
    return selected


def choose_attribute_pairs(dataset, candidate_count, num_pairs, seed, attribute_pairs):
    candidate_count = resolve_candidate_count(dataset, candidate_count)
    available_attributes = get_attribute_names(dataset)
    requested_attributes = parse_attribute_names(attribute_pairs, available_attributes)
    generator = torch.Generator().manual_seed(int(seed))

    eligible = []
    for attr_name in requested_attributes:
        values = get_candidate_attribute_values(dataset, attr_name, candidate_count)
        negative_indices = [index for index, value in enumerate(values) if int(value) == 0]
        positive_indices = [index for index, value in enumerate(values) if int(value) == 1]
        if negative_indices and positive_indices:
            eligible.append((attr_name, negative_indices, positive_indices))
    if not eligible:
        raise ValueError("None of the requested attributes have both positive and negative samples.")

    requested_pairs = max(1, int(num_pairs))
    selected = []
    metadata = []
    selected_keys = set()
    attempts = 0
    while len(selected) < requested_pairs and attempts < requested_pairs * 200:
        attempts += 1
        attr_name, negative_indices, positive_indices = eligible[len(selected) % len(eligible)]
        idx_a = int(
            negative_indices[
                int(torch.randint(len(negative_indices), (1,), generator=generator).item())
            ]
        )
        idx_b = int(
            positive_indices[
                int(torch.randint(len(positive_indices), (1,), generator=generator).item())
            ]
        )
        if idx_a == idx_b:
            continue
        key = (attr_name, idx_a, idx_b)
        if key in selected_keys:
            continue
        selected.append([idx_a, idx_b])
        selected_keys.add(key)
        metadata.append(
            {
                "attribute": attr_name,
                "source_a_attribute_value": 0,
                "source_b_attribute_value": 1,
            }
        )
    if len(selected) < requested_pairs:
        raise ValueError(f"Only selected {len(selected)} attribute-pair samples.")
    return selected, metadata


def choose_auto_pairs(model, dataset, candidate_count, batch_size, num_pairs):
    candidate_count = resolve_candidate_count(dataset, candidate_count)
    means, labels = infer_candidate_means(model, dataset, candidate_count, batch_size)
    flat = means.reshape(candidate_count, -1)
    distances = torch.cdist(flat, flat)
    distances.fill_diagonal_(-1.0)

    rows, cols = torch.triu_indices(candidate_count, candidate_count, offset=1)
    scores = distances[rows, cols]
    order = torch.argsort(scores, descending=True)
    selected = []
    selected_keys = set()
    used_indices = set()
    requested_pairs = max(1, int(num_pairs))

    for allow_reused_source in (False, True):
        for order_idx in order.tolist():
            score = float(scores[order_idx].item())
            if score <= 0:
                break
            a = int(rows[order_idx].item())
            b = int(cols[order_idx].item())
            key = (a, b)
            if key in selected_keys:
                continue
            if not allow_reused_source and (a in used_indices or b in used_indices):
                continue
            selected.append([a, b])
            selected_keys.add(key)
            used_indices.update(key)
            if len(selected) >= requested_pairs:
                return selected

    if not selected:
        raise ValueError("Could not select any automatic source pairs.")
    return selected


def interpolate_means(mean_a, mean_b, num_steps):
    lambdas = torch.linspace(1.0, 0.0, steps=int(num_steps))
    codes = lambdas[:, None, None] * mean_a[None] + (1.0 - lambdas[:, None, None]) * mean_b[None]
    codes = codes / codes.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return lambdas, codes


@torch.no_grad()
def generate_interpolation_rows(model, codes, args, pair_idx=0):
    device = get_model_device(model)
    generation_seed = args.seed if args.generation_seed is None else args.generation_seed
    rows = []
    with get_eval_ema_scope(model, use_ema=not args.no_ema):
        for sample_idx in range(int(args.num_samples_per_step)):
            row = []
            for step_idx, code in enumerate(codes):
                seed = int(generation_seed) + int(pair_idx) * 10000 + sample_idx
                if args.shared_noise:
                    set_deterministic(seed)
                else:
                    set_deterministic(seed * 100000 + step_idx)
                sample = model.sample_from_concept_code(
                    code.unsqueeze(0).to(device),
                    return_intermediates=False,
                    verbose=False,
                    use_ddim=bool(args.use_ddim),
                    num_ddim_steps=int(args.num_ddim_steps),
                    ddim_eta=float(args.ddim_eta),
                )
                row.append(to_unit_range(sample.float()).detach().cpu()[0])
            rows.append(torch.stack(row, dim=0))
    return torch.stack(rows, dim=0)


def make_pair_prefix(pair_idx, source_pair):
    return f"pair_{int(pair_idx):02d}_idx_{int(source_pair[0])}_{int(source_pair[1])}"


def tensor_to_image_array(image):
    image = to_unit_range(image.detach().cpu()).clamp(0, 1)
    if image.size(0) == 1:
        return image.squeeze(0).numpy()
    return image.permute(1, 2, 0).numpy()


def save_axis_plot(path, source_a, source_b, generated, lambdas, labels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    num_rows = generated.size(0)
    num_steps = generated.size(1)
    num_cols = num_steps + 2
    fig_width = max(7.0, 1.15 * num_cols)
    fig_height = max(1.8, 1.45 * num_rows)
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(fig_width, fig_height), dpi=220)
    if num_rows == 1:
        axes = axes[None, :]

    titles = [labels["source_a"]]
    titles.extend([f"lambda={float(value):.2f}" for value in lambdas])
    titles.append(labels["source_b"])

    for row_idx in range(num_rows):
        row_images = [source_a] + [generated[row_idx, step_idx] for step_idx in range(num_steps)] + [source_b]
        for col_idx, image in enumerate(row_images):
            ax = axes[row_idx, col_idx]
            image_array = tensor_to_image_array(image)
            if image_array.ndim == 2:
                ax.imshow(image_array, cmap="gray", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(image_array)
            ax.set_axis_off()
            if row_idx == 0:
                ax.set_title(titles[col_idx], fontsize=7)
    fig.tight_layout(pad=0.35)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def save_contact_sheet(path, records, lambdas):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    row_specs = []
    for record in records:
        generated = record["generated"]
        for sample_idx in range(generated.size(0)):
            row_specs.append((record, sample_idx))

    num_rows = len(row_specs)
    num_steps = len(lambdas)
    num_cols = num_steps + 2
    fig_width = max(9.0, 0.9 * num_cols)
    fig_height = max(2.0, 1.05 * num_rows)
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(fig_width, fig_height), dpi=220)
    if num_rows == 1:
        axes = axes[None, :]

    titles = ["source A"]
    titles.extend([f"{float(value):.2f}" for value in lambdas])
    titles.append("source B")

    for row_idx, (record, sample_idx) in enumerate(row_specs):
        generated = record["generated"][sample_idx]
        source_images = record["source_images"]
        row_images = [source_images[0]] + [generated[step_idx] for step_idx in range(num_steps)] + [source_images[1]]
        for col_idx, image in enumerate(row_images):
            ax = axes[row_idx, col_idx]
            image_array = tensor_to_image_array(image)
            if image_array.ndim == 2:
                ax.imshow(image_array, cmap="gray", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(image_array)
            ax.set_axis_off()
            if row_idx == 0:
                ax.set_title(titles[col_idx], fontsize=7)
            if col_idx == 0:
                ax.text(
                    -0.05,
                    0.5,
                    record["row_label"],
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=7,
                )

    fig.tight_layout(pad=0.25)
    fig.subplots_adjust(left=0.12)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def save_probability_trace(path, codes, mean_a, mean_b, num_trace_concepts):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    num_steps, num_groups, concepts_per_group = codes.shape
    flat_codes = codes.reshape(num_steps, -1)
    flat_delta = (mean_a - mean_b).abs().reshape(-1)
    topk = min(int(num_trace_concepts), int(flat_delta.numel()))
    top_indices = torch.topk(flat_delta, k=topk).indices.tolist()
    x = list(range(num_steps))

    fig, ax = plt.subplots(figsize=(7.0, 3.0), dpi=220)
    for flat_idx in top_indices:
        group_idx = flat_idx // concepts_per_group
        concept_idx = flat_idx % concepts_per_group
        ax.plot(x, flat_codes[:, flat_idx].numpy(), marker="o", linewidth=1.1, label=f"g{group_idx}c{concept_idx}")
    ax.set_xlabel("interpolation step")
    ax.set_ylabel("posterior mean probability")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{value:.2f}" for value in torch.linspace(1.0, 0.0, num_steps)], rotation=45, ha="right")
    ax.legend(fontsize=7, ncol=2)
    ax.grid(alpha=0.25, linewidth=0.5)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def save_probability_csv(path, codes, lambdas):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    num_steps, num_groups, concepts_per_group = codes.shape
    for step_idx in range(num_steps):
        for group_idx in range(num_groups):
            for concept_idx in range(concepts_per_group):
                rows.append(
                    {
                        "step": step_idx,
                        "lambda": float(lambdas[step_idx].item()),
                        "group": group_idx,
                        "concept": concept_idx,
                        "probability": float(codes[step_idx, group_idx, concept_idx].item()),
                    }
                )
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "lambda", "group", "concept", "probability"])
        writer.writeheader()
        writer.writerows(rows)


def format_attribute_value(value):
    return "yes" if int(value) == 1 else "no"


def format_source_title(name, index, label, class_names, pair_metadata=None, source_key=None):
    if label is None:
        title = f"{name} idx={index}"
    elif class_names is not None and 0 <= int(label) < len(class_names):
        title = f"{name} idx={index} {class_names[int(label)]}"
    else:
        title = f"{name} idx={index} label={label}"
    if pair_metadata is not None and pair_metadata.get("attribute") and source_key is not None:
        value = pair_metadata.get(f"{source_key}_attribute_value")
        if value is not None:
            title = f"{title} {pair_metadata['attribute']}={format_attribute_value(value)}"
    return title


def format_class_name(label, class_names):
    if label is None:
        return None
    if class_names is not None and 0 <= int(label) < len(class_names):
        return class_names[int(label)]
    return None


def format_pair_label(pair_idx, source_pair, source_labels, class_names, pair_metadata=None):
    if pair_metadata is not None and pair_metadata.get("attribute"):
        attr_name = pair_metadata["attribute"]
        value_a = format_attribute_value(pair_metadata.get("source_a_attribute_value", 0))
        value_b = format_attribute_value(pair_metadata.get("source_b_attribute_value", 1))
        return f"pair {pair_idx:02d}: {source_pair[0]} -> {source_pair[1]} {attr_name} {value_a}->{value_b}"
    class_a = format_class_name(source_labels[0], class_names)
    class_b = format_class_name(source_labels[1], class_names)
    label_a = class_a if class_a is not None else str(source_labels[0])
    label_b = class_b if class_b is not None else str(source_labels[1])
    return f"pair {pair_idx:02d}: {source_pair[0]} {label_a} -> {source_pair[1]} {label_b}"


def main():
    args = parse_args()
    if args.num_steps < 2:
        raise ValueError("--num_steps must be at least 2.")
    if args.num_samples_per_step < 1:
        raise ValueError("--num_samples_per_step must be at least 1.")

    set_deterministic(args.seed)
    device = torch.device(args.device)
    model = load_model_from_config(args.config, args.ckpt, device)
    dataset, _ = load_datamodule(
        args.config,
        split=args.split,
        num_workers=args.num_workers,
        batch_size=args.batch_size,
        shuffle_override=False,
    )

    class_names = get_class_names(dataset)

    source_pairs = parse_source_pairs(args.source_indices, args.source_pairs)
    pair_metadata = None
    if source_pairs is None:
        if args.pair_selection == "random":
            source_pairs = choose_random_pairs(
                dataset,
                args.auto_pair_candidates,
                args.num_pairs,
                args.seed,
            )
        elif args.pair_selection == "same_class":
            source_pairs = choose_same_class_pairs(
                dataset,
                args.auto_pair_candidates,
                args.num_pairs,
                args.seed,
            )
        elif args.pair_selection == "label_pairs":
            source_pairs = choose_label_pairs(
                dataset,
                args.auto_pair_candidates,
                args.num_pairs,
                args.seed,
                class_names,
                args.label_pairs,
            )
        elif args.pair_selection == "attribute_pairs":
            source_pairs, pair_metadata = choose_attribute_pairs(
                dataset,
                args.auto_pair_candidates,
                args.num_pairs,
                args.seed,
                args.attribute_pairs,
            )
        else:
            source_pairs = choose_auto_pairs(
                model,
                dataset,
                args.auto_pair_candidates,
                args.batch_size,
                args.num_pairs,
            )
    if pair_metadata is None:
        pair_metadata = [{} for _ in source_pairs]
    for source_pair in source_pairs:
        for index in source_pair:
            if index < 0 or index >= len(dataset):
                raise ValueError(f"Source index {index} is out of range for split {args.split}.")

    images_dir = args.outdir / "images"
    tensors_dir = args.outdir / "tensors"
    summaries_dir = args.outdir / "summaries"
    csv_dir = args.outdir / "csv"
    for directory in (images_dir, tensors_dir, summaries_dir, csv_dir):
        directory.mkdir(parents=True, exist_ok=True)

    records = []
    lambdas = None
    for pair_idx, source_pair in enumerate(source_pairs):
        current_pair_metadata = pair_metadata[pair_idx]
        source_items = [dataset[index] for index in source_pair]
        source_images = torch.stack([item_image_to_chw(item) for item in source_items], dim=0)
        source_labels = [item_label(item) for item in source_items]
        source_alpha, source_mean, source_logits = infer_alpha_and_mean(model, source_images)
        lambdas, codes = interpolate_means(source_mean[0], source_mean[1], args.num_steps)
        generated = generate_interpolation_rows(model, codes, args, pair_idx=pair_idx)

        pair_prefix = make_pair_prefix(pair_idx, source_pair)
        axis_path = images_dir / f"{pair_prefix}_axis.png"
        trace_path = images_dir / f"{pair_prefix}_trace.png"
        save_axis_plot(
            axis_path,
            source_images[0],
            source_images[1],
            generated,
            lambdas,
            {
                "source_a": format_source_title(
                    "A",
                    source_pair[0],
                    source_labels[0],
                    class_names,
                    current_pair_metadata,
                    "source_a",
                ),
                "source_b": format_source_title(
                    "B",
                    source_pair[1],
                    source_labels[1],
                    class_names,
                    current_pair_metadata,
                    "source_b",
                ),
            },
        )
        save_probability_trace(trace_path, codes, source_mean[0], source_mean[1], args.num_trace_concepts)
        save_probability_csv(csv_dir / f"{pair_prefix}_probs.csv", codes, lambdas)

        records.append(
            {
                "pair_idx": pair_idx,
                "source_pair": [int(x) for x in source_pair],
                "source_labels": source_labels,
                "pair_metadata": current_pair_metadata,
                "source_class_names": [
                    format_class_name(label, class_names) for label in source_labels
                ],
                "source_images": source_images.detach().cpu(),
                "source_alpha": source_alpha,
                "source_mean": source_mean,
                "source_group_logits": source_logits,
                "interpolation_means": codes,
                "generated": generated,
                "axis_path": str(axis_path),
                "trace_path": str(trace_path),
                "row_label": format_pair_label(
                    pair_idx,
                    source_pair,
                    source_labels,
                    class_names,
                    current_pair_metadata,
                ),
            }
        )

    contact_sheet_path = images_dir / "concept_mean_interpolation_contact_sheet.png"
    save_contact_sheet(contact_sheet_path, records, lambdas)

    torch.save(
        {
            "source_pairs": torch.as_tensor([record["source_pair"] for record in records], dtype=torch.long),
            "source_labels": [record["source_labels"] for record in records],
            "source_class_names": [record["source_class_names"] for record in records],
            "pair_metadata": [record["pair_metadata"] for record in records],
            "source_images": torch.stack([record["source_images"] for record in records], dim=0),
            "source_alpha": torch.stack([record["source_alpha"] for record in records], dim=0),
            "source_mean": torch.stack([record["source_mean"] for record in records], dim=0),
            "source_group_logits": torch.stack([record["source_group_logits"] for record in records], dim=0),
            "lambdas": lambdas,
            "interpolation_means": torch.stack([record["interpolation_means"] for record in records], dim=0),
            "generated_images": torch.stack([record["generated"] for record in records], dim=0),
        },
        tensors_dir / "concept_mean_interpolation_payload.pt",
    )
    with open(summaries_dir / "concept_mean_interpolation_config.json", "w") as f:
        json.dump(
            {
                "config": str(args.config),
                "ckpt": str(args.ckpt),
                "split": args.split,
                "source_pairs": [record["source_pair"] for record in records],
                "source_labels": [record["source_labels"] for record in records],
                "source_class_names": [record["source_class_names"] for record in records],
                "pair_selection": args.pair_selection,
                "label_pairs": args.label_pairs,
                "attribute_pairs": args.attribute_pairs,
                "auto_pair_candidates": resolve_candidate_count(dataset, args.auto_pair_candidates),
                "num_steps": int(args.num_steps),
                "num_pairs": len(records),
                "num_samples_per_step": int(args.num_samples_per_step),
                "use_ddim": bool(args.use_ddim),
                "num_ddim_steps": int(args.num_ddim_steps),
                "ddim_eta": float(args.ddim_eta),
                "shared_noise": bool(args.shared_noise),
                "seed": int(args.seed),
                "generation_seed": args.seed if args.generation_seed is None else int(args.generation_seed),
                "use_ema": not bool(args.no_ema),
                "contact_sheet": str(contact_sheet_path),
                "pair_outputs": [
                    {
                        "pair_idx": record["pair_idx"],
                        "source_pair": record["source_pair"],
                        "pair_metadata": record["pair_metadata"],
                        "axis_plot": record["axis_path"],
                        "trace_plot": record["trace_path"],
                    }
                    for record in records
                ],
            },
            f,
            indent=2,
        )

    print(f"Saved interpolation contact sheet: {contact_sheet_path}")
    for record in records:
        print(f"Saved pair {record['pair_idx']:02d} axis: {record['axis_path']}")


if __name__ == "__main__":
    main()
