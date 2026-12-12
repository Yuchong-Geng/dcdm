import csv
import hashlib
import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
import yaml
from torch.utils.data import DataLoader, Dataset

from dcdm.utils import instantiate_from_config

LABEL_KEYS = ("target", "label", "y", "class")

HF_CLIP_NAME_MAP = {
    "ViT-B/32": "openai/clip-vit-base-patch32",
    "ViT-L/14": "openai/clip-vit-large-patch14",
}

CORRELATION_EPS = 1e-12
DEFAULT_CODE_CACHE_TEMPLATE = "{split_name}_concept_code_cache.pt"


def hash_indices(indices):
    indices = np.asarray(indices, dtype="<i8")
    return hashlib.sha256(indices.tobytes()).hexdigest()


def build_deterministic_subset_indices(dataset_size, max_samples, subset_seed):
    if max_samples is None or int(max_samples) <= 0:
        return None

    dataset_size = int(dataset_size)
    max_samples = int(max_samples)
    if max_samples >= dataset_size:
        return None

    rng = np.random.default_rng(int(subset_seed))
    indices = rng.choice(dataset_size, size=max_samples, replace=False)
    indices.sort()
    return indices.astype(np.int64, copy=False)


class IndexedSubset(Dataset):
    def __init__(self, dataset, indices, max_samples, subset_seed):
        self.dataset = dataset
        self.subset_indices = torch.as_tensor(indices, dtype=torch.long)
        self.subset_metadata = {
            "source_size": int(len(dataset)),
            "max_samples": int(max_samples),
            "subset_seed": int(subset_seed),
            "num_samples": int(self.subset_indices.numel()),
            "indices_hash": hash_indices(self.subset_indices.numpy()),
        }

    def __len__(self):
        return int(self.subset_indices.numel())

    def __getattr__(self, name):
        return getattr(self.dataset, name)

    def __getitem__(self, index):
        source_index = int(self.subset_indices[int(index)].item())
        sample = self.dataset[source_index]
        if isinstance(sample, dict):
            sample = dict(sample)
            sample["index"] = source_index
            return sample
        if isinstance(sample, (list, tuple)) and len(sample) >= 2:
            return {
                "image": sample[0],
                "target": sample[1],
                "index": source_index,
            }
        raise TypeError("Subset samples must be dicts or image/label tuples.")


def apply_deterministic_subset(dataset, max_samples=None, subset_seed=0):
    indices = build_deterministic_subset_indices(len(dataset), max_samples, subset_seed)
    if indices is None:
        return dataset
    return IndexedSubset(dataset, indices, max_samples=max_samples, subset_seed=subset_seed)


def set_deterministic(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_model_device(model):
    device = getattr(model, "device", None)
    if device is None:
        device = next(model.parameters()).device
    return device


def get_eval_ema_scope(model, use_ema=True):
    if not use_ema or not getattr(model, "use_ema", False) or not hasattr(model, "ema_scope"):
        return nullcontext()
    return model.ema_scope()


def build_generation_conditioning(model, concept_codes):
    device = get_model_device(model)
    if getattr(model, "force_zero_concept_conditioning", False):
        return model._zero_concept_cond(concept_codes.size(0), device, concept_codes.dtype)
    return model._build_concept_cond_from_probs(concept_codes.to(device))


def load_model_from_config(config_path, ckpt_path, device):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    model_cfg = cfg["model"]
    target = model_cfg.get("target") or model_cfg.get("class_path")
    params = dict(model_cfg.get("params", model_cfg.get("init_args", {})))
    # The requested full checkpoint supplies diffusion weights. Its training
    # config may name an earlier initialization checkpoint that is unavailable.
    params.pop("ckpt_path", None)
    params.pop("unet_ckpt_path", None)

    model = instantiate_from_config({"target": target, "params": params})
    model.init_from_ckpt(str(ckpt_path))
    model = model.to(device).eval()
    return model


def _build_loader_from_datamodule(datamodule, dataset, split, shuffle):
    if hasattr(datamodule, "_build_loader"):
        return datamodule._build_loader(dataset, shuffle=shuffle)

    loader_kwargs = {
        "batch_size": int(getattr(datamodule, "batch_size", 1)),
        "num_workers": int(getattr(datamodule, "num_workers", 0)),
        "shuffle": bool(shuffle),
        "pin_memory": bool(getattr(datamodule, "pin_memory", True)),
    }
    if loader_kwargs["num_workers"] > 0:
        if hasattr(datamodule, "prefetch_factor"):
            loader_kwargs["prefetch_factor"] = int(getattr(datamodule, "prefetch_factor"))
        loader_kwargs["persistent_workers"] = bool(
            getattr(datamodule, "persistent_workers", loader_kwargs["num_workers"] > 0)
        )
    collate_fn = getattr(datamodule, f"{split}_collate_fn", None)
    if collate_fn is None:
        collate_fn = getattr(datamodule, "collate_fn", None)
    if collate_fn is not None:
        loader_kwargs["collate_fn"] = collate_fn
    return DataLoader(dataset, **loader_kwargs)


def load_datamodule(
    config_path,
    split,
    num_workers=None,
    batch_size=None,
    shuffle_override=None,
    data_overrides=None,
    max_samples=None,
    subset_seed=0,
):
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    data_cfg = cfg["data"]
    target = data_cfg.get("target") or data_cfg.get("class_path")
    params = dict(data_cfg.get("params", data_cfg.get("init_args", {})))
    if data_overrides:
        params.update(data_overrides)
    datamodule = instantiate_from_config({"target": target, "params": params})
    if num_workers is not None:
        setattr(datamodule, "num_workers", int(num_workers))
    if batch_size is not None:
        setattr(datamodule, "batch_size", int(batch_size))
    datamodule.prepare_data()
    if split == "train":
        datamodule.setup("fit")
        dataset = apply_deterministic_subset(
            datamodule.train_dataset,
            max_samples=max_samples,
            subset_seed=subset_seed,
        )
        if shuffle_override is None and not hasattr(dataset, "subset_metadata"):
            dataloader = datamodule.train_dataloader()
        else:
            dataloader = _build_loader_from_datamodule(
                datamodule,
                dataset,
                split="train",
                shuffle=bool(shuffle_override),
            )
    elif split == "val":
        datamodule.setup("fit")
        dataset = apply_deterministic_subset(
            datamodule.val_dataset,
            max_samples=max_samples,
            subset_seed=subset_seed,
        )
        if shuffle_override is None and not hasattr(dataset, "subset_metadata"):
            dataloader = datamodule.val_dataloader()
        else:
            dataloader = _build_loader_from_datamodule(
                datamodule,
                dataset,
                split="val",
                shuffle=bool(shuffle_override),
            )
    else:
        datamodule.setup("test")
        dataset = apply_deterministic_subset(
            datamodule.test_dataset,
            max_samples=max_samples,
            subset_seed=subset_seed,
        )
        if shuffle_override is None and not hasattr(dataset, "subset_metadata"):
            dataloader = datamodule.test_dataloader()
        else:
            dataloader = _build_loader_from_datamodule(
                datamodule,
                dataset,
                split="test",
                shuffle=bool(shuffle_override),
            )
    return dataset, dataloader


def ensure_bchw(images):
    if images.dim() != 4:
        raise ValueError("Expected 4D image tensor.")
    if images.shape[1] in (1, 3):
        return images
    if images.shape[-1] in (1, 3):
        return images.permute(0, 3, 1, 2)
    raise ValueError("Could not infer channel dimension for images.")


def extract_images(batch):
    images = None
    if isinstance(batch, dict):
        for image_key in ("image", "images", "x", "x_start"):
            if image_key in batch:
                images = batch[image_key]
                break
    elif isinstance(batch, (list, tuple)) and len(batch) > 0:
        images = batch[0]

    if images is None:
        raise KeyError("Batch does not contain images.")
    if not torch.is_tensor(images):
        images = torch.as_tensor(images)
    return ensure_bchw(images.float())


def extract_images_and_labels(batch):
    labels = None
    if isinstance(batch, dict):
        for label_key in LABEL_KEYS:
            if label_key in batch:
                labels = batch[label_key]
                break
    elif isinstance(batch, (list, tuple)) and len(batch) > 1:
        labels = batch[1]

    images = extract_images(batch)
    if labels is None:
        raise KeyError(f"Batch does not contain labels with keys {LABEL_KEYS}.")
    if not torch.is_tensor(labels):
        labels = torch.as_tensor(labels)
    return images, labels.long().view(-1)


def extract_sample_ids(batch):
    sample_ids = None
    if isinstance(batch, dict):
        for key in ("sample_id", "sample_ids", "id", "ids", "index", "indices", "idx"):
            if key in batch:
                sample_ids = batch[key]
                break
    elif isinstance(batch, (list, tuple)) and len(batch) > 2:
        sample_ids = batch[2]

    if sample_ids is None:
        return None
    if torch.is_tensor(sample_ids):
        return sample_ids.detach().cpu().view(-1)
    if isinstance(sample_ids, np.ndarray):
        return sample_ids.reshape(-1)
    if isinstance(sample_ids, (list, tuple)):
        return list(sample_ids)
    return np.asarray(sample_ids).reshape(-1)


def get_class_names(dataset, num_classes=None):
    for current in (dataset, getattr(dataset, "dataset", None)):
        if current is None:
            continue
        for attr in ("classes", "class_names", "class_name"):
            values = getattr(current, attr, None)
            if values is not None:
                names = [str(value) for value in values]
                if num_classes is None or len(names) == int(num_classes):
                    return names

        class_to_idx = getattr(current, "class_to_idx", None)
        if isinstance(class_to_idx, dict):
            items = sorted(class_to_idx.items(), key=lambda item: item[1])
            names = [str(name) for name, _ in items]
            if num_classes is None or len(names) == int(num_classes):
                return names

    if num_classes is None:
        return None
    return [f"class_{idx}" for idx in range(int(num_classes))]


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def write_csv(path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_npz(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"NPZ cache not found: {path}")
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def make_prefixed_artifact_path(outdir, artifact_group, prefix, filename):
    path = outdir / str(artifact_group) / f"{prefix}_{filename}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_default_code_cache_path(outdir, split_name):
    outdir = Path(outdir)
    split_name = str(split_name)
    path = outdir / "tensors" / DEFAULT_CODE_CACHE_TEMPLATE.format(split_name=split_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def parse_indices_arg(value):
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    return [int(x) for x in value.split(",") if x.strip()]


def validate_indices(indices, max_value, name, deduplicate=False):
    if indices is None:
        return list(range(max_value))

    validated = []
    seen = set()
    for idx in indices:
        idx = int(idx)
        if idx < 0 or idx >= max_value:
            raise ValueError(f"{name} index {idx} out of range [0, {max_value - 1}]")
        if deduplicate and idx in seen:
            continue
        validated.append(idx)
        seen.add(idx)
    return validated


def flatten_concept_index(group_idx, concept_idx, concepts_per_group):
    return int(group_idx) * int(concepts_per_group) + int(concept_idx)


def unflatten_concept_index(flat_idx, concepts_per_group):
    group_idx = int(flat_idx) // int(concepts_per_group)
    concept_idx = int(flat_idx) % int(concepts_per_group)
    return group_idx, concept_idx


def make_flat_concept_labels(num_groups, concepts_per_group):
    return [
        f"g{group_idx}c{concept_idx}"
        for group_idx in range(num_groups)
        for concept_idx in range(concepts_per_group)
    ]


def build_concept_activation_matrix(soft_codes):
    if soft_codes.dim() != 3:
        raise ValueError("Expected soft_codes with shape [N, G, K].")
    return soft_codes.permute(1, 2, 0).contiguous().reshape(-1, soft_codes.size(0))


def compute_concept_correlation_matrix(activation_matrix, eps=CORRELATION_EPS):
    if activation_matrix.dim() != 2:
        raise ValueError("Expected activation_matrix with shape [num_concepts, num_samples].")

    activation_matrix = activation_matrix.float()
    centered = activation_matrix - activation_matrix.mean(dim=1, keepdim=True)
    numerator = centered @ centered.t()
    row_norms = torch.sqrt((centered ** 2).sum(dim=1, keepdim=True))
    denominator = row_norms @ row_norms.t()

    correlation_matrix = torch.zeros_like(numerator)
    valid = denominator > float(eps)
    correlation_matrix[valid] = numerator[valid] / denominator[valid]
    correlation_matrix = 0.5 * (correlation_matrix + correlation_matrix.t())
    correlation_matrix = correlation_matrix.clamp(-1.0, 1.0)

    diagonal = torch.where(
        row_norms.squeeze(1) > float(eps),
        torch.ones_like(row_norms.squeeze(1)),
        torch.zeros_like(row_norms.squeeze(1)),
    )
    diag_indices = torch.arange(correlation_matrix.size(0), device=correlation_matrix.device)
    correlation_matrix[diag_indices, diag_indices] = diagonal
    return correlation_matrix.cpu()


def save_matrix_csv(path, matrix, row_name):
    fieldnames = [row_name] + [f"concept_{idx}" for idx in range(matrix.size(1))]
    rows = []
    for group_idx in range(matrix.size(0)):
        row = {row_name: int(group_idx)}
        for concept_idx in range(matrix.size(1)):
            row[f"concept_{concept_idx}"] = float(matrix[group_idx, concept_idx].item())
        rows.append(row)
    write_csv(path, rows, fieldnames)


def to_unit_range(images):
    if images.min() < 0:
        images = (images + 1.0) / 2.0
    return images.clamp(0, 1)


def load_clip_model(model_name, device, local_files_only=True):
    try:
        from transformers import CLIPModel, CLIPProcessor
    except Exception as exc:
        raise RuntimeError("Transformers CLIP is required but could not be imported.") from exc
    resolved_name = HF_CLIP_NAME_MAP.get(model_name, model_name)
    try:
        processor = CLIPProcessor.from_pretrained(resolved_name, local_files_only=local_files_only)
        model = CLIPModel.from_pretrained(resolved_name, local_files_only=local_files_only)
    except Exception as exc:
        source = "the local Hugging Face cache" if local_files_only else "Hugging Face"
        raise RuntimeError(
            f"Could not load CLIP model {resolved_name!r} from {source}. "
            "If the script has --allow_encoder_downloads, pass it to download the weights; "
            "otherwise stage the snapshot in the Hugging Face cache."
        ) from exc
    model = model.eval().to(device).float()
    return model, processor


def preprocess_for_clip(clip_processor, images):
    images = to_unit_range(images).detach().cpu()
    inputs = clip_processor(images=list(images), return_tensors="pt", do_rescale=False)
    return inputs["pixel_values"]


@torch.no_grad()
def encode_images_with_clip(clip_model, clip_processor, images, device, batch_size):
    features = []
    for start in range(0, images.size(0), batch_size):
        batch = images[start:start + batch_size]
        pixel_values = preprocess_for_clip(clip_processor, batch).to(device=device, dtype=torch.float32)
        feats = clip_model.get_image_features(pixel_values=pixel_values).float()
        feats = F.normalize(feats, dim=-1)
        features.append(feats)
    return torch.cat(features, dim=0)


def compute_clip_similarity(image_features, text_features):
    return image_features @ text_features.t()


def compute_dominant_cluster_metadata(group_probs):
    if group_probs.dim() != 3:
        raise ValueError("Expected group_probs with shape [N, G, K].")
    num_samples, num_groups, concepts_per_group = group_probs.shape
    flat_probs = group_probs.reshape(num_samples, num_groups * concepts_per_group)
    dominant_scores, dominant_cluster = flat_probs.max(dim=-1)
    dominant_group = dominant_cluster // int(concepts_per_group)
    dominant_concept = dominant_cluster % int(concepts_per_group)
    return {
        "dominant_cluster": dominant_cluster.long(),
        "dominant_group": dominant_group.long(),
        "dominant_concept": dominant_concept.long(),
        "dominant_score": dominant_scores.float(),
    }


def extract_model_posterior_config(model):
    return {
        "dirichlet_tau": float(getattr(model, "dirichlet_tau", 1.0)),
        "dirichlet_alpha_activation": str(
            getattr(model, "dirichlet_alpha_activation", "softplus")
        ).lower(),
        "dirichlet_kappa": float(getattr(model, "dirichlet_kappa", 4.0)),
        "dirichlet_exp_logit_min": float(getattr(model, "dirichlet_exp_logit_min", -10.0)),
        "dirichlet_exp_logit_max": float(getattr(model, "dirichlet_exp_logit_max", 10.0)),
        "dirichlet_prior_eps": float(getattr(model, "dirichlet_prior_eps", 1e-4)),
    }


def posterior_alpha_from_group_logits(group_logits, posterior_config):
    group_logits = torch.as_tensor(group_logits).float()
    activation = str(posterior_config["dirichlet_alpha_activation"]).lower()
    tau = float(posterior_config["dirichlet_tau"])
    if tau <= 0:
        raise ValueError(f"dirichlet_tau must be > 0, got {tau}.")

    if activation == "softplus":
        alpha = F.softplus(group_logits) + 1e-4
        return alpha / tau
    if activation == "softmax":
        weights = F.softmax(group_logits / tau, dim=-1)
        return float(posterior_config["dirichlet_prior_eps"]) + float(
            posterior_config["dirichlet_kappa"]
        ) * weights
    if activation == "exp":
        exp_logit_min = float(posterior_config["dirichlet_exp_logit_min"])
        exp_logit_max = float(posterior_config["dirichlet_exp_logit_max"])
        safe_logits = torch.nan_to_num(
            group_logits,
            nan=exp_logit_min,
            posinf=exp_logit_max,
            neginf=exp_logit_min,
        )
        clamped_logits = safe_logits.clamp(min=exp_logit_min, max=exp_logit_max)
        alpha = torch.exp(clamped_logits) + float(posterior_config["dirichlet_prior_eps"])
        return alpha / tau
    raise ValueError(f"Unsupported dirichlet_alpha_activation: {activation}")


def posterior_mean_from_group_logits(group_logits, posterior_config):
    alpha = posterior_alpha_from_group_logits(group_logits, posterior_config)
    return alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def get_code_cache_posterior_mean(code_cache):
    if "group_logits" not in code_cache:
        raise ValueError("Cached code payload is missing group_logits.")
    posterior_config = code_cache.get("posterior_config")
    if posterior_config is None:
        raise ValueError("Cached code payload is missing posterior_config needed to decode group_logits.")
    return posterior_mean_from_group_logits(code_cache["group_logits"], posterior_config)


def resolve_batch_dataset_indices(batch, batch_size, next_offset):
    sample_ids = extract_sample_ids(batch)
    if sample_ids is None:
        return torch.arange(next_offset, next_offset + int(batch_size), dtype=torch.long)

    if torch.is_tensor(sample_ids):
        return sample_ids.detach().cpu().view(-1).long()
    if isinstance(sample_ids, np.ndarray):
        return torch.from_numpy(sample_ids.reshape(-1)).long()
    return torch.as_tensor(list(sample_ids), dtype=torch.long).view(-1)


@torch.no_grad()
def infer_soft_codes_and_group_logits(model, images, device):
    images = ensure_bchw(images).to(device)
    _, concept_logits = model.concept_classifier(images)
    group_logits = model._reshape_concept_groups(concept_logits)
    # Use the grouped Dirichlet posterior mean alpha / sum(alpha), which should
    # match the model's intended grouped concept probability semantics at eval time.
    alpha = model._posterior_alpha(group_logits)
    soft_codes = alpha / alpha.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return soft_codes.detach().cpu(), group_logits.detach().cpu()


@torch.no_grad()
def infer_soft_codes(model, images, device):
    soft_codes, _ = infer_soft_codes_and_group_logits(model, images, device)
    return soft_codes


@torch.no_grad()
def build_concept_prediction_cache(
    model,
    dataloader,
    split_name,
    max_batches=None,
    device=None,
    subset_metadata=None,
    subset_indices=None,
):
    device = get_model_device(model) if device is None else torch.device(device)
    num_groups = int(model.num_concept_groups)
    concepts_per_group = int(model.concepts_per_group)
    posterior_config = extract_model_posterior_config(model)

    group_logit_batches = []
    argmax_batches = []
    label_batches = []
    dataset_index_batches = []
    dominant_cluster_batches = []
    dominant_group_batches = []
    dominant_concept_batches = []
    dominant_score_batches = []
    sample_offset = 0

    for batch_idx, batch in enumerate(
        tqdm(dataloader, desc=f"Caching {split_name} concept predictions", leave=False)
    ):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images, labels = extract_images_and_labels(batch)
        _, group_logits = infer_soft_codes_and_group_logits(model, images, device)
        posterior_mean = posterior_mean_from_group_logits(group_logits, posterior_config)
        argmax_assignments = posterior_mean.argmax(dim=-1)
        dominant = compute_dominant_cluster_metadata(posterior_mean)
        dataset_indices = resolve_batch_dataset_indices(batch, images.size(0), sample_offset)

        group_logit_batches.append(group_logits)
        argmax_batches.append(argmax_assignments)
        label_batches.append(labels.detach().cpu().long().view(-1))
        dataset_index_batches.append(dataset_indices.long().view(-1))
        dominant_cluster_batches.append(dominant["dominant_cluster"].detach().cpu())
        dominant_group_batches.append(dominant["dominant_group"].detach().cpu())
        dominant_concept_batches.append(dominant["dominant_concept"].detach().cpu())
        dominant_score_batches.append(dominant["dominant_score"].detach().cpu())
        sample_offset += int(images.size(0))

    if not group_logit_batches:
        raise RuntimeError(f"No samples were processed while caching {split_name} concept predictions.")

    group_logits = torch.cat(group_logit_batches, dim=0)
    argmax_assignments = torch.cat(argmax_batches, dim=0)
    labels = torch.cat(label_batches, dim=0)
    dataset_indices = torch.cat(dataset_index_batches, dim=0)
    dominant_cluster = torch.cat(dominant_cluster_batches, dim=0)
    dominant_group = torch.cat(dominant_group_batches, dim=0)
    dominant_concept = torch.cat(dominant_concept_batches, dim=0)
    dominant_score = torch.cat(dominant_score_batches, dim=0)
    concept_cache = {
        "split_name": str(split_name),
        "group_logits": group_logits,
        "posterior_config": posterior_config,
        "argmax_assignments": argmax_assignments,
        "labels": labels,
        "dataset_indices": dataset_indices,
        "dominant_cluster": dominant_cluster,
        "dominant_group": dominant_group,
        "dominant_concept": dominant_concept,
        "dominant_score": dominant_score,
        "num_samples": int(group_logits.size(0)),
        "num_groups": num_groups,
        "concepts_per_group": concepts_per_group,
        "max_batches": None if max_batches is None else int(max_batches),
    }
    if subset_metadata is not None:
        concept_cache["subset_metadata"] = dict(subset_metadata)
        concept_cache["subset_indices"] = torch.as_tensor(
            subset_indices,
            dtype=torch.long,
        ).detach().cpu()
    return concept_cache

def validate_code_cache(code_cache, num_groups, concepts_per_group, tol=1e-4):
    required_keys = {
        "group_logits",
        "posterior_config",
        "argmax_assignments",
        "num_samples",
        "num_groups",
        "concepts_per_group",
        "max_batches",
    }
    missing_keys = required_keys.difference(code_cache.keys())
    if missing_keys:
        missing_keys_str = ", ".join(sorted(missing_keys))
        raise ValueError(f"Cached code cache is missing required keys: {missing_keys_str}.")

    if code_cache["num_groups"] != num_groups:
        raise ValueError("Cached num_groups does not match the current model.")
    if code_cache["concepts_per_group"] != concepts_per_group:
        raise ValueError("Cached concepts_per_group does not match the current model.")

    group_logits = code_cache["group_logits"]
    argmax_assignments = code_cache["argmax_assignments"]
    if group_logits.dim() != 3:
        raise ValueError("Cached group_logits must have shape [N, G, K].")
    if tuple(group_logits.shape[1:]) != (num_groups, concepts_per_group):
        raise ValueError(
            "Cached group_logits shape does not match model. "
            f"Expected trailing shape {(num_groups, concepts_per_group)}, got {tuple(group_logits.shape[1:])}."
        )
    if tuple(argmax_assignments.shape) != (group_logits.size(0), num_groups):
        raise ValueError("Cached argmax_assignments shape does not match cached group_logits.")
    if code_cache["num_samples"] != group_logits.size(0):
        raise ValueError("Cached num_samples does not match cached group_logits.")

    integer_dtypes = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
    if argmax_assignments.dtype not in integer_dtypes:
        raise ValueError("Cached argmax_assignments must use an integer dtype.")

    soft_codes = get_code_cache_posterior_mean(code_cache)
    group_sums = soft_codes.sum(dim=-1)
    max_group_sum_deviation = float((group_sums - 1.0).abs().max().item())
    if max_group_sum_deviation > tol:
        raise ValueError(
            "Cached soft_codes must sum to 1 within each group. "
            f"Max deviation was {max_group_sum_deviation:.6f}."
        )


def validate_concept_prediction_cache(concept_cache, num_groups, concepts_per_group, tol=1e-4):
    validate_code_cache(concept_cache, num_groups, concepts_per_group, tol=tol)
    required_metadata_keys = {
        "labels",
        "dataset_indices",
        "dominant_cluster",
        "dominant_group",
        "dominant_concept",
        "dominant_score",
        "split_name",
    }
    missing = required_metadata_keys.difference(concept_cache.keys())
    if missing:
        missing_str = ", ".join(sorted(missing))
        raise ValueError(f"Cached concept prediction metadata is missing required keys: {missing_str}.")

    num_samples = int(concept_cache["num_samples"])
    for key in ("labels", "dataset_indices", "dominant_cluster", "dominant_group", "dominant_concept"):
        value = concept_cache[key]
        if tuple(value.shape) != (num_samples,):
            raise ValueError(f"Cached {key} must have shape [{num_samples}].")

    dominant_score = concept_cache["dominant_score"]
    if tuple(dominant_score.shape) != (num_samples,):
        raise ValueError(f"Cached dominant_score must have shape [{num_samples}].")

    subset_metadata = concept_cache.get("subset_metadata")
    if subset_metadata is not None:
        subset_indices = concept_cache.get("subset_indices")
        if subset_indices is None:
            raise ValueError("Subset concept cache is missing subset_indices.")
        if tuple(subset_indices.shape) != (num_samples,):
            raise ValueError(f"Cached subset_indices must have shape [{num_samples}].")
        if hash_indices(subset_indices.detach().cpu().numpy()) != subset_metadata.get("indices_hash"):
            raise ValueError("Cached subset_indices hash does not match subset_metadata.")


def cache_subset_request_matches(concept_cache, subset_metadata):
    cached_subset_metadata = concept_cache.get("subset_metadata")
    if subset_metadata is None:
        return cached_subset_metadata is None
    return cached_subset_metadata == dict(subset_metadata)


def load_or_build_concept_prediction_cache(
    model,
    dataloader,
    cache_path,
    split_name,
    max_batches=None,
    force_recompute=False,
    device=None,
    subset_metadata=None,
    subset_indices=None,
):
    resolved_cache_path = Path(cache_path)
    resolved_cache_path.parent.mkdir(parents=True, exist_ok=True)

    num_groups = int(model.num_concept_groups)
    concepts_per_group = int(model.concepts_per_group)
    requested_max_batches = None if max_batches is None else int(max_batches)

    if resolved_cache_path.exists() and not force_recompute:
        concept_cache = torch.load(resolved_cache_path, map_location="cpu")
        cache_matches_request = (
            concept_cache.get("num_groups") == num_groups
            and concept_cache.get("concepts_per_group") == concepts_per_group
            and concept_cache.get("max_batches") == requested_max_batches
            and concept_cache.get("split_name") == str(split_name)
            and cache_subset_request_matches(concept_cache, subset_metadata)
        )
        if cache_matches_request:
            validate_concept_prediction_cache(concept_cache, num_groups, concepts_per_group)
            return concept_cache, resolved_cache_path

    if dataloader is None:
        raise ValueError("A dataloader is required to build the concept prediction cache.")

    concept_cache = build_concept_prediction_cache(
        model,
        dataloader,
        split_name=split_name,
        max_batches=max_batches,
        device=get_model_device(model) if device is None else device,
        subset_metadata=subset_metadata,
        subset_indices=subset_indices,
    )
    torch.save(concept_cache, resolved_cache_path)
    return concept_cache, resolved_cache_path


def sample_codes_from_retrieval(
    code_cache,
    target_group_idx,
    target_concept_idx,
    num_samples,
    num_top_source_distributions,
    retrieval_mode,
    topk_retrieval_size,
    retrieval_temperature,
    boost_target_lambda,
    use_argmax_group_filter,
    device=None,
):
    soft_codes = get_code_cache_posterior_mean(code_cache)
    group_logits = code_cache["group_logits"].float()
    argmax_assignments = code_cache["argmax_assignments"]
    scores = soft_codes[:, target_group_idx, target_concept_idx]

    candidate_indices = torch.arange(soft_codes.size(0), dtype=torch.long)
    candidate_scores = scores
    if use_argmax_group_filter:
        mask = argmax_assignments[:, target_group_idx] == int(target_concept_idx)
        if mask.any():
            candidate_indices = candidate_indices[mask]
            candidate_scores = scores[mask]

    if retrieval_mode == "topk":
        source_topk = (
            int(num_samples)
            if int(num_top_source_distributions) <= 0
            else int(num_top_source_distributions)
        )
        source_topk = min(source_topk, int(topk_retrieval_size), int(candidate_indices.numel()))
        if source_topk <= 0:
            raise ValueError("top-k source pool size must be > 0.")
        topk_scores, topk_positions = torch.topk(candidate_scores, k=source_topk, sorted=True)
        candidate_pool_indices = candidate_indices[topk_positions]
        base_repeat_count = int(num_samples) // int(source_topk)
        remainder = int(num_samples) % int(source_topk)
        repeat_counts = torch.full(
            (int(source_topk),),
            base_repeat_count,
            dtype=torch.long,
        )
        if remainder > 0:
            repeat_counts[:remainder] += 1
        retrieved_indices = candidate_pool_indices.repeat_interleave(repeat_counts)
        retrieved_scores = topk_scores.repeat_interleave(repeat_counts)
        candidate_pool_size = int(source_topk)
    else:
        if retrieval_temperature <= 0:
            raise ValueError("retrieval_temperature must be > 0 when retrieval_mode=softmax.")
        weights = torch.softmax(float(retrieval_temperature) * candidate_scores, dim=0)
        sampled_positions = torch.multinomial(weights, num_samples=num_samples, replacement=True)
        retrieved_indices = candidate_indices[sampled_positions]
        retrieved_scores = candidate_scores[sampled_positions]
        candidate_pool_size = int(candidate_indices.numel())

    retrieved_codes = soft_codes[retrieved_indices].clone()
    retrieved_group_logits = group_logits[retrieved_indices].clone()
    if boost_target_lambda > 0:
        one_hot = torch.zeros(retrieved_codes.size(-1), dtype=retrieved_codes.dtype)
        one_hot[target_concept_idx] = 1.0
        retrieved_codes[:, target_group_idx] = (
            (1.0 - float(boost_target_lambda)) * retrieved_codes[:, target_group_idx]
            + float(boost_target_lambda) * one_hot.unsqueeze(0)
        )
        retrieved_codes[:, target_group_idx] = (
            retrieved_codes[:, target_group_idx]
            / retrieved_codes[:, target_group_idx].sum(dim=-1, keepdim=True).clamp_min(1e-8)
        )

    sampled_codes = retrieved_codes.to(device) if device is not None else retrieved_codes
    sampled_group_logits = (
        retrieved_group_logits.to(device) if device is not None else retrieved_group_logits
    )
    return sampled_codes, sampled_group_logits, retrieved_indices, retrieved_scores, candidate_pool_size


def select_top_codes_from_retrieval(
    code_cache,
    target_group_idx,
    target_concept_idx,
    topk,
    boost_target_lambda,
    use_argmax_group_filter,
    device=None,
    topk_offset=0,
):
    soft_codes = get_code_cache_posterior_mean(code_cache)
    group_logits = code_cache["group_logits"].float()
    argmax_assignments = code_cache["argmax_assignments"]
    scores = soft_codes[:, target_group_idx, target_concept_idx]

    candidate_indices = torch.arange(soft_codes.size(0), dtype=torch.long)
    candidate_scores = scores
    if use_argmax_group_filter:
        mask = argmax_assignments[:, target_group_idx] == int(target_concept_idx)
        if mask.any():
            candidate_indices = candidate_indices[mask]
            candidate_scores = scores[mask]

    topk_offset = int(topk_offset)
    if topk_offset < 0:
        raise ValueError("topk_offset must be >= 0.")
    topk = min(int(topk), int(candidate_indices.numel()) - topk_offset)
    if topk <= 0:
        raise ValueError("topk must be > 0.")

    top_scores, top_positions = torch.topk(
        candidate_scores,
        k=topk + topk_offset,
        sorted=True,
    )
    top_scores = top_scores[topk_offset:]
    top_positions = top_positions[topk_offset:]
    retrieved_indices = candidate_indices[top_positions]
    retrieved_codes = soft_codes[retrieved_indices].clone()
    retrieved_group_logits = group_logits[retrieved_indices].clone()

    if boost_target_lambda > 0:
        one_hot = torch.zeros(retrieved_codes.size(-1), dtype=retrieved_codes.dtype)
        one_hot[target_concept_idx] = 1.0
        retrieved_codes[:, target_group_idx] = (
            (1.0 - float(boost_target_lambda)) * retrieved_codes[:, target_group_idx]
            + float(boost_target_lambda) * one_hot.unsqueeze(0)
        )
        retrieved_codes[:, target_group_idx] = (
            retrieved_codes[:, target_group_idx]
            / retrieved_codes[:, target_group_idx].sum(dim=-1, keepdim=True).clamp_min(1e-8)
        )

    selected_codes = retrieved_codes.to(device) if device is not None else retrieved_codes
    selected_group_logits = (
        retrieved_group_logits.to(device) if device is not None else retrieved_group_logits
    )
    return selected_codes, selected_group_logits, retrieved_indices, top_scores


def _make_flat_dim_names(num_groups, concepts_per_group):
    return [
        f"group_{group_idx}_concept_{concept_idx}"
        for group_idx in range(num_groups)
        for concept_idx in range(concepts_per_group)
    ]


def save_flat_code_tensor_csv(path, values, retrieved_indices, retrieved_scores):
    path.parent.mkdir(parents=True, exist_ok=True)
    values = values.detach().cpu().float()
    num_groups = values.size(1)
    concepts_per_group = values.size(2)
    dim_names = _make_flat_dim_names(num_groups, concepts_per_group)
    fieldnames = ["sample_idx", "retrieved_index", "target_score"] + dim_names

    rows = []
    flat_codes = values.reshape(values.size(0), -1)
    for sample_idx in range(values.size(0)):
        row = {
            "sample_idx": int(sample_idx),
            "retrieved_index": int(retrieved_indices[sample_idx].item()),
            "target_score": float(retrieved_scores[sample_idx].item()),
        }
        for dim_idx, dim_name in enumerate(dim_names):
            row[dim_name] = float(flat_codes[sample_idx, dim_idx].item())
        rows.append(row)

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_retrieval_artifacts(
    outdir,
    artifact_prefix,
    generation_codes,
    sampled_group_logits,
    retrieved_indices,
    retrieved_scores,
):
    retrieved_indices = retrieved_indices.detach().cpu()
    retrieved_scores = retrieved_scores.detach().cpu()
    generation_codes = generation_codes.detach().cpu()
    sampled_group_logits = sampled_group_logits.detach().cpu()

    torch.save(
        retrieved_indices,
        make_prefixed_artifact_path(outdir, "tensors", artifact_prefix, "retrieved_indices.pt"),
    )
    torch.save(
        retrieved_scores,
        make_prefixed_artifact_path(outdir, "tensors", artifact_prefix, "retrieved_scores.pt"),
    )
    torch.save(
        generation_codes,
        make_prefixed_artifact_path(outdir, "tensors", artifact_prefix, "generation_codes.pt"),
    )
    torch.save(
        sampled_group_logits,
        make_prefixed_artifact_path(outdir, "tensors", artifact_prefix, "sampled_group_logits.pt"),
    )

    rows = []
    for sample_idx in range(retrieved_indices.size(0)):
        rows.append(
            {
                "sample_idx": int(sample_idx),
                "retrieved_index": int(retrieved_indices[sample_idx].item()),
                "target_score": float(retrieved_scores[sample_idx].item()),
            }
        )
    write_csv(
        make_prefixed_artifact_path(outdir, "csv", artifact_prefix, "retrieved_scores.csv"),
        rows,
        ["sample_idx", "retrieved_index", "target_score"],
    )

    save_flat_code_tensor_csv(
        make_prefixed_artifact_path(outdir, "csv", artifact_prefix, "generation_codes.csv"),
        generation_codes,
        retrieved_indices,
        retrieved_scores,
    )
    save_flat_code_tensor_csv(
        make_prefixed_artifact_path(outdir, "csv", artifact_prefix, "sampled_group_logits.csv"),
        sampled_group_logits,
        retrieved_indices,
        retrieved_scores,
    )


def load_lpips_metric(device):
    try:
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    except Exception as exc:
        raise RuntimeError("TorchMetrics LPIPS is required but could not be imported.") from exc
    metric = LearnedPerceptualImagePatchSimilarity(
        net_type="alex",
        normalize=False,
        reduction="none",
    )
    return metric.to(device).eval()


def load_ms_ssim_metric(device, data_range=1.0, kernel_size=11, betas=None):
    try:
        from torchmetrics.image.ssim import MultiScaleStructuralSimilarityIndexMeasure
    except Exception as exc:
        raise RuntimeError("TorchMetrics MS-SSIM is required but could not be imported.") from exc
    metric_kwargs = {
        "data_range": float(data_range),
        "kernel_size": int(kernel_size),
        "reduction": "none",
    }
    if betas is not None:
        metric_kwargs["betas"] = betas
    metric = MultiScaleStructuralSimilarityIndexMeasure(**metric_kwargs)
    return metric.to(device).eval()


@torch.no_grad()
def compute_lpips_batch(lpips_metric, images, ref_images, batch_size):
    scores = []
    for start in range(0, images.size(0), batch_size):
        batch = images[start:start + batch_size]
        ref = ref_images[start:start + batch_size]
        scores.append(lpips_metric(batch, ref).view(-1))
    return torch.cat(scores, dim=0)


@torch.no_grad()
def compute_ms_ssim_batch(ms_ssim_metric, images, ref_images, batch_size):
    scores = []
    for start in range(0, images.size(0), batch_size):
        batch = images[start:start + batch_size]
        ref = ref_images[start:start + batch_size]
        scores.append(ms_ssim_metric(batch, ref).view(-1))
    return torch.cat(scores, dim=0)


@torch.no_grad()
def generate_from_concept_code(
    model,
    concept_code,
    num_samples=None,
    batch_size=None,
    return_raw=False,
    concept_cond=None,
    use_ddim=False,
    num_ddim_steps=50,
    ddim_eta=0.0,
    use_ema=True,
):
    device = get_model_device(model)

    if concept_code.dim() == 2:
        if num_samples is None:
            num_samples = 1
        codes = concept_code.unsqueeze(0).repeat(num_samples, 1, 1)
    elif concept_code.dim() == 3:
        codes = concept_code
        if num_samples is not None and num_samples != codes.size(0):
            raise ValueError("num_samples must match batch size for batched concept codes.")
    else:
        raise ValueError("concept_code must have shape [G, S] or [B, G, S].")

    cond = None
    if concept_cond is not None:
        cond = concept_cond
        if cond.dim() == 1:
            cond = cond.unsqueeze(0)
        if cond.size(0) == 1 and codes.size(0) > 1:
            cond = cond.repeat(codes.size(0), 1)
        if cond.size(0) != codes.size(0):
            raise ValueError("concept_cond batch dimension must match concept_code batch size.")
        cond = cond.to(device)

    if batch_size is None or batch_size <= 0:
        batch_size = codes.size(0)

    raw_batches = []
    unit_batches = []
    with get_eval_ema_scope(model, use_ema=use_ema):
        for start in range(0, codes.size(0), batch_size):
            code_batch = codes[start:start + batch_size].to(device)
            cond_batch = None if cond is None else cond[start:start + batch_size]
            samples = model.sample_from_concept_code(
                code_batch,
                concept_cond=cond_batch,
                return_intermediates=False,
                use_ddim=use_ddim,
                num_ddim_steps=num_ddim_steps,
                ddim_eta=ddim_eta,
            )

            samples = samples.float()
            raw_batches.append(samples)
            unit_batches.append(to_unit_range(samples))

    raw = torch.cat(raw_batches, dim=0)
    unit = torch.cat(unit_batches, dim=0)
    if return_raw:
        return raw, unit
    return unit


@torch.no_grad()
def generate_from_concept_logits(
    model,
    concept_logits,
    num_samples=None,
    batch_size=None,
    return_raw=False,
    use_ddim=False,
    num_ddim_steps=50,
    ddim_eta=0.0,
    use_ema=True,
):
    device = get_model_device(model)

    if concept_logits.dim() == 2:
        if num_samples is None:
            num_samples = 1
        logits = concept_logits.unsqueeze(0).repeat(num_samples, 1, 1)
    elif concept_logits.dim() == 3:
        logits = concept_logits
        if num_samples is not None and num_samples != logits.size(0):
            raise ValueError("num_samples must match batch size for batched concept_logits.")
    else:
        raise ValueError("concept_logits must have shape [G, K] or [B, G, K].")

    if batch_size is None or batch_size <= 0:
        batch_size = logits.size(0)

    raw_batches = []
    unit_batches = []
    with get_eval_ema_scope(model, use_ema=use_ema):
        for start in range(0, logits.size(0), batch_size):
            logit_batch = logits[start:start + batch_size].to(device)
            samples = model.sample_from_concept_logits(
                logit_batch,
                return_intermediates=False,
                use_ddim=use_ddim,
                num_ddim_steps=num_ddim_steps,
                ddim_eta=ddim_eta,
            )

            samples = samples.float()
            raw_batches.append(samples)
            unit_batches.append(to_unit_range(samples))

    raw = torch.cat(raw_batches, dim=0)
    unit = torch.cat(unit_batches, dim=0)
    if return_raw:
        return raw, unit
    return unit
