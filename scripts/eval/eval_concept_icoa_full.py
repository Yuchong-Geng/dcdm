#!/usr/bin/env python3
"""Self-contained ICOA: compute Input-Code-Output Agreement per generation bank.

Given a bank dir like .../generation_metrics/ containing:
- tensors/generated_bank.pt              (source_dataset_indices, posterior_mean_codes, ...)
- tensors/generated_images_uint8.pt      (the generated images)
- tensors/generated_bank_clip_features_*.pt
- tensors/real_train_bank.pt             (Inception features + dataset_indices for the real reference set)
- tensors/real_train_bank_clip_features_*.pt

This script computes ICOA for both DINOv2 and CLIP. CLIP features are loaded from
the bank's pre-cached tensors. DINOv2 features are extracted on demand (loading the
dataset via the model config for real images, encoding generated_images_uint8.pt for
generated). Both DINOv2 caches are saved for reuse across (variant, seed) banks
sharing the same source_dataset_indices.

Reuses encoder-loading and feature-extraction utilities from
scripts/eval/eval_concept_linear_probe.py. Does not run any probe.
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval.eval_concept_linear_probe import (
    DatasetIndexView,
    TensorImageDataset,
    compute_or_load_features,
    compute_or_load_generated_features,
    encode_images_with_clip,
    encode_images_with_dinov2,
    hash_indices,
    load_clip_model,
    load_dinov2_model,
    make_feature_cache_path,
)
from scripts.eval.eval_utils import load_datamodule, set_deterministic


CLIP_GLOB = "generated_bank_clip_features_*.pt"
REAL_CLIP_GLOB = "real_train_bank_clip_features_*.pt"


def parse_args():
    parser = argparse.ArgumentParser(description="Self-contained ICOA per generation bank.")
    parser.add_argument("--bank_dir", type=Path, required=True,
                        help="Path to .../generation_metrics dir containing tensors/.")
    parser.add_argument("--config", type=Path, required=True,
                        help="Model config for loading the dataset to extract real DINOv2 features.")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--feature_cache_dir", type=Path, required=True,
                        help="Shared cache dir for DINOv2 features.")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mismatched_seed", type=int, default=1234)
    parser.add_argument("--nn_chunk_size", type=int, default=2048)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--image_batch_size", type=int, default=128)
    parser.add_argument("--dinov2_model_name", type=str, default="facebook/dinov2-base")
    parser.add_argument("--dinov2_batch_size", type=int, default=64)
    parser.add_argument("--clip_model_name", type=str, default="openai/clip-vit-base-patch32")
    parser.add_argument("--clip_batch_size", type=int, default=128)
    parser.add_argument("--allow_encoder_downloads", action="store_true")
    parser.add_argument("--force_feature_recompute", action="store_true")
    parser.add_argument("--encoders", type=str, default="dinov2,clip")
    return parser.parse_args()


def load_features(path):
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict):
        feats = payload.get("features")
        if feats is None:
            raise ValueError(f"No 'features' key in {path}")
    else:
        feats = payload
    return F.normalize(feats.float(), dim=-1)


def find_bank_clip(tensors_dir, pattern):
    matches = sorted(tensors_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No {pattern} in {tensors_dir}")
    return matches[0]


def derangement_permutation(n, seed):
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(int(n))
    fixed = np.where(perm == np.arange(int(n)))[0]
    for i in fixed:
        j = (int(i) + 1) % int(n)
        perm[i], perm[j] = perm[j], perm[i]
    return torch.from_numpy(perm.astype(np.int64))


def streaming_top1_nn(features, chunk_size, device):
    n = features.shape[0]
    feats_dev = features.to(device, dtype=torch.float32)
    nn_sims = torch.full((n,), -float("inf"), dtype=torch.float32, device=device)
    nn_idx = torch.full((n,), -1, dtype=torch.long, device=device)
    for start in range(0, n, int(chunk_size)):
        end = min(n, start + int(chunk_size))
        chunk = feats_dev[start:end]
        sim = chunk @ feats_dev.t()
        rows = torch.arange(start, end, device=device)
        sim[torch.arange(end - start, device=device), rows] = -float("inf")
        cmax, carg = sim.max(dim=1)
        nn_sims[start:end] = cmax
        nn_idx[start:end] = carg
    return nn_sims.detach().cpu(), nn_idx.detach().cpu()


def compute_metrics(real_feats, gen_feats, perm, nn_chunk_size, device):
    s_match = (real_feats * gen_feats).sum(dim=-1).numpy()
    s_mis_pair = (real_feats * gen_feats[perm]).sum(dim=-1).numpy()
    s_random = (real_feats * real_feats[perm]).sum(dim=-1).numpy()
    nn_sims_t, nn_idx_t = streaming_top1_nn(real_feats, nn_chunk_size, device)
    s_nn = nn_sims_t.numpy()
    summary = {
        "n": int(real_feats.shape[0]),
        "S_match_mean": float(np.mean(s_match)),
        "S_match_median": float(np.median(s_match)),
        "S_mis_random_pair_mean": float(np.mean(s_mis_pair)),
        "S_random_mean": float(np.mean(s_random)),
        "S_NN_mean": float(np.mean(s_nn)),
        "ICOA_lift_pair": float(np.mean(s_match - s_mis_pair)),
        "S_match_minus_random": float(np.mean(s_match - s_random)),
    }
    per_image = {
        "s_match": s_match,
        "s_mis_random_pair": s_mis_pair,
        "s_random": s_random,
        "s_nn": s_nn,
        "nn_idx": nn_idx_t.numpy(),
    }
    return summary, per_image


def build_extraction_args(args, feature_cache_dir):
    """Construct a Namespace compatible with linear-probe helpers."""
    return SimpleNamespace(
        feature_cache_dir=Path(feature_cache_dir),
        force_feature_recompute=bool(args.force_feature_recompute),
        split=str(args.split),
        num_workers=int(args.num_workers),
        image_batch_size=int(args.image_batch_size),
        dinov2_model_name=str(args.dinov2_model_name),
        dinov2_batch_size=int(args.dinov2_batch_size),
        clip_model_name=str(args.clip_model_name),
        clip_batch_size=int(args.clip_batch_size),
        allow_encoder_downloads=bool(args.allow_encoder_downloads),
        # generated-feature-specific:
        generated_bank_path=None,
        generated_image_tensor_path=None,
        generated_clip_feature_path=None,
        real_clip_feature_path=None,
    )


def get_real_dinov2_features(args, dataset_indices, device):
    """Load or extract real DINOv2 features at dataset_indices via the model config's DataModule."""
    ext_args = build_extraction_args(args, args.feature_cache_dir)
    cache_path = make_feature_cache_path(
        ext_args.feature_cache_dir,
        "dinov2",
        ext_args.dinov2_model_name,
        ext_args.split,
        dataset_indices,
    )
    if cache_path.exists() and not args.force_feature_recompute:
        print(f"[icoa] real DINOv2: loading cached {cache_path.name}")
        return F.normalize(torch.load(cache_path, map_location="cpu")["features"].float(), dim=-1)

    print(f"[icoa] real DINOv2: extracting via DataModule for n={dataset_indices.numel()}")
    dataset, _ = load_datamodule(
        args.config, args.split,
        num_workers=args.num_workers,
        batch_size=args.image_batch_size,
        shuffle_override=False,
    )
    feats, _ = compute_or_load_features("dinov2", dataset, dataset_indices, ext_args, device)
    return feats


def get_gen_dinov2_features(args, bank, tensors_dir, sel_indices, device):
    """Load or extract generated DINOv2 features for the bank."""
    ext_args = build_extraction_args(args, args.feature_cache_dir)
    ext_args.generated_bank_path = tensors_dir / "generated_bank.pt"
    ext_args.generated_image_tensor_path = tensors_dir / "generated_images_uint8.pt"

    cache_path = make_feature_cache_path(
        ext_args.feature_cache_dir,
        "dinov2",
        ext_args.dinov2_model_name,
        "generated",
        sel_indices,
    )
    if cache_path.exists() and not args.force_feature_recompute:
        print(f"[icoa] gen DINOv2: loading cached {cache_path.name}")
        return F.normalize(torch.load(cache_path, map_location="cpu")["features"].float(), dim=-1)

    print(f"[icoa] gen DINOv2: extracting from generated_images_uint8.pt for n={sel_indices.numel()}")
    feats, _ = compute_or_load_generated_features("dinov2", bank, sel_indices, ext_args, device)
    return feats


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def main():
    args = parse_args()
    if args.run_name is None:
        args.run_name = f"{args.bank_dir.parent.name}_icoa_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    args.outdir.mkdir(parents=True, exist_ok=True)
    args.feature_cache_dir.mkdir(parents=True, exist_ok=True)
    set_deterministic(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"[icoa] device={device}  bank_dir={args.bank_dir}")

    tensors_dir = args.bank_dir / "tensors"
    bank = torch.load(tensors_dir / "generated_bank.pt", map_location="cpu")
    source_dataset_indices = bank["source_dataset_indices"].long()
    n = int(source_dataset_indices.numel())
    sel_indices = torch.arange(n, dtype=torch.long)
    print(f"[icoa] generated bank: n={n}, "
          f"first10 source_dataset_indices={source_dataset_indices[:10].tolist()}")

    real_train_bank = torch.load(tensors_dir / "real_train_bank.pt", map_location="cpu")
    real_train_dataset_indices = real_train_bank["dataset_indices"].long()
    rt_lookup = {int(idx.item()): k for k, idx in enumerate(real_train_dataset_indices)}
    try:
        real_rows_for_gen = torch.tensor(
            [rt_lookup[int(i.item())] for i in source_dataset_indices],
            dtype=torch.long,
        )
    except KeyError as exc:
        raise RuntimeError(
            f"source_dataset_index {exc} not in real_train_bank.dataset_indices; "
            f"bank dir={args.bank_dir}"
        )
    print(f"[icoa] real_train_bank rows {real_rows_for_gen[:10].tolist()} "
          f"map to source_dataset_indices {source_dataset_indices[:10].tolist()}")

    encoder_specs = []
    encoders = [e.strip().lower() for e in args.encoders.split(",") if e.strip()]
    if "dinov2" in encoders:
        real_dinov2_full = get_real_dinov2_features(args, source_dataset_indices, device)
        gen_dinov2 = get_gen_dinov2_features(args, bank, tensors_dir, sel_indices, device)
        # real_dinov2_full is already aligned with source_dataset_indices order (extraction
        # iterates through dataset_indices in order); index by sel_indices is identity.
        real_dinov2 = real_dinov2_full
        encoder_specs.append(("dinov2", real_dinov2, gen_dinov2))
    if "clip" in encoders:
        gen_clip_path = find_bank_clip(tensors_dir, CLIP_GLOB)
        real_clip_path = find_bank_clip(tensors_dir, REAL_CLIP_GLOB)
        gen_clip = load_features(gen_clip_path)
        real_clip_full = load_features(real_clip_path)
        if real_clip_full.shape[0] != real_train_dataset_indices.numel():
            raise RuntimeError(
                f"CLIP feature count {real_clip_full.shape[0]} does not match "
                f"real_train_bank dataset_indices count {real_train_dataset_indices.numel()}")
        real_clip = real_clip_full[real_rows_for_gen]
        encoder_specs.append(("clip", real_clip, gen_clip))

    encoder_summaries = {}
    perm = derangement_permutation(n, args.mismatched_seed)
    for encoder_name, real_feats, gen_feats in encoder_specs:
        if real_feats.shape[0] != n or gen_feats.shape[0] != n:
            raise RuntimeError(
                f"{encoder_name}: feature counts mismatch n={n}: "
                f"real={real_feats.shape[0]} gen={gen_feats.shape[0]}")
        summary, per_image = compute_metrics(real_feats, gen_feats, perm, args.nn_chunk_size, device)
        encoder_summaries[encoder_name] = summary
        print(f"[icoa]   {encoder_name}: "
              f"S_match={summary['S_match_mean']:.4f}  "
              f"S_mis_random_pair={summary['S_mis_random_pair_mean']:.4f}  "
              f"S_random={summary['S_random_mean']:.4f}  "
              f"S_NN={summary['S_NN_mean']:.4f}  "
              f"lift={summary['ICOA_lift_pair']:.4f}")
        rows = [
            {
                "row_idx": int(i),
                "source_dataset_idx": int(source_dataset_indices[i].item()),
                "s_match": float(per_image["s_match"][i]),
                "s_mis_random_pair": float(per_image["s_mis_random_pair"][i]),
                "s_random": float(per_image["s_random"][i]),
                "s_nn": float(per_image["s_nn"][i]),
                "nn_real_idx": int(per_image["nn_idx"][i]),
            }
            for i in range(n)
        ]
        write_csv(args.outdir / f"per_image_{encoder_name}.csv", rows,
                  ["row_idx", "source_dataset_idx", "s_match", "s_mis_random_pair",
                   "s_random", "s_nn", "nn_real_idx"])

    summary = {
        "run_name": args.run_name,
        "bank_dir": str(args.bank_dir),
        "config": str(args.config),
        "split": args.split,
        "n": n,
        "encoders": encoder_summaries,
    }
    with open(args.outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[icoa] wrote {args.outdir}")


if __name__ == "__main__":
    main()
