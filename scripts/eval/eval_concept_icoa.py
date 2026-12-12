#!/usr/bin/env python3
"""Input-Code-Output Agreement (ICOA) metric.

For each train image x_i:
- The generator was conditioned on q(c|x_i) with noise z_i (already done; see source bank).
- The generation x_i+ = G(z_i, q(c|x_i)) is in the cached generated bank.

ICOA computes the cosine similarity between phi(x_i) and phi(x_i+) in a frozen
visual encoder (DINOv2 primary, CLIP secondary). It tests whether the round-trip
encoder->generator preserves image-specific information, beyond the generator's
typical output distribution.

Reference baselines (all reuse the same cached features; no extra generation):
- S_random: cosine(phi(x_i), phi(x_j))   for unrelated j -- chance anchor.
- S_mis  : cosine(phi(x_i), phi(x_j+))   for unrelated j -- mismatched generation.
                                            The noise also differs (z_j != z_i), so
                                            this is reported as S_mis_random_pair.
                                            A strict same-noise mismatched control
                                            would require new generations.
- S_NN   : max_j cosine(phi(x_i), phi(x_j))  over j != i -- retrieval anchor
                                            (informative anchor, not strict ceiling).

This script does no generation and does not load the generative model.
"""
import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args():
    parser = argparse.ArgumentParser(description="ICOA metric over cached features.")
    parser.add_argument("--generated_bank_path", type=Path, required=True,
                        help="Path to generated_bank.pt produced by the generation-metrics pipeline.")
    parser.add_argument("--real_dinov2_features", type=Path, default=None,
                        help="Path to cached DINOv2 features of real train images (n=50000).")
    parser.add_argument("--gen_dinov2_features", type=Path, default=None,
                        help="Path to cached DINOv2 features of generated images.")
    parser.add_argument("--real_clip_features", type=Path, default=None,
                        help="Optional cached CLIP features of real train images.")
    parser.add_argument("--gen_clip_features", type=Path, default=None,
                        help="Optional cached CLIP features of generated images.")
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mismatched_seed", type=int, default=1234,
                        help="Seed for the random permutation used as mismatched/random anchors.")
    parser.add_argument("--nn_chunk_size", type=int, default=2048,
                        help="Chunk size for the streaming top-1 NN computation.")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Optionally subsample the evaluated images (for quick smoke runs).")
    return parser.parse_args()


def load_features(path):
    payload = torch.load(path, map_location="cpu")
    if isinstance(payload, dict):
        feats = payload.get("features")
        if feats is None:
            raise ValueError(f"Feature file {path} has no 'features' key.")
    else:
        feats = payload
    return F.normalize(feats.float(), dim=-1)


def derangement_permutation(n, seed):
    """Random permutation with no fixed points (no element maps to itself)."""
    rng = np.random.default_rng(int(seed))
    while True:
        perm = rng.permutation(int(n))
        if not np.any(perm == np.arange(int(n))):
            return torch.from_numpy(perm.astype(np.int64))
        # If any fixed points, swap them with the next index.
        fixed = np.where(perm == np.arange(int(n)))[0]
        for i in fixed:
            j = (int(i) + 1) % int(n)
            perm[i], perm[j] = perm[j], perm[i]
        if not np.any(perm == np.arange(int(n))):
            return torch.from_numpy(perm.astype(np.int64))


def paired_cosine(a, b):
    """Per-row cosine similarity for L2-normalized features."""
    return (a * b).sum(dim=-1)


def streaming_top1_nn(features, chunk_size, device):
    """For each row i, compute max_{j != i} <features[i], features[j]>. Returns CPU tensor."""
    n = features.shape[0]
    feats_dev = features.to(device, dtype=torch.float32)
    nn_sims = torch.full((n,), -float("inf"), dtype=torch.float32, device=device)
    nn_idx = torch.full((n,), -1, dtype=torch.long, device=device)
    for start in range(0, n, int(chunk_size)):
        end = min(n, start + int(chunk_size))
        chunk = feats_dev[start:end]                       # (B, D)
        sim = chunk @ feats_dev.t()                        # (B, n)
        # Mask the diagonal so a row never matches itself.
        rows = torch.arange(start, end, device=device)
        sim[torch.arange(end - start, device=device), rows] = -float("inf")
        chunk_max, chunk_arg = sim.max(dim=1)
        nn_sims[start:end] = chunk_max
        nn_idx[start:end] = chunk_arg
    return nn_sims.detach().cpu(), nn_idx.detach().cpu()


def compute_metrics(real_feats, gen_feats, perm, nn_chunk_size, device):
    """Return per-pair similarities and aggregate statistics."""
    n = real_feats.shape[0]
    s_match = paired_cosine(real_feats, gen_feats).numpy()              # match: real_i vs gen_i
    s_mis_pair = paired_cosine(real_feats, gen_feats[perm]).numpy()     # cross gen
    s_random = paired_cosine(real_feats, real_feats[perm]).numpy()      # cross real -- chance anchor
    nn_sims_t, nn_idx_t = streaming_top1_nn(real_feats, nn_chunk_size, device)
    s_nn = nn_sims_t.numpy()
    summary = {
        "n": int(n),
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


def write_csv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def write_notes(args, encoders_used):
    notes = [
        f"# ICOA: {args.run_name}",
        "",
        "## Inputs",
        f"- generated bank: `{args.generated_bank_path}`",
        f"- real DINOv2 features: `{args.real_dinov2_features}`",
        f"- gen  DINOv2 features: `{args.gen_dinov2_features}`",
        f"- real CLIP   features: `{args.real_clip_features}`",
        f"- gen  CLIP   features: `{args.gen_clip_features}`",
        "",
        "## Method",
        "- For each train image x_i, the generator was conditioned on q(c|x_i) and noise z_i.",
        "- ICOA = mean cosine(phi(x_i), phi(G(z_i, q(c|x_i)))) for a frozen visual encoder phi.",
        "- Reference anchors: random-pair (chance), mismatched-cross-gen-pair (different source AND different noise), top-1 retrieval NN.",
        "",
        "## Caveat on mismatched control",
        "- A strict mismatched control reuses the noise z_i with q(c|x_j), which requires fresh generation.",
        "- This script computes mismatched as cross-pair from existing single-noise generations,",
        "  so the noise differs (z_j != z_i). The lift S_match - S_mis_random_pair is therefore",
        "  noisier than the strict same-noise version and should be read as a lower-bound on the",
        "  conditioning-specific contribution.",
        "",
        f"## Encoders run: {', '.join(encoders_used)}",
    ]
    with open(args.outdir / "notes.md", "w") as f:
        f.write("\n".join(notes) + "\n")


def main():
    args = parse_args()
    if args.run_name is None:
        stem = args.generated_bank_path.parent.parent.parent.name
        args.run_name = f"{stem}_icoa_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    args.outdir.mkdir(parents=True, exist_ok=True)
    if args.real_dinov2_features is None and args.real_clip_features is None:
        raise ValueError("Provide at least one real-feature path (DINOv2 or CLIP).")

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"[icoa] device={device}")

    bank = torch.load(args.generated_bank_path, map_location="cpu")
    source_dataset_indices = bank["source_dataset_indices"].long()
    n_total = int(source_dataset_indices.numel())
    print(f"[icoa] generated bank: n={n_total}")

    # subsample if requested
    if args.max_samples is not None and int(args.max_samples) < n_total:
        rng = np.random.default_rng(int(args.seed))
        sel = np.sort(rng.choice(n_total, size=int(args.max_samples), replace=False))
        sel_t = torch.from_numpy(sel.astype(np.int64))
        source_dataset_indices = source_dataset_indices[sel_t]
        n = int(args.max_samples)
        print(f"[icoa] subsampled to n={n}")
    else:
        sel_t = torch.arange(n_total, dtype=torch.long)
        n = n_total

    encoder_summaries = {}
    encoders_used = []

    encoder_specs = []
    if args.real_dinov2_features is not None and args.gen_dinov2_features is not None:
        encoder_specs.append(("dinov2", args.real_dinov2_features, args.gen_dinov2_features))
    if args.real_clip_features is not None and args.gen_clip_features is not None:
        encoder_specs.append(("clip", args.real_clip_features, args.gen_clip_features))

    if not encoder_specs:
        raise ValueError("No matched real+generated feature pair available. "
                         "Provide --real_dinov2_features + --gen_dinov2_features, "
                         "or --real_clip_features + --gen_clip_features.")

    for encoder_name, real_path, gen_path in encoder_specs:
        print(f"[icoa] {encoder_name}: loading features ...")
        real_feats_full = load_features(real_path)
        gen_feats_full = load_features(gen_path)
        if real_feats_full.shape[0] != n_total or gen_feats_full.shape[0] != n_total:
            print(f"[icoa]   WARN feature counts mismatch generated bank: real={real_feats_full.shape[0]} "
                  f"gen={gen_feats_full.shape[0]} bank={n_total}")
        # Align: gen_feats[i] corresponds to source_dataset_indices[i] in the real cache.
        real_feats = real_feats_full[source_dataset_indices]
        gen_feats = gen_feats_full[sel_t]
        print(f"[icoa]   aligned: real {tuple(real_feats.shape)}  gen {tuple(gen_feats.shape)}")

        perm = derangement_permutation(n, seed=args.mismatched_seed)
        summary, per_image = compute_metrics(real_feats, gen_feats, perm, args.nn_chunk_size, device)
        encoder_summaries[encoder_name] = summary
        encoders_used.append(encoder_name)
        print(f"[icoa]   S_match={summary['S_match_mean']:.4f}  "
              f"S_mis_random_pair={summary['S_mis_random_pair_mean']:.4f}  "
              f"S_random={summary['S_random_mean']:.4f}  "
              f"S_NN={summary['S_NN_mean']:.4f}  "
              f"lift_pair={summary['ICOA_lift_pair']:.4f}")

        # Save per-image CSV.
        rows = []
        for i in range(n):
            rows.append({
                "row_idx": int(i),
                "source_dataset_idx": int(source_dataset_indices[i].item()),
                "s_match": float(per_image["s_match"][i]),
                "s_mis_random_pair": float(per_image["s_mis_random_pair"][i]),
                "s_random": float(per_image["s_random"][i]),
                "s_nn": float(per_image["s_nn"][i]),
                "nn_real_idx": int(per_image["nn_idx"][i]),
            })
        write_csv(args.outdir / f"per_image_{encoder_name}.csv", rows,
                  ["row_idx", "source_dataset_idx", "s_match", "s_mis_random_pair", "s_random", "s_nn", "nn_real_idx"])

    summary = {
        "run_name": args.run_name,
        "generated_bank_path": str(args.generated_bank_path),
        "real_dinov2_features": str(args.real_dinov2_features) if args.real_dinov2_features else None,
        "gen_dinov2_features":  str(args.gen_dinov2_features) if args.gen_dinov2_features else None,
        "real_clip_features":   str(args.real_clip_features)  if args.real_clip_features  else None,
        "gen_clip_features":    str(args.gen_clip_features)   if args.gen_clip_features   else None,
        "n_evaluated": n,
        "n_generated_total": n_total,
        "max_samples": int(args.max_samples) if args.max_samples is not None else None,
        "mismatched_seed": int(args.mismatched_seed),
        "encoders": encoder_summaries,
    }
    with open(args.outdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    write_notes(args, encoders_used)
    print(f"Wrote ICOA outputs to {args.outdir}")


if __name__ == "__main__":
    main()
