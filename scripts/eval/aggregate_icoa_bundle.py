#!/usr/bin/env python3
"""Aggregate per-bank ICOA summaries into mean ± 2σ across seeds.

Usage:
    python scripts/eval/aggregate_icoa_bundle.py <bundle_dir>

Walks <bundle_dir>/<variant>_seed<N>/summary.json files, groups by variant,
and prints / saves a markdown + CSV table with mean ± 2*std across seeds for
S_match, S_mis_random_pair, S_random, S_NN, ICOA_lift_pair per encoder.
"""
import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


SEED_RE = re.compile(r"^(?P<variant>.+)_seed(?P<seed>\d+)$")
METRICS = ["S_match_mean", "S_mis_random_pair_mean", "S_random_mean",
           "S_NN_mean", "ICOA_lift_pair", "S_match_minus_random"]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("bundle_dir", type=Path)
    parser.add_argument("--out_csv", type=Path, default=None)
    parser.add_argument("--out_md", type=Path, default=None)
    return parser.parse_args()


def load_summaries(bundle_dir):
    """Return {variant: {seed: summary_dict}}."""
    grouped = defaultdict(dict)
    for sub in sorted(bundle_dir.iterdir()):
        if not sub.is_dir():
            continue
        match = SEED_RE.match(sub.name)
        if not match:
            continue
        summary_path = sub / "summary.json"
        if not summary_path.exists():
            continue
        with open(summary_path) as f:
            summary = json.load(f)
        grouped[match["variant"]][int(match["seed"])] = summary
    return grouped


def aggregate_variant(seed_summaries):
    """For one variant, return per-encoder dict of per-metric mean/std/n."""
    per_encoder_metrics = defaultdict(lambda: defaultdict(list))
    for seed, summary in seed_summaries.items():
        encoders = summary.get("encoders", {})
        for encoder_name, encoder_summary in encoders.items():
            for metric in METRICS:
                if metric in encoder_summary:
                    per_encoder_metrics[encoder_name][metric].append((seed, encoder_summary[metric]))

    output = {}
    for encoder_name, metric_dict in per_encoder_metrics.items():
        out_metrics = {}
        for metric, seed_values in metric_dict.items():
            values = np.array([v for _, v in seed_values], dtype=np.float64)
            out_metrics[metric] = {
                "n_seeds": int(len(values)),
                "seeds": sorted(int(s) for s, _ in seed_values),
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "values": [float(v) for v in values],
            }
        output[encoder_name] = out_metrics
    return output


def fmt(mean, two_sigma, n):
    if n <= 1:
        return f"{mean:.4f} (n=1)"
    return f"{mean:.4f} ± {two_sigma:.4f}"


def render_markdown(aggregates, header_metrics=None):
    if header_metrics is None:
        header_metrics = ["S_match_mean", "S_mis_random_pair_mean", "S_random_mean",
                          "S_NN_mean", "ICOA_lift_pair"]
    lines = []
    encoders = sorted({enc for enc_dict in aggregates.values() for enc in enc_dict})
    for encoder in encoders:
        lines.append(f"## {encoder}")
        lines.append("")
        col_headers = ["variant", "n_seeds"] + header_metrics
        lines.append("| " + " | ".join(col_headers) + " |")
        lines.append("|" + "|".join(["---"] * len(col_headers)) + "|")
        for variant in sorted(aggregates):
            enc_dict = aggregates[variant].get(encoder, {})
            if not enc_dict:
                continue
            n_seeds = max((v["n_seeds"] for v in enc_dict.values()), default=0)
            row = [variant, str(n_seeds)]
            for metric in header_metrics:
                if metric in enc_dict:
                    m = enc_dict[metric]
                    row.append(fmt(m["mean"], 2 * m["std"], m["n_seeds"]))
                else:
                    row.append("--")
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    return "\n".join(lines)


def render_csv_rows(aggregates):
    rows = []
    for variant in sorted(aggregates):
        for encoder, enc_dict in aggregates[variant].items():
            for metric, m in enc_dict.items():
                rows.append({
                    "variant": variant,
                    "encoder": encoder,
                    "metric": metric,
                    "n_seeds": m["n_seeds"],
                    "seeds": ",".join(str(s) for s in m["seeds"]),
                    "mean": m["mean"],
                    "std": m["std"],
                    "two_sigma": 2 * m["std"],
                    "values": ";".join(f"{v:.6f}" for v in m["values"]),
                })
    return rows


def main():
    args = parse_args()
    if not args.bundle_dir.exists():
        sys.exit(f"bundle dir not found: {args.bundle_dir}")
    grouped = load_summaries(args.bundle_dir)
    if not grouped:
        sys.exit(f"no per-bank summaries found under {args.bundle_dir}")
    aggregates = {variant: aggregate_variant(seeds) for variant, seeds in grouped.items()}

    md = render_markdown(aggregates)
    print(md)

    if args.out_md is None:
        args.out_md = args.bundle_dir / "aggregate_summary.md"
    args.out_md.write_text(md + "\n")
    print(f"[aggregate] wrote {args.out_md}")

    if args.out_csv is None:
        args.out_csv = args.bundle_dir / "aggregate_summary.csv"
    fields = ["variant", "encoder", "metric", "n_seeds", "seeds",
              "mean", "std", "two_sigma", "values"]
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in render_csv_rows(aggregates):
            writer.writerow(row)
    print(f"[aggregate] wrote {args.out_csv}")


if __name__ == "__main__":
    main()
