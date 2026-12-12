#!/usr/bin/env python3
"""Aggregate concept metric seed summaries into mean +/- 2 sigma tables."""

import argparse
import csv
import json
import math
import re
from pathlib import Path

import numpy as np


SEED_RE = re.compile(r"seed(\d+)$")
RUN_SEED_RE = re.compile(r"_seed\d+$")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--npc_root", type=Path, action="append", default=[])
    parser.add_argument("--cac_root", type=Path, action="append", default=[])
    parser.add_argument("--linear_probe_root", type=Path, action="append", default=[])
    parser.add_argument("--outdir", type=Path, required=True)
    parser.add_argument("--assume_missing_seed", type=int, default=0)
    return parser.parse_args()


def load_json(path):
    with open(path) as f:
        return json.load(f)


def numeric(value):
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def get_path(data, path):
    cur = data
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def infer_seed(path, default_seed):
    for part in reversed(path.parts):
        match = SEED_RE.match(part)
        if match:
            return int(match.group(1))
    data = load_json(path)
    if isinstance(data, dict) and "seed" in data:
        parsed = numeric(data["seed"])
        if parsed is not None:
            return int(parsed)
    return int(default_seed)


def infer_variant(path, seed):
    parent = path.parent
    if parent.name == f"seed{seed}":
        variant = parent.parent.name
    else:
        data = load_json(path)
        variant = data.get("run_name") if isinstance(data, dict) else None
        if not variant:
            variant = parent.name
    variant = RUN_SEED_RE.sub("", str(variant))
    for suffix in ["_linear_probe", "_nonlinear_probe"]:
        if variant.endswith(suffix):
            variant = variant[: -len(suffix)]
    return variant


def metric_value_rows(metric_name, rows, id_fields):
    grouped = {}
    for row in rows:
        value = numeric(row.get("value"))
        if value is None:
            continue
        key = tuple(row.get(field, "") for field in id_fields)
        grouped.setdefault(key, []).append((int(row["seed"]), value, str(row["path"])))

    out = []
    for key, values in sorted(grouped.items()):
        values = sorted(values)
        vals = np.array([value for _, value, _ in values], dtype=np.float64)
        n = int(vals.size)
        std = float(np.std(vals, ddof=1)) if n >= 2 else None
        out_row = {
            "metric_family": metric_name,
            **{field: key[idx] for idx, field in enumerate(id_fields)},
            "n": n,
            "seeds": ",".join(str(seed) for seed, _, _ in values),
            "mean": float(np.mean(vals)),
            "std": std,
            "two_sigma": None if std is None else 2.0 * std,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "paths": "|".join(path for _, _, path in values),
        }
        out.append(out_row)
    return out


def add_value(rows, path, variant, seed, metric, value, **extra):
    value = numeric(value)
    if value is None:
        return
    rows.append(
        {
            "path": str(path),
            "variant": variant,
            "seed": int(seed),
            "metric": metric,
            "value": value,
            **extra,
        }
    )


def collect_npc(root, default_seed):
    rows = []
    for path in sorted(root.glob("**/embedding_coverage_summary.json")):
        data = load_json(path)
        seed = infer_seed(path, default_seed)
        variant = infer_variant(path, seed)
        add_value(rows, path, variant, seed, "effective_components", data.get("effective_components"), encoder="")
        add_value(rows, path, variant, seed, "selected_effective_components", data.get("selected_effective_components"), encoder="")
        for encoder, enc_data in sorted(data.get("encoders", {}).items()):
            for metric in [
                "mean_compactness",
                "mean_pairwise_spread",
                "prototype_nearest_separation_mean",
                "prototype_separation_mean",
                "separation_ratio",
                "energy_nearest_distance_mean",
                "energy_separation_ratio",
                "effective_prototype_rank",
                "silhouette",
            ]:
                add_value(rows, path, variant, seed, metric, enc_data.get(metric), encoder=encoder)
            for source_key in ["knn_purity", "knn_purity_leave_source_out"]:
                for m_key, stats in sorted(enc_data.get(source_key, {}).items()):
                    if not isinstance(stats, dict):
                        add_value(rows, path, variant, seed, f"{source_key}.{m_key}", stats, encoder=encoder)
                        continue
                    for stat_key in ["npc_micro", "npc_macro", "purity_micro", "purity_macro"]:
                        add_value(
                            rows,
                            path,
                            variant,
                            seed,
                            f"{source_key}.{m_key}.{stat_key}",
                            stats.get(stat_key),
                            encoder=encoder,
                        )
    return rows


def collect_cac(root, default_seed):
    rows = []
    for path in sorted(root.glob("**/summary.json")):
        data = load_json(path)
        if "overall" not in data:
            continue
        seed = infer_seed(path, default_seed)
        variant = infer_variant(path, seed)
        for encoder, enc_data in sorted(data.get("overall", {}).items()):
            if not isinstance(enc_data, dict):
                continue
            add_value(
                rows,
                path,
                variant,
                seed,
                "zero_minus_control_mean_magnitude",
                enc_data.get("zero_minus_control_mean_magnitude"),
                encoder=encoder,
            )
            for intervention in ["half", "zero", "control_zero", "second_high_zero"]:
                stats = enc_data.get(intervention, {})
                for metric in ["mean_direction_consistency", "mean_magnitude", "median_magnitude"]:
                    add_value(rows, path, variant, seed, f"{intervention}.{metric}", stats.get(metric), encoder=encoder)
    return rows


def collect_linear_probe(root, default_seed):
    rows = []
    for path in sorted(root.glob("**/summary.json")):
        data = load_json(path)
        if "aggregate" not in data:
            continue
        seed = infer_seed(path, default_seed)
        variant = infer_variant(path, seed)
        for encoder, encoder_data in sorted(data.get("aggregate", {}).items()):
            for baseline, baseline_data in sorted(encoder_data.items()):
                for metric in ["flavor_a.mean_r2", "flavor_a.median_r2", "flavor_a.ridge_lambda_mean"]:
                    add_value(
                        rows,
                        path,
                        variant,
                        seed,
                        metric,
                        get_path(baseline_data, metric),
                        encoder=encoder,
                        baseline=baseline,
                    )
                for metric in ["flavor_b.acc", "flavor_b.acc_adj", "flavor_b.acc_macro", "flavor_b.p_chance"]:
                    add_value(
                        rows,
                        path,
                        variant,
                        seed,
                        metric,
                        get_path(baseline_data, metric),
                        encoder=encoder,
                        baseline=baseline,
                    )
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row.keys()})
    preferred = [
        "metric_family",
        "variant",
        "encoder",
        "baseline",
        "metric",
        "n",
        "seeds",
        "mean",
        "std",
        "two_sigma",
        "min",
        "max",
        "paths",
    ]
    fields = [field for field in preferred if field in fields] + [field for field in fields if field not in preferred]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: "" if row.get(field) is None else row.get(field, "") for field in fields})


def build_completion(rows, expected_seeds=(0, 1, 2)):
    expected = set(expected_seeds)
    completion = {}
    for row in rows:
        key = (row.get("metric_family"), row.get("variant"), row.get("encoder", ""), row.get("baseline", ""), row.get("metric"))
        completion.setdefault(key, set()).update(int(seed) for seed in str(row.get("seeds", "")).split(",") if seed != "")
    out = []
    for key, seeds in sorted(completion.items()):
        missing = sorted(expected - seeds)
        out.append(
            {
                "metric_family": key[0],
                "variant": key[1],
                "encoder": key[2],
                "baseline": key[3],
                "metric": key[4],
                "seeds": ",".join(str(seed) for seed in sorted(seeds)),
                "missing_seeds": ",".join(str(seed) for seed in missing),
                "complete": not missing,
            }
        )
    return out


def main():
    args = parse_args()
    npc_rows = [row for root in args.npc_root for row in collect_npc(root, args.assume_missing_seed)]
    cac_rows = [row for root in args.cac_root for row in collect_cac(root, args.assume_missing_seed)]
    linear_rows = [row for root in args.linear_probe_root for row in collect_linear_probe(root, args.assume_missing_seed)]

    npc_agg = metric_value_rows("npc", npc_rows, ["variant", "encoder", "metric"])
    cac_agg = metric_value_rows("cac", cac_rows, ["variant", "encoder", "metric"])
    linear_agg = metric_value_rows("linear_probe", linear_rows, ["variant", "encoder", "baseline", "metric"])
    all_agg = npc_agg + cac_agg + linear_agg

    args.outdir.mkdir(parents=True, exist_ok=True)
    write_csv(args.outdir / "npc_mean_2sigma.csv", npc_agg)
    write_csv(args.outdir / "cac_mean_2sigma.csv", cac_agg)
    write_csv(args.outdir / "linear_probe_mean_2sigma.csv", linear_agg)
    write_csv(args.outdir / "all_mean_2sigma.csv", all_agg)
    completion = build_completion(all_agg)
    write_csv(args.outdir / "completion_audit.csv", completion)
    with open(args.outdir / "aggregate_summary.json", "w") as f:
        json.dump(
            {
                "num_raw_rows": {
                    "npc": len(npc_rows),
                    "cac": len(cac_rows),
                    "linear_probe": len(linear_rows),
                },
                "num_aggregate_rows": {
                    "npc": len(npc_agg),
                    "cac": len(cac_agg),
                    "linear_probe": len(linear_agg),
                    "all": len(all_agg),
                },
                "completion": {
                    "rows": len(completion),
                    "complete_rows": sum(1 for row in completion if row["complete"]),
                    "incomplete_rows": sum(1 for row in completion if not row["complete"]),
                },
            },
            f,
            indent=2,
        )
    print(f"Wrote aggregate tables to {args.outdir}")


if __name__ == "__main__":
    main()
