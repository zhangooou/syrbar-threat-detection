"""Screen retained features for capture dependence on assigned training CSVs only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def capture_moments(path, width, indices, label_index, medians, means, scales):
    columns = sorted([*indices, label_index])
    count = 0
    sums = np.zeros(len(indices))
    squares = np.zeros(len(indices))
    with pd.read_csv(
        path, header=0, names=list(range(width)), usecols=columns,
        encoding="utf-8-sig", encoding_errors="surrogateescape", chunksize=65_536,
        dtype={**dict.fromkeys(indices, np.float64), label_index: str},
        float_precision="round_trip",
    ) as reader:
        for block in reader:
            # Restrict to benign rows to avoid equating a different attack mix with a capture proxy.
            normal = block[label_index].str.strip() == "BENIGN"
            x = block.loc[normal, indices].to_numpy(copy=True)
            np.copyto(x, medians, where=~np.isfinite(x))
            x -= means
            x /= scales
            count += len(x)
            sums += x.sum(axis=0)
            squares += np.square(x).sum(axis=0)
    if not count:
        raise ValueError(f"No benign training rows in {path.name}")
    return count, sums, squares


def run(raw, report, output):
    audit = json.loads(report.read_text(encoding="utf-8"))
    prep = audit["preprocessing"]
    columns = audit["columns"]
    indices = [c["position_1_based"] - 1 for c in columns if c["decision"] == "retained_model_feature"]
    label_index, = [c["position_1_based"] - 1 for c in columns if c["decision"] == "target_not_a_predictor"]
    if [columns[i]["header"] for i in indices] != prep["feature_names"]:
        raise ValueError("The preprocessing schema and column audit disagree")
    medians, means, scales = (np.asarray(prep[k]) for k in ("median", "mean", "scale"))
    names = audit["split_files_in_priority_order"]["train"]
    groups = [capture_moments(raw / name, len(columns), indices, label_index, medians, means, scales)
              for name in names]
    n = np.asarray([g[0] for g in groups])
    sums = np.stack([g[1] for g in groups])
    total = n.sum()
    group_means = sums / n[:, None]
    overall = sums.sum(axis=0) / total
    between = np.sum(n[:, None] * np.square(group_means - overall), axis=0)
    variance_sum = np.sum([g[2] for g in groups], axis=0) - total * np.square(overall)
    values = np.divide(between, variance_sum, out=np.zeros_like(between), where=variance_sum > 0)
    values = np.clip(values, 0, 1)
    features = [
        {"feature": name, "capture_variance_fraction": float(values[i]) if variance_sum[i] > 0 else None,
         "capture_standardized_means": dict(zip(names, group_means[:, i].tolist()))}
        for i, name in enumerate(prep["feature_names"])
    ]
    features.sort(key=lambda v: (v["capture_variance_fraction"] is None, -(v["capture_variance_fraction"] or 0)))
    result = {
        "population": "Benign assigned training rows before deduplication, with the train-fitted median and standardization.",
        "statistic": "Fraction of variation explained by differences between capture means (one-way eta-squared).",
        "interpretation": "Screen for capture proxies; mean separation is not proof of leakage, and low separation does not exclude nonlinear leakage. No feature was dropped or selected based on this screen.",
        "capture_rows": dict(zip(names, n.tolist())), "features": features,
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--split-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.raw, args.split_audit, args.output)


if __name__ == "__main__":
    main()
