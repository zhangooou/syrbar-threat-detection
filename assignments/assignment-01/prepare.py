"""Prepare the audited CIC-IDS2017 flow CSVs for Assignment 1, offline."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tempfile
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler


# Tuple order is also the tie-break within a split; rows are kept in CSV order.
SPLIT_FILES = {
    "train": (
        "Monday-WorkingHours.pcap_ISCX.csv",
        "Wednesday-workingHours.pcap_ISCX.csv",
        "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
        "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    ),
    "val": ("Tuesday-WorkingHours.pcap_ISCX.csv",),
    "test": (
        "Friday-WorkingHours-Morning.pcap_ISCX.csv",
        "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    ),
}
BENIGN = "BENIGN"
RATE_FEATURE = "Flow Packets/s"
DOMINANT_PER_MILLE = 999
CHUNK_ROWS = 50_000
ID_NAMES = {
    "flowid", "sourceip", "srcip", "destinationip", "destip", "dstip",
    "sourceport", "srcport", "destinationport", "destport", "dstport",
    "protocolid", "timestamp", "datetime", "captureday", "capturefile",
    "captureid", "sessionid", "target", "attacktype",
}
NONFINITE = ("nan", "positive_infinity", "negative_infinity")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def header_key(name: str) -> str:
    return "".join(c for c in name.casefold() if c.isalnum())


def display_label(text: str) -> str:
    """Match the source audit: strip whitespace; decode invalid UTF-8 bytes as CP1252."""
    return "".join(
        bytes([ord(c) - 0xDC00]).decode("cp1252", "replace")
        if 0xDC80 <= ord(c) <= 0xDCFF else c
        for c in text.strip()
    )


def verify_inputs(raw: Path, manifest: dict):
    captures = {entry["file"]: entry for entry in manifest["captures"]}
    assigned = [name for names in SPLIT_FILES.values() for name in names]
    expected = set(assigned)
    if len(assigned) != len(expected):
        raise ValueError("Each capture must be assigned exactly once")
    actual = {p.name for p in raw.iterdir() if p.is_file() and p.suffix.lower() == ".csv"}
    if actual != expected:
        raise ValueError(f"Unexpected CSV inventory: missing={sorted(expected - actual)}, extra={sorted(actual - expected)}")
    if set(captures) != expected or len(manifest["captures"]) != len(expected):
        raise ValueError("Audit must contain exactly one record for each prescribed CSV")
    if manifest["file_count"] != len(expected):
        raise ValueError("Audit file_count disagrees with the prescribed CSV inventory")
    fields = manifest["columns"]
    if len(fields) != manifest["column_count_including_label"]:
        raise ValueError("Audit column count disagrees with its header")
    for name, meta in captures.items():
        path = raw / name
        if path.stat().st_size != meta["bytes"] or sha256_file(path) != meta["sha256"]:
            raise ValueError(f"Size or SHA-256 differs from the audit for {name}")
        with path.open(encoding="utf-8-sig", errors="surrogateescape", newline="") as stream:
            header = [name.strip() for name in next(csv.reader(stream), [])]
        if header != fields:
            raise ValueError(f"Positional header differs from the audit for {name}")
        if meta["rows"] < 1 or meta["blank_lines"] or meta["repeated_headers"]:
            raise ValueError(f"Expected data rows with no blank lines or repeated headers in {name}")
    if sum(meta["rows"] for meta in captures.values()) != manifest["totals"]["rows"]:
        raise ValueError("Audit total rows disagree with its capture counts")
    return fields, captures


def column_layout(fields):
    """Identify exclusions by name and both duplicate header columns by position."""
    keys = [header_key(name) for name in fields]
    if keys.count("label") != 1 or keys.count("fwdheaderlength") != 2:
        raise ValueError("Expected exactly one Label and two Fwd Header Length columns")
    if keys.count("destinationport") != 1 or fields.count(RATE_FEATURE) != 1:
        raise ValueError("Expected exactly one Destination Port and one Flow Packets/s column")
    label = keys.index("label")
    header_a, header_b = (i for i, key in enumerate(keys) if key == "fwdheaderlength")
    notes = []
    for i, key in enumerate(keys):
        reason = (
            "target_not_a_predictor" if i == label else
            "service_and_capture_proxy" if key == "destinationport" else
            "identifier_or_label_proxy" if key in ID_NAMES else
            "positional_duplicate_verified_equal" if i == header_b else None
        )
        notes.append({"position_1_based": i + 1, "header": fields[i], "decision": reason})
    candidate = [i for i, entry in enumerate(notes) if entry["decision"] is None]
    if len({keys[i] for i in candidate}) != len(candidate):
        raise ValueError("Unexpected duplicate candidate feature headers")
    return notes, candidate, label, header_a, header_b


def read_capture(path, target, label_ids, flags, width, candidate, label, header_a, header_b, label_to_id):
    numeric = candidate + [header_b]
    types = {i: np.float64 for i in numeric} | {label: str}
    # Pass numeric positions as unique temporary names. This prevents pandas
    # renaming or coalescing the two equal display headers before comparison.
    missing = ["", "nan", "NaN", "NAN", "na", "NA", "null", "NULL", "n/a", "N/A", "<na>", "<NA>"]
    counts = np.zeros((len(candidate), len(NONFINITE)), dtype=np.int64)
    labels = Counter()
    pos = 0
    with pd.read_csv(
        path, encoding="utf-8-sig", encoding_errors="surrogateescape",
        header=0, names=list(range(width)), usecols=sorted(types), dtype=types,
        keep_default_na=False, na_values=dict.fromkeys(numeric, missing), skip_blank_lines=False,
        float_precision="round_trip", chunksize=CHUNK_ROWS,
    ) as reader:
        for chunk in reader:
            end = pos + len(chunk)
            if end > len(target):
                raise ValueError(f"Parsed more data rows than audited for {path.name}")
            a = chunk[header_a].to_numpy()
            b = chunk[header_b].to_numpy()
            different = (a != b) & ~(np.isnan(a) & np.isnan(b))
            if different.any():
                first = pos + int(np.argmax(different)) + 1
                raise ValueError(
                    f"{path.name} data row {first}: positional Fwd Header Length columns differ; "
                    "refusing to discard either one or write prepared artifacts"
                )
            block = target[pos:end]
            for j, i in enumerate(candidate):
                block[:, j] = chunk[i].to_numpy()
            for bit, check in enumerate((np.isnan, np.isposinf, np.isneginf)):
                mask = check(block)
                counts[:, bit] += mask.sum(axis=0)
                flags[pos:end] |= mask.any(axis=1).astype(np.uint8) << bit
                block[mask] = np.nan
            # Apply the raw audit's decoding to distinct tokens, not every row.
            normalized = {value: display_label(value) for value in chunk[label].unique()}
            names = chunk[label].map(normalized)
            ids = names.map(label_to_id)
            if ids.isna().any():
                raise ValueError(f"Missing or unaudited labels in {path.name}")
            label_ids[pos:end] = ids.to_numpy(dtype=label_ids.dtype)
            labels.update({name: int(n) for name, n in names.value_counts().items()})
            pos = end
    if pos != len(target):
        raise ValueError(f"Parsed {pos:,} rather than {len(target):,} audited data rows in {path.name}")
    return dict(sorted(labels.items())), counts


def fit_features(train, candidate, columns):
    selected, medians = [], []
    for j, i in enumerate(candidate):
        finite = train[:, j]
        finite = finite[np.isfinite(finite)]  # one column at a time, not a matrix copy
        n = len(finite)
        if n:
            _, counts = np.unique(finite, return_counts=True)
            dominant = int(counts.max())
            distinct = int(len(counts))
        else:
            dominant = distinct = 0
        fraction = dominant / n if n else None
        if not n:
            decision = "all_train_values_missing"
        elif distinct == 1:
            decision = "exactly_constant_on_finite_train"
        elif 1000 * dominant >= DOMINANT_PER_MILLE * n:
            decision = "near_constant_on_finite_train"
        else:
            decision = "retained_model_feature"
            selected.append(j)
            medians.append(float(np.median(finite, overwrite_input=True)))
        columns[i].update(
            decision=decision,
            train_finite=n,
            train_missing=len(train) - n,
            train_distinct_finite=distinct,
            train_dominant_count=dominant,
            train_dominant_fraction=fraction,
        )
    if not selected:
        raise ValueError("No features remain after applying the train-only pruning rule")
    return selected, np.asarray(medians, dtype=np.float64)


def imputed_batches(matrix, selected, medians):
    for start in range(0, len(matrix), CHUNK_ROWS):
        rows = matrix[start:start + CHUNK_ROWS, selected]
        # Mixed NumPy indexing creates a copy here; raw rates and flags stay intact.
        np.copyto(rows, medians, where=np.isnan(rows))
        yield start, rows


def transform(matrix, train_end, selected, medians):
    scaler = StandardScaler(copy=False)
    for _, rows in imputed_batches(matrix[:train_end], selected, medians):
        scaler.partial_fit(rows)
    result = np.empty((len(matrix), len(selected)), dtype=np.float32)
    for start, rows in imputed_batches(matrix, selected, medians):
        block = result[start:start + len(rows)]
        block[:] = scaler.transform(rows)
        if not np.isfinite(block).all():
            raise ValueError("Nonfinite output after scaling and float32 conversion")
        # Canonicalize signed zero; float32 values themselves define equivalence.
        block[block == 0] = 0
    return result, scaler


def duplicate_audit(matrix, split_ids, label_ids, y):
    hash_type = np.dtype([("first", "<u8"), ("second", "<u8")])
    digests = np.empty(len(matrix), dtype=hash_type)
    for start in range(0, len(matrix), CHUNK_ROWS):
        block = np.ascontiguousarray(matrix[start:start + CHUNK_ROWS], dtype="<f4")
        digests[start:start + len(block)] = np.fromiter(
            (hashlib.blake2b(row, digest_size=16).digest() for row in block),
            dtype="S16", count=len(block),
        ).view(hash_type)
    order = np.argsort(digests, kind="stable")
    sorted_hashes = digests[order]
    starts = np.r_[0, 1 + np.flatnonzero(sorted_hashes[1:] != sorted_hashes[:-1])]
    sizes = np.diff(np.r_[starts, len(order)])
    keep = np.zeros(len(matrix), dtype=bool)
    keep[order[starts]] = True
    # Everything label-aware below is diagnostic only. Winners are already fixed.
    width = len(SPLIT_FILES)
    sorted_splits = split_ids[order]
    pre = [np.add.reduceat(sorted_splits == i, starts, dtype=np.int32) for i in range(width)]
    sorted_keep = keep[order]
    post = [np.add.reduceat((sorted_splits == i) & sorted_keep, starts, dtype=np.int32) for i in range(width)]

    def summarize(counts):
        names = list(SPLIT_FILES)
        pairs = {}
        for i, j in combinations(range(width), 2):
            shared = (counts[i] > 0) & (counts[j] > 0)
            pairs[f"{names[i]}__{names[j]}"] = {
                "shared_hashes": int(shared.sum()),
                f"rows_in_{names[i]}": int(counts[i][shared].sum()),
                f"rows_in_{names[j]}": int(counts[j][shared].sum()),
            }
        return {
            "cross_split_pairs": pairs,
            "within_split_duplicate_rows_after_first": {
                name: int(np.maximum(v - 1, 0).sum()) for name, v in zip(names, counts)
            },
        }

    def conflicts(values):
        values = values[order]
        mixed = np.minimum.reduceat(values, starts) != np.maximum.reduceat(values, starts)
        cross = sum(v > 0 for v in pre) > 1
        return {"hash_groups": int(mixed.sum()), "rows": int(sizes[mixed].sum()),
                "hash_groups_spanning_splits": int((mixed & cross).sum())}

    before = summarize(pre)
    before.update(
        duplicate_hash_groups=int((sizes > 1).sum()),
        rows_in_duplicate_hash_groups=int(sizes[sizes > 1].sum()),
        original_label_conflicts=conflicts(label_ids),
        binary_label_conflicts=conflicts(y),
    )
    after = summarize(post)
    if not np.all(sum(post) == 1):
        raise RuntimeError("Duplicate filter did not retain exactly one row per hash")
    # The checked one-row invariant implies zero duplicate groups/conflicts in the output.
    after.update(
        duplicate_hash_groups=0,
        rows_in_duplicate_hash_groups=0,
        original_label_conflicts={"hash_groups": 0, "rows": 0, "hash_groups_spanning_splits": 0},
        binary_label_conflicts={"hash_groups": 0, "rows": 0, "hash_groups_spanning_splits": 0},
    )
    return keep, {
        "policy": "One row per hash, first by train > val > test, then listed capture order, then CSV row. Labels never choose the winner; no resampling or class balancing.",
        "comparison": "BLAKE2b-128 of final finite little-endian float32 feature bytes in exported order, with signed zero canonicalized.",
        "limitations": "Hashes are not byte-compared on matches (a collision is theoretically possible). Dropping predictors, imputation and float32 rounding can merge distinct source flows. Exact numeric matching does not detect similar flows or shared sessions.",
        "before": before,
        "after": after,
    }


def class_summary(ids, labels):
    counts = {str(labels[i]): int(n) for i, n in enumerate(np.bincount(ids, minlength=len(labels))) if n}
    benign = counts.get(BENIGN, 0)
    attacks = len(ids) - benign
    return {"rows": len(ids), "original_class_counts": counts,
            "binary_class_counts": {"benign_0": benign, "attack_1": attacks},
            "attack_prevalence": attacks / len(ids) if len(ids) else None}


def flag_summary(flags):
    return {"rows_with_any_nonfinite": int(np.count_nonzero(flags)),
            **{f"rows_with_{kind}": int(np.count_nonzero(flags & (1 << bit)))
               for bit, kind in enumerate(NONFINITE)},
            "rows_finite_in_all_candidate_features": int(np.count_nonzero(flags == 0))}


def prepare(raw: Path, audit_path: Path, output: Path):
    manifest_bytes = audit_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    fields, captures = verify_inputs(raw, manifest)
    columns, candidate, label, header_a, header_b = column_layout(fields)
    labels = np.asarray(sorted(manifest["class_counts"]), dtype=str)
    label_to_id = {name: i for i, name in enumerate(labels)}
    n_rows = manifest["totals"]["rows"]
    # Column-major staging keeps exact per-column statistics cache-friendly.
    matrix = np.empty((n_rows, len(candidate)), dtype=np.float64, order="F")
    flags = np.zeros(n_rows, dtype=np.uint8)
    ids = np.empty(n_rows, dtype=np.int32)
    split_ids = np.empty(n_rows, dtype=np.uint8)
    split_ranges, capture_ranges, capture_audit = {}, {}, {}
    test_capture_ids = np.empty(sum(captures[name]["rows"] for name in SPLIT_FILES["test"]), dtype=np.intp)
    test_rows = np.empty(len(test_capture_ids), dtype=np.int32)
    pos = 0
    for split_id, (split, files) in enumerate(SPLIT_FILES.items()):
        start = pos
        for capture_id, name in enumerate(files):
            meta = captures[name]
            region = slice(pos, pos + meta["rows"])
            counts, nonfinite = read_capture(
                raw / name, matrix[region], ids[region], flags[region], len(fields),
                candidate, label, header_a, header_b, label_to_id,
            )
            if counts != meta["class_counts"]:
                raise ValueError(f"Parsed class counts differ from the audit for {name}")
            capture_ranges[name] = region
            capture_audit[name] = {
                "split": split,
                "verified_sha256": meta["sha256"],
                "bytes": meta["bytes"],
                "nonfinite_cells_by_candidate_feature": {
                    fields[i]: {kind: int(count) for kind, count in zip(NONFINITE, v)}
                    for i, v in zip(candidate, nonfinite) if v.any()
                },
            }
            if split == "test":
                test_region = slice(pos - start, region.stop - start)
                test_capture_ids[test_region] = capture_id
                test_rows[test_region] = np.arange(1, meta["rows"] + 1)
            pos = region.stop
        split_ranges[split] = slice(start, pos)
        split_ids[start:pos] = split_id
    assigned_label_counts = class_summary(ids, labels)["original_class_counts"]
    if assigned_label_counts != manifest["class_counts"]:
        raise ValueError("Parsed global class counts differ from the audit")
    y = (ids != label_to_id[BENIGN]).astype(np.uint8)

    train = split_ranges["train"]
    selected, medians = fit_features(matrix[train], candidate, columns)
    feature_names = [fields[candidate[j]] for j in selected]
    rates = matrix[:, candidate.index(fields.index(RATE_FEATURE))].copy()
    x, scaler = transform(matrix, train.stop, selected, medians)
    del matrix
    keep, duplicates = duplicate_audit(x, split_ids, ids, y)
    retained_count = int(keep.sum())

    def audited_region(region, with_shares=False):
        kept = keep[region]
        assigned = class_summary(ids[region], labels)
        retained = class_summary(ids[region][kept], labels)
        if with_shares:
            assigned["fraction_of_assigned_dataset"] = assigned["rows"] / n_rows
            retained["fraction_of_retained_dataset"] = retained["rows"] / retained_count
        return {"assigned": {**assigned, **flag_summary(flags[region])},
                "retained": {**retained, **flag_summary(flags[region][kept])},
                "rows_removed_by_dedup": int((~kept).sum())}

    for name, region in capture_ranges.items():
        capture_audit[name].update(audited_region(region))
    splits = {split: audited_region(region, with_shares=True) for split, region in split_ranges.items()}
    retained_train_rates = rates[train][keep[train]]
    finite_train_rates = retained_train_rates[np.isfinite(retained_train_rates)]
    if not len(finite_train_rates):
        raise ValueError(f"No finite {RATE_FEATURE} values in retained train for the shift threshold")
    threshold = float(np.quantile(finite_train_rates, 0.90, method="linear"))
    test = split_ranges["test"]
    test_kept = keep[test]
    retained_test_rates = rates[test][test_kept]
    finite_test = np.isfinite(retained_test_rates)
    shifted = finite_test & (retained_test_rates > threshold)
    retained_test_ids = ids[test][test_kept]
    report = {
        "raw_audit_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "split_design": "Frozen nonchronological whole-capture holdout. No CSV is shared across splits. No session IDs or timestamps are available to verify session independence. Attack type and capture conditions are confounded.",
        "split_files_in_priority_order": SPLIT_FILES,
        "row_test_definition": "Original 1-based data-row index, excluding the single CSV header; joins to the CSV named in capture_test.",
        "label_test_definition": "Original multiclass CSV labels with surrounding whitespace stripped; UTF-8 with Windows-1252 fallback for undecodable bytes, matching the raw audit. Binary labels are BENIGN=0 and all other source classes=1.",
        "captures": capture_audit,
        "splits": splits,
        "columns": columns,
        "duplicate_header_check": {
            "positions_1_based": [header_a + 1, header_b + 1],
            "rows_checked": n_rows, "mismatching_rows": 0,
            "policy": "Compare parsed numeric values by position before missing-value conversion, treating paired NaNs as equal. Keep only the first column if every row matches; abort on the first mismatch.",
        },
        "nonfinite_scope": "Row flags and per-feature cell counts refer to numeric candidates after schema exclusions and before train-only pruning or imputation. NaN includes recognized missing tokens; all NaN and infinite values are treated as missing.",
        "preprocessing": {
            "fit_population": "All assigned train rows before deduplication. The fitted transform defines the model vectors used for deduplication; this avoids circular fitting and never reads validation/test statistics.",
            "prune_rule": "Drop all-missing and exact constants; also drop when a single exact value accounts for at least 99.9% of finite training values. This fixed, unit-independent rule removes almost invariant columns without being driven by scale or missingness; rare potentially useful signals may be removed.",
            "near_constant_min_dominant_fraction": DOMINANT_PER_MILLE / 1000,
            "imputation": "Replace all nonfinite retained-feature values with the median of finite assigned training values for that feature.",
            "scaling": "sklearn StandardScaler.partial_fit on median-imputed assigned training batches; transform in float64 then cast to float32.",
            "batch_rows": CHUNK_ROWS,
            "feature_names": feature_names,
            "median": medians.tolist(), "mean": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(), "variance": scaler.var_.tolist(),
            "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        },
        "duplicates": duplicates,
        "shift": {
            "feature": RATE_FEATURE,
            "quantile": 0.90, "quantile_method": "linear", "threshold": threshold,
            "threshold_population": "Finite original parsed values from retained training rows, before imputation and scaling.",
            "definition": "Finite original test value strictly greater than threshold. A tie or nonfinite value is False and belongs to the complementary slice.",
            "finite_retained_train_rows": len(finite_train_rates),
            "nonfinite_retained_train_rows": len(retained_train_rates) - len(finite_train_rates),
            "nonfinite_retained_test_rows": int((~finite_test).sum()),
            "high_rate_test": class_summary(retained_test_ids[shifted], labels),
            "complementary_test": class_summary(retained_test_ids[~shifted], labels),
        },
    }
    arrays = {
        "feature_names": np.asarray(feature_names, dtype=str),
        "capture_test": np.asarray(SPLIT_FILES["test"], dtype=str)[test_capture_ids[test_kept]],
        "row_test": test_rows[test_kept], "label_test": labels[retained_test_ids], "shift_test": shifted,
    }
    for split, region in split_ranges.items():
        arrays[f"X_{split}"] = x[region][keep[region]]
        arrays[f"y_{split}"] = y[region][keep[region]]
    del x

    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=output) as temp:
        stage = Path(temp)
        np.savez(stage / "prepared.npz", **arrays)
        (stage / "split_audit.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
        for name in ("prepared.npz", "split_audit.json"):
            (stage / name).replace(output / name)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = prepare(args.raw, args.audit, args.output)
    for split, detail in report["splits"].items():
        print(f"{split}: {detail['retained']['rows']:,} / {detail['assigned']['rows']:,} rows retained")
    print(f"Wrote prepared.npz and split_audit.json to {args.output}")


if __name__ == "__main__":
    main()
