"""Inventory the offline CIC-IDS2017 flow CSVs without changing the inputs."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

MISSING = {"", "nan", "na", "null", "n/a", "<na>"}
POS_INF = {"inf", "+inf", "infinity", "+infinity"}
NEG_INF = {"-inf", "-infinity"}
LABELS = {"label"}
COUNT_NAMES = (
    "rows", "blank_lines", "repeated_headers", "missing_cells",
    "positive_inf_cells", "negative_inf_cells", "duplicate_records_after_first",
    "rows_matching_features_in_earlier_csv",
)
IDENTIFIERS = {
    "flowid", "sourceip", "srcip", "destinationip", "dstip",
    "sourceport", "srcport", "destinationport", "destport", "dstport",
    "timestamp", "datetime", "captureday", "capturefile", "captureid",
    "sessionid", "target", "attacktype",
}


def key(name):
    return "".join(ch for ch in name.casefold() if ch.isalnum())


def display_label(label):
    # Some releases contain Windows-1252 bytes in the attack names.
    return "".join(
        bytes([ord(ch) - 0xDC00]).decode("cp1252", "replace")
        if 0xDC80 <= ord(ch) <= 0xDCFF else ch
        for ch in label
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audit(paths):
    all_records = set()
    all_feature_vectors = set()
    previous_fields = None
    captures = []
    classes = Counter()
    totals = Counter(dict.fromkeys(COUNT_NAMES, 0))
    nonfinite = {}
    first = {}
    varying = set()

    for path in paths:
        labels = Counter()
        stats = Counter(dict.fromkeys(COUNT_NAMES, 0))
        with path.open(encoding="utf-8-sig", errors="surrogateescape", newline="") as stream:
            reader = csv.reader(stream)
            fields = tuple(name.strip() for name in next(reader))
            if previous_fields is not None and fields != previous_fields:
                raise ValueError(f"Unexpected schema in {path.name}")
            previous_fields = fields
            label_columns = [i for i, name in enumerate(fields) if key(name) in LABELS]
            if len(label_columns) != 1:
                raise ValueError(f"Expected one Label column in {path.name}")
            label_index = label_columns[0]
            feature_indices = [i for i, name in enumerate(fields) if key(name) not in LABELS | IDENTIFIERS]
            feature_keys = [(i, fields[i]) for i in feature_indices]
            current_feature_vectors = set()

            for raw in reader:
                if not raw or not any(raw):
                    stats["blank_lines"] += 1
                    continue
                if len(raw) != len(fields):
                    raise ValueError(f"{path.name}:{reader.line_num}: unexpected row width {len(raw)}")
                row = tuple(map(str.strip, raw))
                if row == fields:
                    stats["repeated_headers"] += 1
                    continue
                stats["rows"] += 1
                label = row[label_index]
                if not label:
                    raise ValueError(f"{path.name}:{reader.line_num}: missing Label")
                labels[label] += 1

                for i, name in feature_keys:
                    value = row[i]
                    token = value.lower()
                    if token in MISSING:
                        kind = "missing_cells"
                    elif token in POS_INF:
                        kind = "positive_inf_cells"
                    elif token in NEG_INF:
                        kind = "negative_inf_cells"
                    else:
                        if i not in varying and value != first.setdefault(i, value):
                            if float(value) != float(first[i]):
                                varying.add(i)
                        continue
                    stats[kind] += 1
                    nonfinite.setdefault((i, name), Counter())[kind] += 1

                record = hashlib.blake2b("\x1f".join(row).encode("utf-8", "surrogateescape"), digest_size=16).digest()
                if record in all_records:
                    stats["duplicate_records_after_first"] += 1
                all_records.add(record)
                vector = hashlib.blake2b(
                    "\x1f".join(row[i] for i in feature_indices).encode("utf-8", "surrogateescape"), digest_size=16
                ).digest()
                if vector in all_feature_vectors:
                    stats["rows_matching_features_in_earlier_csv"] += 1
                current_feature_vectors.add(vector)

        all_feature_vectors.update(current_feature_vectors)
        clean_labels = {display_label(label): count for label, count in sorted(labels.items())}
        classes.update(clean_labels)
        totals.update(stats)
        captures.append({
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path),
            "class_counts": clean_labels,
            **dict(stats),
        })

    fields = previous_fields
    return {
        "file_count": len(captures),
        "column_count_including_label": len(fields),
        "columns": list(fields),
        "feature_audit_after_excluding_label_and_identifiers": {
            "excluded_identifier_columns": [name for name in fields if key(name) in IDENTIFIERS],
            "constant_nonmissing_feature_columns": [
                {"index": i, "name": fields[i], "value": first[i]} for i in sorted(first.keys() - varying)
            ],
            "columns_with_missing_or_infinite_values": [
                {"index": i, "name": name, **dict(counts)} for (i, name), counts in sorted(nonfinite.items())
            ],
        },
        "totals": dict(totals),
        "class_counts": dict(sorted(classes.items())),
        "captures": captures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="directory containing the eight offline CSVs")
    parser.add_argument("--output", type=Path, required=True, help="destination for the audit JSON")
    args = parser.parse_args()
    paths = sorted(args.inputs.glob("*.csv"))
    if len(paths) != 8:
        parser.error(f"expected 8 flow CSVs, found {len(paths)} in {args.inputs}")
    results = audit(paths)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Audited {results['totals']['rows']:,} flows in {results['file_count']} captures.")


if __name__ == "__main__":
    main()
