"""Assignment 1 Part D: evaluate saved test probabilities at validation-locked thresholds."""

import argparse
import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from statistics import mean, stdev
from zipfile import BadZipFile

import numpy as np
from sklearn.metrics import average_precision_score


MODELS = ("logistic_regression", "hist_gradient_boosting", "mlp")
RUN_FIELDS = ("model", "seed", "score_file", "threshold", "fit_seconds",
              "inference_ms_per_1000", "parameters")
METRIC_FIELDS = ("pr_auc", "precision", "recall", "macro_f1", "weighted_f1", "fpr")
COUNT_FIELDS = ("tn", "fp", "fn", "tp")
RESULT_FIELDS = ("support", "negative_support", "positive_support", "positive_prevalence",
                 *METRIC_FIELDS, *COUNT_FIELDS)
AGGREGATE_FIELDS = (*RUN_FIELDS[3:], *METRIC_FIELDS, *COUNT_FIELDS)


@dataclass(frozen=True)
class Prepared:
    y: np.ndarray
    labels: np.ndarray
    captures: np.ndarray
    rows: np.ndarray
    shift: np.ndarray
    features: np.ndarray
    feature_names: np.ndarray


def _binary_labels(y):
    y = np.asarray(y)
    if y.ndim != 1 or y.dtype.kind not in "biu" or not np.all((y == 0) | (y == 1)):
        raise ValueError("y_test must be a one-dimensional array of binary integer labels")
    return y


def _probabilities(scores, size, name="scores"):
    scores = np.asarray(scores)
    if scores.shape != (size,) or scores.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a numeric one-dimensional array with {size} entries")
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError(f"{name} must contain only finite probabilities in [0, 1]")
    return scores


def _nonnegative_number(value, name):
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
        try:
            value = float(value)
        except OverflowError:
            value = math.inf
        if math.isfinite(value) and value >= 0:
            return value
    raise ValueError(f"{name} must be a finite nonnegative number")


def _threshold(value):
    value = _nonnegative_number(value, "threshold")
    if value > 1:
        raise ValueError("threshold must be in [0, 1]")
    return value


def compute_metrics(y_true, scores, threshold):
    """Compute binary metrics; 1 is attack, and scores >= threshold predict attack.

    AP and macro F1 require both true classes for this benchmark. Recall and FPR
    require their respective true-class supports. Precision uses 0 when positives
    are present but none are predicted; it is null when neither is present.
    """
    y = _binary_labels(y_true)
    scores = _probabilities(scores, y.size)
    # Float64 comparison preserves the saved threshold with float32 score files.
    predicted = scores.astype(np.float64, copy=False) >= _threshold(threshold)
    positive = y == 1
    tp = int(np.count_nonzero(positive & predicted))
    n_pos = int(np.count_nonzero(positive))
    fp = int(np.count_nonzero(predicted)) - tp
    fn = n_pos - tp
    n_neg = y.size - n_pos
    tn = n_neg - fp
    f1_pos = 2 * tp / (2 * tp + fp + fn) if tp or fp or fn else 0.0
    f1_neg = 2 * tn / (2 * tn + fp + fn) if tn or fp or fn else 0.0
    both_classes = n_pos > 0 and n_neg > 0
    return {
        "support": y.size, "negative_support": n_neg, "positive_support": n_pos,
        "positive_prevalence": n_pos / y.size if y.size else None,
        "pr_auc": float(average_precision_score(y, scores)) if both_classes else None,
        "precision": tp / (tp + fp) if tp + fp else (0.0 if n_pos else None),
        "recall": tp / n_pos if n_pos else None,
        "macro_f1": (f1_pos + f1_neg) / 2 if both_classes else None,
        "weighted_f1": (n_pos * f1_pos + n_neg * f1_neg) / y.size if y.size else None,
        "fpr": fp / n_neg if n_neg else None,
        "tn": tn, "fp": fp, "fn": fn, "tp": tp, "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def _strings(values, size, name):
    if values.shape != (size,) or values.dtype.kind not in "US":
        raise ValueError(f"{name} must be a one-dimensional string array with {size} entries")
    if values.dtype.kind == "S":
        values = np.char.decode(values, "utf-8")
    if np.any(values == ""):
        raise ValueError(f"{name} must not contain empty strings")
    return values


def _load_prepared(path):
    archive = np.load(path, allow_pickle=False)
    if not isinstance(archive, np.lib.npyio.NpzFile):
        raise ValueError("prepared input must be an .npz archive")
    with archive:
        fields = ("y_test", "label_test", "capture_test", "row_test", "shift_test",
                  "X_test", "feature_names")
        missing = set(fields).difference(archive.files)
        if missing:
            raise ValueError(f"prepared input is missing fields: {', '.join(sorted(missing))}")
        y, labels, captures, rows, shift, features, names = (archive[key] for key in fields)
    y = _binary_labels(y)
    if not y.size:
        raise ValueError("prepared test set is empty")
    labels = _strings(labels, y.size, "label_test")
    if not np.array_equal(labels != "BENIGN", y):
        raise ValueError("label_test and y_test disagree")
    captures = _strings(captures, y.size, "capture_test")
    if rows.shape != y.shape or rows.dtype.kind not in "iu" or np.any(rows < 1):
        raise ValueError("row_test must have one positive integer ID per test row")
    # Sort only a temporary index to check uniqueness, never the input rows.
    order = np.lexsort((rows, captures))
    if np.any((captures[order[1:]] == captures[order[:-1]]) &
              (rows[order[1:]] == rows[order[:-1]])):
        raise ValueError("prepared test data has duplicate (capture_test, row_test) IDs")
    if shift.shape != y.shape or shift.dtype.kind != "b":
        raise ValueError("shift_test must have one boolean per test row")
    if (features.ndim != 2 or features.shape[0] != y.size or not features.shape[1]
            or features.dtype.kind != "f" or features.dtype.itemsize != 4
            or not np.isfinite(features).all()):
        raise ValueError("X_test must be a finite, nonempty float32 matrix aligned with y_test")
    names = _strings(names, features.shape[1], "feature_names")
    if np.unique(names).size != names.size:
        raise ValueError("feature_names must be unique")
    return Prepared(y, labels, captures, rows, shift, features, names)


def test_order_sha256(captures, rows):
    """Hash ordered row IDs as compact ASCII JSON [capture,row] plus LF per row."""
    digest = hashlib.sha256()
    for capture, row in zip(captures, rows, strict=True):
        name = capture.decode("utf-8") if isinstance(capture, bytes) else str(capture)
        pair = json.dumps([name, int(row)], ensure_ascii=True, separators=(",", ":"))
        digest.update((pair + "\n").encode("ascii"))
    return digest.hexdigest()


def _load_runs(directory, data):
    directory = directory.resolve()
    manifest = json.loads((directory / "runs.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, list):
        raise ValueError("runs.json must contain a list of run summaries")
    summaries, seen, order_hash = [], set(), None
    for index, item in enumerate(manifest):
        if not isinstance(item, dict) or any(key not in item for key in RUN_FIELDS):
            raise ValueError(f"runs.json entry {index} is missing required run fields")
        model, seed = item["model"], item["seed"]
        if model not in MODELS or type(seed) is not int:
            raise ValueError(f"runs.json entry {index} has an unknown model or non-integer seed")
        if (model, seed) in seen:
            raise ValueError(f"duplicate run for {model}, seed {seed}")
        seen.add((model, seed))
        name, parameters = item["score_file"], item["parameters"]
        if (not isinstance(name, str) or not name.lower().endswith(".npy")
                or any(char in name for char in "/\\:\x00") or PureWindowsPath(name).name != name):
            raise ValueError(f"{model}/{seed}: score_file must be a .npy basename")
        if parameters is not None and (type(parameters) is not int or parameters < 0):
            raise ValueError(f"{model}/{seed}: parameters must be a nonnegative integer or null")
        verified = "test_order_sha256" in item
        if verified:
            if order_hash is None:
                order_hash = test_order_sha256(data.captures, data.rows)
            if item["test_order_sha256"] != order_hash:
                raise ValueError(f"{model}/{seed}: test_order_sha256 does not match prepared row order")
        try:
            threshold = _threshold(item["threshold"])
            fit_seconds = _nonnegative_number(item["fit_seconds"], "fit_seconds")
            latency = _nonnegative_number(item["inference_ms_per_1000"], "inference_ms_per_1000")
        except ValueError as exc:
            raise ValueError(f"{model}/{seed}: {exc}") from exc
        summaries.append({"model": model, "seed": seed, "score_file": name, "threshold": threshold,
                          "fit_seconds": fit_seconds, "inference_ms_per_1000": latency,
                          "parameters": parameters, "test_order_verified": verified})
    for model in MODELS:
        count = sum(other == model for other, _ in seen)
        if model == "mlp" and count < 3:
            raise ValueError(f"mlp requires at least three distinct seeds; found {count}")
        if model != "mlp" and count != 1:
            raise ValueError(f"{model} requires exactly one run; found {count}")
    summaries.sort(key=lambda run: (MODELS.index(run["model"]), run["seed"]))
    runs = []
    for summary in summaries:
        path = (directory / summary["score_file"]).resolve()
        if path.parent != directory:
            raise ValueError(f"score file resolves outside the run directory: {summary['score_file']}")
        scores = np.load(path, allow_pickle=False)
        if isinstance(scores, np.lib.npyio.NpzFile):
            scores.close()
            raise ValueError(f"{path.name} must be a .npy array, not an .npz archive")
        runs.append((summary, _probabilities(scores, data.y.size, path.name)))
    return runs


def _aggregate(results):
    groups = {}
    for model in MODELS:
        runs = [run for run in results if run["model"] == model]
        group = {"n_runs": len(runs), "seeds": [run["seed"] for run in runs],
                 "mean": {}, "sd": {}, "n_available": {}}
        for key in AGGREGATE_FIELDS:
            values = [run[key] for run in runs if run[key] is not None]
            group["mean"][key] = mean(values) if values else None
            group["sd"][key] = stdev(values) if len(values) > 1 else None
            group["n_available"][key] = len(values)
        groups[model] = group
    return groups


def _feature_evidence(data, index, cache):
    capture = str(data.captures[index])
    if capture not in cache:
        in_capture = data.captures == capture
        use_capture = np.count_nonzero(in_capture) > 1
        reference = data.features[in_capture] if use_capture else data.features
        cache[capture] = (reference.mean(axis=0, dtype=np.float64),
                          reference.std(axis=0, dtype=np.float64), reference.shape[0],
                          "same_test_capture" if use_capture else "all_test_rows")
    center, spread, support, scope = cache[capture]
    values = data.features[index]
    z = np.divide(values - center, spread, out=np.zeros_like(center), where=spread > 0)
    ranked = np.argsort(-np.abs(z), kind="stable")
    ranked = ranked[spread[ranked] > 0][:5]
    evidence = [{"feature": str(data.feature_names[j]), "value": float(values[j]),
                 "reference_mean": float(center[j]), "reference_sd": float(spread[j]),
                 "z_score": float(z[j])} for j in ranked]
    return {"scope": scope, "support": support}, evidence


def _error_examples(data, runs):
    mlp, mlp_scores = min((run for run in runs if run[0]["model"] == "mlp"),
                          key=lambda run: (run[0]["seed"] != 42, run[0]["seed"]))
    trees, tree_scores = next(run for run in runs if run[0]["model"] == "hist_gradient_boosting")
    mlp_margin = mlp_scores.astype(np.float64, copy=False) - mlp["threshold"]
    tree_margin = tree_scores.astype(np.float64, copy=False) - trees["threshold"]
    mlp_pred, tree_pred = mlp_margin >= 0, tree_margin >= 0
    masks = {"false_positive": (data.y == 0) & mlp_pred,
             "false_negative": (data.y == 1) & ~mlp_pred,
             "mlp_tree_disagreement": mlp_pred != tree_pred}
    strengths = {"false_positive": mlp_margin, "false_negative": -mlp_margin,
                 "mlp_tree_disagreement": np.minimum(np.abs(mlp_margin), np.abs(tree_margin))}
    counts = {kind: int(np.count_nonzero(mask)) for kind, mask in masks.items()}
    used = np.zeros(data.y.size, dtype=bool)
    cases, cache = [], {}

    def select(kind):
        candidates = masks[kind] & ~used
        if not candidates.any():
            return
        index = int(np.argmax(np.where(candidates, strengths[kind], -np.inf)))
        used[index] = True
        local_reference, evidence = _feature_evidence(data, index, cache)
        cases.append({"category": kind, "categories": [key for key, mask in masks.items() if mask[index]],
                      "capture": str(data.captures[index]), "row": int(data.rows[index]),
                      "test_index": index, "label": str(data.labels[index]), "y_true": int(data.y[index]),
                      "high_rate": bool(data.shift[index]),
                      "mlp": {"seed": mlp["seed"], "score": float(mlp_scores[index]),
                              "threshold": mlp["threshold"], "prediction": int(mlp_pred[index])},
                      "hist_gradient_boosting": {"seed": trees["seed"], "score": float(tree_scores[index]),
                                                 "threshold": trees["threshold"],
                                                 "prediction": int(tree_pred[index])},
                      "local_reference": local_reference, "feature_evidence": evidence})

    # Cover scarce categories first, then fill to three distinct rows if observed.
    for kind in sorted(counts, key=counts.get):
        select(kind)
    for kind in masks:
        while len(cases) < 3:
            before = len(cases)
            select(kind)
            if len(cases) == before:
                break
    return {"representative_mlp_seed": mlp["seed"], "tree_seed": trees["seed"],
            "observed_case_counts": counts, "cases": cases,
            "selection": "Use fixed thresholds; rank by margin (minimum absolute model margin for "
                         "disagreement), ties by prepared row order. Count overlapping categories once per row.",
            "feature_evidence_definition": "Up to five largest absolute z-scores in prepared feature space, "
                                           "using population SD and excluding zero-variance features. "
                                           "References include the case and are descriptive, not causal or model attributions."}


def _write_json(path, contents):
    path.write_text(json.dumps(contents, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _write_csv(path, columns, results):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for result in results:
            writer.writerow(["null" if result[key] is None else result[key] for key in columns])


def evaluate(prepared, runs, output):
    """Validate input, evaluate each run and write the four Part D artifacts."""
    data = _load_prepared(Path(prepared))
    runs = _load_runs(Path(runs), data)
    full, slices, per_attack = [], [], []
    attack_masks = {str(label): data.labels == label for label in np.unique(data.labels[data.y == 1])}
    masks = (("high_rate", data.shift), ("complement", ~data.shift))
    for metadata, scores in runs:
        threshold = metadata["threshold"]
        full.append({**metadata, **compute_metrics(data.y, scores, threshold)})
        alerts = scores.astype(np.float64, copy=False) >= threshold
        for label, mask in attack_masks.items():
            support = int(mask.sum())
            hits = int(np.count_nonzero(alerts & mask))
            per_attack.append({"model": metadata["model"], "seed": metadata["seed"],
                               "attack": label, "support": support, "tp": hits,
                               "fn": support - hits, "recall": hits / support})
        for name, mask in masks:
            slices.append({**metadata, "slice": name, **compute_metrics(data.y[mask], scores[mask], threshold)})
    metrics = {
        "primary_metric": "pr_auc", "pr_auc_definition": "average precision of positive-class probabilities",
        "decision_rule": "predict attack (1) for score >= validation-locked threshold",
        "confusion_matrix_order": [0, 1],
        "score_order": "prepared test order; bare .npy files have positional alignment only. "
                       "test_order_verified means the optional manifest test_order_sha256 matched.",
        "unavailable_metrics": "AP and macro F1 require both classes; recall and FPR require positive "
                               "and negative support respectively. With no predicted positives, precision "
                               "is zero if positives exist and otherwise null. Weighted F1 requires a "
                               "nonempty slice. SD is sample SD over available values (null for fewer than two).",
        "runs": full, "models": _aggregate(full), "per_attack": per_attack,
    }
    errors = _error_examples(data, runs)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    columns = (*RUN_FIELDS, "test_order_verified")
    _write_json(output / "metrics.json", metrics)
    _write_csv(output / "metrics.csv", (*columns, *RESULT_FIELDS), full)
    _write_csv(output / "shift_metrics.csv", (*columns, "slice", *RESULT_FIELDS), slices)
    _write_json(output / "errors.json", errors)
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        evaluate(args.prepared, args.runs, args.output)
    except (ValueError, OSError, EOFError, BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
