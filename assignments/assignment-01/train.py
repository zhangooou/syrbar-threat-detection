"""Tune three defensive flow classifiers on validation and save frozen test scores."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import platform
from statistics import median
from time import perf_counter
import warnings

import joblib
import numpy as np
import sklearn
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F

SEEDS = (42, 1024, 2026)
TUNING_SEED = 7
FPR_BUDGET = 0.01
REPORT_BUDGETS = (0.0, 0.001, 0.005, FPR_BUDGET, 0.02, 0.05, 0.10)


@dataclass(frozen=True)
class NeuralConfig:
    learning_rate: float
    weight_decay: float
    batch_size: int = 4096
    max_epochs: int = 20
    patience: int = 4
    min_delta: float = 0.0001


class FlowMLP(nn.Module):
    """Residual encoder with a narrow second hidden layer before the output."""

    def __init__(self, n_features: int):
        super().__init__()
        self.input = nn.Linear(n_features, 64)
        self.residual = nn.Linear(64, 64)
        self.norm1 = nn.LayerNorm(64)
        self.norm2 = nn.LayerNorm(64)
        self.bottleneck = nn.Linear(64, 32)
        self.norm3 = nn.LayerNorm(32)
        self.dropout = nn.Dropout(p=0.15)
        self.output = nn.Linear(32, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        hidden = F.gelu(self.norm1(self.input(features)))
        refined = self.norm2(hidden + self.dropout(F.gelu(self.residual(hidden))))
        compressed = self.dropout(F.gelu(self.norm3(self.bottleneck(refined))))
        return self.output(compressed).squeeze(1)


def canonical_scores(scores) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 1 or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Expected one finite probability in [0, 1] per flow")
    # Reserve threshold 1 as an all-negative operating point even when a model saturates.
    return np.minimum(scores, np.nextafter(1.0, 0.0))


def threshold_sweep(y, scores, budgets=REPORT_BUDGETS):
    """Sweep distinct benign-score boundaries on validation, keeping ties intact."""
    y = np.asarray(y)
    scores = canonical_scores(scores)
    if y.shape != scores.shape or set(np.unique(y)) != {0, 1}:
        raise ValueError("Validation must have one binary label per score and both classes")
    normal, counts = np.unique(scores[y == 0], return_counts=True)
    attacks = np.sort(scores[y == 1])
    n = int(counts.sum())
    # At a fixed FP count the lowest threshold maximizes recall. With >=,
    # each possible reduction in FP occurs just above a benign score.
    thresholds = np.nextafter(normal, np.inf)
    fps = n - counts.cumsum()
    tps = len(attacks) - np.searchsorted(attacks, thresholds)
    points = []
    for budget in budgets:
        if not 0 <= budget < 1:
            raise ValueError("FPR budget must be in [0, 1)")
        i = int(np.flatnonzero(fps <= math.floor(budget * n))[0])
        fp, tp = int(fps[i]), int(tps[i])
        points.append({
            "threshold": float(thresholds[i]), "validation_fpr_budget": budget,
            "validation_normal_count": n, "validation_attack_count": len(attacks),
            "validation_false_positives": fp, "validation_true_positives": tp,
            "validation_fpr": fp / n, "validation_recall": tp / len(attacks),
            "validation_precision": tp / (tp + fp) if tp + fp else None,
        })
    return points


def operating_point(y, scores, budget: float = FPR_BUDGET) -> dict:
    return threshold_sweep(y, scores, (budget,))[0]


def estimate_latency(predict, test_x: np.ndarray) -> tuple[float, list[float]]:
    """Median CPU inference latency over repeated 1,000-flow batches, excluding prep."""
    if len(test_x) < 1000:
        raise ValueError("Benchmark needs at least 1,000 test flows")
    blocks = [test_x[i : i+1000] for i in np.linspace(0, len(test_x)-1000, 10, dtype=int)]
    for batch in blocks[:3]:
        predict(batch)
    durations = []
    for batch in blocks:
        start = perf_counter()
        predict(batch)
        durations.append((perf_counter() - start) * 1000)
    return median(durations), durations


@torch.inference_mode()
def neural_probabilities(model: FlowMLP, data: np.ndarray, batch_size: int = 8192) -> np.ndarray:
    model.eval()
    chunks = [torch.sigmoid(model(torch.from_numpy(data[i:i+batch_size]))).numpy()
              for i in range(0, len(data), batch_size)]
    return np.concatenate(chunks)


@torch.inference_mode()
def validation_loss(model, val_x, val_y, criterion, batch_size):
    model.eval()
    total = 0.0
    for i in range(0, len(val_y), batch_size):
        x = torch.from_numpy(val_x[i:i+batch_size])
        y = torch.from_numpy(val_y[i:i+batch_size].astype(np.float32))
        total += criterion(model(x), y).item() * len(y)
    return total / len(val_y)


def fit_neural(train_x, train_y, val_x, val_y, seed, config: NeuralConfig):
    start = perf_counter()
    torch.manual_seed(seed)
    model = FlowMLP(train_x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    positives = int(train_y.sum())
    weight = (len(train_y) - positives) / positives
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, dtype=torch.float32))
    features = torch.from_numpy(train_x)
    labels = torch.from_numpy(train_y.astype(np.float32))
    generator = torch.Generator().manual_seed(seed)
    best_ap, patience_reference = -math.inf, -math.inf
    best_state, best_epoch, stale = None, None, 0
    history = []
    for epoch in range(1, config.max_epochs + 1):
        model.train()
        loss_sum = 0.0
        for rows in torch.randperm(len(labels), generator=generator).split(config.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(features[rows]), labels[rows])
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(rows)
        probabilities = canonical_scores(neural_probabilities(model, val_x))
        ap = float(average_precision_score(val_y, probabilities))
        val_loss = validation_loss(model, val_x, val_y, criterion, config.batch_size)
        history.append({"epoch": epoch, "train_weighted_loss": loss_sum / len(labels),
                        "validation_weighted_loss": val_loss, "validation_ap": ap})
        if not np.isfinite([loss_sum, val_loss, ap]).all():
            raise ValueError(f"Non-finite MLP metrics at epoch {epoch}")
        if ap > best_ap:
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            best_ap, best_epoch = ap, epoch
        if ap > patience_reference + config.min_delta:
            patience_reference, stale = ap, 0
        else:
            stale += 1
        if stale >= config.patience:
            break
    model.load_state_dict(best_state)
    fit_seconds = perf_counter() - start
    best_probabilities = canonical_scores(neural_probabilities(model, val_x))
    restored_ap = float(average_precision_score(val_y, best_probabilities))
    if not math.isclose(restored_ap, best_ap, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError("Restored checkpoint AP does not match selected AP")
    return model, best_probabilities, {
        "seed": seed, "config": asdict(config), "fit_seconds": fit_seconds,
        "validation_ap": restored_ap, "best_epoch": best_epoch,
        "epochs_run": len(history), "positive_class_weight": weight,
        "history": history,
    }


def fit_classical(model, train_x, train_y, val_x, val_y, config):
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always", ConvergenceWarning)
        start = perf_counter()
        model.fit(train_x, train_y)
        fit_seconds = perf_counter() - start
    scores = canonical_scores(model.predict_proba(val_x)[:, 1])
    return model, scores, {
        "seed": SEEDS[0], "config": config, "fit_seconds": fit_seconds,
        "validation_ap": float(average_precision_score(val_y, scores)),
        "warnings": [str(item.message) for item in observed],
        "converged": not any(issubclass(item.category, ConvergenceWarning) for item in observed),
    }


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def score_order_digest(captures, rows) -> str:
    digest = hashlib.sha256()
    for capture, row in zip(captures, rows, strict=True):
        if isinstance(capture, bytes):
            capture = capture.decode("utf-8")
        payload = json.dumps([str(capture), int(row)], ensure_ascii=True, separators=(",", ":"))
        digest.update((payload + "\n").encode("ascii"))
    return digest.hexdigest()


def run(prepared: Path, output: Path, threads: int) -> None:
    with np.load(prepared, allow_pickle=False) as arrays:
        train_x, val_x, test_x = [np.ascontiguousarray(arrays[f"X_{k}"], dtype=np.float32)
                                  for k in ("train", "val", "test")]
        train_y, val_y = (arrays[k] for k in ("y_train", "y_val"))
        captures, rows = (arrays[k] for k in ("capture_test", "row_test"))
    if captures.shape != (len(test_x),) or rows.shape != captures.shape:
        raise ValueError("Test identifiers must match the test rows")
    test_digest = score_order_digest(captures, rows)
    for x in (train_x, val_x, test_x):
        if x.ndim != 2 or x.shape[1] != train_x.shape[1] or not np.isfinite(x).all():
            raise ValueError("Prepared features must share a finite two-dimensional schema")
    for x, y in ((train_x, train_y), (val_x, val_y)):
        if y.shape != (len(x),) or set(np.unique(y)) != {0, 1}:
            raise ValueError("Training and validation labels must contain both 0 and 1")
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "environment.json", {
        "python": platform.python_version(), "system": platform.system(),
        "machine": platform.machine(), "processor": platform.processor(),
        "device": "cpu", "threads": threads, "numpy": np.__version__,
        "scikit_learn": sklearn.__version__, "torch": str(torch.__version__),
    })
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    used = []
    tuning = {}

    def finish(name, model, val_scores, run_info):
        seed = run_info["seed"]
        sweep = threshold_sweep(val_y, val_scores)
        op = next(p for p in sweep if p["validation_fpr_budget"] == FPR_BUDGET)
        nn_model = isinstance(model, FlowMLP)
        if nn_model:
            predict = lambda data: neural_probabilities(model, data)
            parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
            torch.save(model.state_dict(), output / f"{name}_{seed}.pt")
        else:
            predict = lambda data: model.predict_proba(data)[:, 1]
            parameters = None
            joblib.dump(model, output / f"{name}_{seed}.joblib")
        latency, measurements = estimate_latency(predict, test_x)
        score_file = f"{name}_{seed}_test_scores.npy"
        np.save(output / score_file, canonical_scores(predict(test_x)), allow_pickle=False)
        summary = {"model": name, **run_info, **op, "score_file": score_file, "parameters": parameters,
                   "test_order_sha256": test_digest, "validation_sweep": sweep,
                   "inference_ms_per_1000": latency, "inference_measurements_ms": measurements}
        used.append(summary)
        write_json(output / "runs.json", used)
        print(f"{name}/{seed}: validation AP={run_info['validation_ap']:.5f}; fit={run_info['fit_seconds']:.1f}s", flush=True)

    with threadpool_limits(limits=threads):
        for name, kind, grid in (
            ("logistic_regression", LogisticRegression,
             [{"C": c} for c in (0.001, 0.01, 0.1)]),
            ("hist_gradient_boosting", HistGradientBoostingClassifier,
             [{"max_leaf_nodes": n, "l2_regularization": a} for n in (15, 31) for a in (0.0, 1.0)]),
        ):
            best = None
            tuning[name] = []
            for params in grid:
                fixed = (dict(class_weight="balanced", max_iter=100, solver="newton-cholesky", random_state=SEEDS[0])
                         if kind is LogisticRegression else
                         dict(class_weight="balanced", max_iter=100, learning_rate=0.1,
                              early_stopping=False, random_state=SEEDS[0]))
                config = {**fixed, **params}
                candidate = fit_classical(kind(**config), train_x, train_y, val_x, val_y, config)
                result = candidate[2]
                tuning[name].append(result)
                write_json(output / "tuning.json", tuning)
                print(f"{name} trial {params}: validation AP={result['validation_ap']:.5f}, converged={result['converged']}", flush=True)
                if result["converged"] and (best is None or result["validation_ap"] > best[2]["validation_ap"]):
                    best = candidate
            if best is None:
                raise RuntimeError(f"No converged tuning candidate for {name}; see tuning.json")
            finish(name, *best)

        tuning["mlp"] = []
        best_ap = -math.inf
        best_config = None
        for lr in (0.001, 0.0003):
            for decay in (0.0001, 0.001):
                config = NeuralConfig(lr, decay)
                _, _, result = fit_neural(train_x, train_y, val_x, val_y, TUNING_SEED, config)
                tuning["mlp"].append(result)
                write_json(output / "tuning.json", tuning)
                print(f"MLP trial {(lr, decay)}: validation AP={result['validation_ap']:.5f}", flush=True)
                if result["validation_ap"] > best_ap:
                    best_ap, best_config = result["validation_ap"], config
        for seed in SEEDS:
            finish("mlp", *fit_neural(train_x, train_y, val_x, val_y, seed, best_config))

    def compact(item):
        return {k: v for k, v in item.items() if k not in {"history", "score_file"}}

    write_json(output / "training-summary.json", {
        "environment": json.loads((output / "environment.json").read_text(encoding="utf-8")),
        "tuning": {k: [compact(trial) for trial in v] for k, v in tuning.items()},
        "selected_runs": [compact(run) for run in used],
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new local directory for training artifacts")
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    run(args.prepared, args.output, args.threads)


if __name__ == "__main__":
    main()
