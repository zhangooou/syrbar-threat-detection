# Assignment 1 — Network Intrusion Detection

## Protocol (before training)

Compare Logistic Regression, Histogram Gradient Boosting and a PyTorch MLP for binary `BENIGN` vs. attack classification on the eight [CIC-IDS2017 CSVs](../../data/cic-ids2017/README.md). This assignment is the network-flow baseline for Syrbar, not a production deployment or a test on live traffic.

| Split | Entire captures | Before cleaning |
| --- | --- | ---: |
| Train | Monday, Wednesday, both Thursday CSVs, Friday PortScan | 1,968,056 (69.52%) |
| Validation | Tuesday | 445,909 (15.75%) |
| Test | Friday morning and Friday DDoS | 416,778 (14.72%) |

This is a grouped split, **not** a chronological split. No CSV crosses a split boundary. This release lacks session IDs and timestamps: capture independence and duplicate checks can be verified, but session independence cannot be proved. Original attack labels are kept for audit and error analysis, not given to the models. In this release attack types and capture conditions are confounded, so the test cannot isolate the effect of attack-type novelty. After cleaning, report the achieved proportions and class coverage again.

Use average precision (AP) for the primary precision–recall summary. Model selection uses validation AP; each model's threshold is set on validation at a common 1% empirical false-positive budget and then frozen. The 1% target is an operating rule for this experiment, not a guarantee on new data. Evaluate MLP seeds 42, 1024, and 2026 on the same split. Report precision, recall, macro/weighted F1, FPR, confusion counts, training time and prediction latency per 1,000 prepared flows; include trainable parameter count for the MLP.

For the shift check, use a fixed high-rate test slice: `Flow Packets/s` strictly above the 90th percentile of finite retained training values, and compare with the complementary test slice using the same trained models and thresholds. Report slice class prevalence and support; AP depends on prevalence. This is a retrospective stress check, not a causal claim or a simulation of an attack.

## Reproduce on Windows (PowerShell)

Run from the repository root. Place the verified input CSVs in `data/cic-ids2017/raw/`. Use a fresh output directory for each benchmark so that earlier model scores and logs are retained.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r assignments/assignment-01/requirements.txt
$python = '.\.venv\Scripts\python.exe'
$work = '.claude/assignment1/reference'
& $python -I assignments/assignment-01/prepare.py --raw data/cic-ids2017/raw --audit data/cic-ids2017/audit.json --output "$work/prepared"
& $python -I assignments/assignment-01/train.py --prepared "$work/prepared/prepared.npz" --output "$work/runs" --threads 4
& $python -I assignments/assignment-01/evaluate.py --prepared "$work/prepared/prepared.npz" --runs "$work/runs" --output "$work/results"
& $python -I assignments/assignment-01/plot_learning.py --runs "$work/runs/runs.json" --output "$work/results"
& $python -I -m unittest discover -s assignments/assignment-01/tests
```

Fit time measures the selected run, not the full parameter search. The MLP fit time includes its per-epoch validation and checkpoint selection. Latency is the median of ten warmed 1,000-flow batches on the same CPU with the same thread limit, after preprocessing. The MLP uses a residual layer and a narrower bottleneck: the skip lets the network preserve its first representation, while the bottleneck limits the feature dimension seen by the output. MLP hyperparameters are selected on seed 7, separate from the three reported runs.

## Status

The [initial raw-data audit](../../data/cic-ids2017/audit.json) is available. Prepared data, model checkpoints and per-row predictions will be kept local. Do not treat this protocol as measured results.
