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
& $python -I assignments/assignment-01/profile_capture_proxies.py --raw data/cic-ids2017/raw --split-audit "$work/prepared/split_audit.json" --output "$work/prepared/capture_proxy_audit.json"
& $python -I assignments/assignment-01/train.py --prepared "$work/prepared/prepared.npz" --output "$work/runs" --threads 4
& $python -I assignments/assignment-01/evaluate.py --prepared "$work/prepared/prepared.npz" --runs "$work/runs" --output "$work/results"
& $python -I assignments/assignment-01/plot_learning.py --runs "$work/runs/runs.json" --output "$work/results"
& $python -I -m unittest discover -s assignments/assignment-01/tests
```

Fit time measures the selected run, not the full parameter search. The MLP fit time includes its per-epoch validation and checkpoint selection. Latency is the median of ten warmed 1,000-flow batches on the same CPU with the same thread limit, after preprocessing. The MLP uses a residual layer and a narrower bottleneck: the skip lets the network preserve its first representation, while the bottleneck limits the feature dimension seen by the output. MLP hyperparameters are selected on seed 7, separate from the three reported runs.

## Prepared data

The [initial raw-data audit](../../data/cic-ids2017/audit.json) and [split audit](results/split_audit.json) record what was measured. The preprocessing fit uses only the assigned training captures, before deduplication, so the resulting model vectors can be used to identify copies. In train → validation → test priority, keep the first occurrence of each exact canonical float32 feature vector; labels do not determine which row survives. This alters the original prevalence and can remove legitimate repeated behavior. An exact feature match is not a session ID.

| Split | After deduplication | Benign | Attack |
| --- | ---: | ---: | ---: |
| Train | 1,463,445 (66.52%) | 1,265,783 | 197,662 |
| Validation | 368,130 (16.73%) | 358,978 | 9,152 |
| Test | 368,428 (16.75%) | 239,012 | 129,416 |

No model-feature hashes overlap across the retained splits. The grouped allocation approximates 70/15/15 before deduplication; the measured proportions are not forced back to target by row shuffling. There are 64 retained model features. The fixed shift cut is `Flow Packets/s > 23,255.81395`; 16,340 test rows meet it, including 236 attacks.

A [capture proxy screen](results/capture_proxy_audit.json) compares the retained features across benign training captures, so a changing attack mix does not drive the screen. `PSH Flag Count` had the largest fraction of variance explained by differences in capture means (2.12%). All others were below 1%. This is a limited mean-based check, not proof that the model cannot learn nonlinear capture proxies. No features or splits were changed in response to this screen.

Prepared data, model checkpoints and per-row predictions stay local. No benchmark metrics are claimed until the run completes.
