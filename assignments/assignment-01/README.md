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

## Benchmark results

Fixed test: 368,428 flows. AP is average precision (the reported PR-AUC convention). Threshold-dependent metrics use the operating point locked on validation. `±` is sample standard deviation across the three MLP seeds; each classical baseline has one run.

| Model | AP | Precision | Recall | Macro F1 | Weighted F1 | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9633 | 0.9570 | 0.6292 | 0.8302 | 0.8513 | 1.530% |
| Histogram Gradient Boosting | 0.9687 | 0.9863 | 0.6295 | 0.8375 | 0.8580 | 0.472% |
| PyTorch MLP | 0.9163 ± 0.0697 | 0.9903 ± 0.0017 | 0.6753 ± 0.1420 | 0.8579 ± 0.0655 | 0.8759 ± 0.0558 | 0.348 ± 0.025% |

| Model | Fit time (s) | Inference (ms / 1,000 flows) | Trainable MLP parameters |
| --- | ---: | ---: | ---: |
| Logistic Regression | 5.30 | 0.141 | — |
| Histogram Gradient Boosting | 23.19 | 4.617 | — |
| PyTorch MLP | 52.38 ± 22.84 | 1.061 ± 0.421 | 10,753 |

**Interpretation.** Histogram Gradient Boosting had the highest test AP among the baselines and exceeded the MLP mean. The best individual MLP run had AP 0.9920; it is not the representative result because seed variability was large. At the fixed operating points the MLP mean recall was higher than either baseline, but thresholds caught very few validation attacks and no run detected a labeled attack in the predefined high-rate slice. The validation/test class mixes and capture conditions differ; high aggregate test AP is not evidence of dependable detection across scenarios. The validation FPR target did not guarantee the same test FPR.

**Evidence:** [per-run metrics and confusion counts](results/metrics.csv) · [mean and sample SD](results/metrics.json) · [shift comparison](results/shift_metrics.csv) · [three error cases](results/error-analysis.md) · [model selection and timing metadata](results/training-summary.json) · [learning curves](results/learning_curves.png) ([CSV](results/learning_curves.csv)).

Prepared data, model checkpoints and per-row prediction arrays are not tracked.
