# Assignment 1 — Network Intrusion Detection

Start with the [executed notebook](review.ipynb). It reads the checked-in evidence and needs no CSV downloads or model weights. For full reproduction, use the commands below.

## Evaluation protocol

Compare Logistic Regression, Histogram Gradient Boosting and a PyTorch MLP for binary `BENIGN` vs. attack classification on the eight [CIC-IDS2017 CSVs](../../data/cic-ids2017/README.md). This assignment is the network-flow baseline for Syrbar, not a production deployment or a test on live traffic.

| Split | Entire captures | Before cleaning |
| --- | --- | ---: |
| Train | Monday, Wednesday, both Thursday CSVs, Friday PortScan | 1,968,056 (69.52%) |
| Validation | Tuesday | 445,909 (15.75%) |
| Test | Friday morning and Friday DDoS | 416,778 (14.72%) |

This is a grouped split, **not** a chronological split. No CSV crosses a split boundary. This release lacks session IDs and timestamps: capture independence and duplicate checks can be verified, but session independence cannot be proved. Original attack labels are kept for audit and error analysis, not given to the models. In this release attack types and capture conditions are confounded, so the test cannot isolate the effect of attack-type novelty. Friday spans Train and Test in distinct captures. A retrospective enumeration of all 3⁸ assignments in the notebook confirms the smallest achievable worst-case deviation from 70/15/15 is **0.7524 percentage points** by raw row count. The chosen split attains it. After deduplication, the proportions change as shown below.

Use average precision (AP) for the primary precision–recall summary. Model selection uses validation AP; each model's threshold is set on validation at a common 1% empirical false-positive budget and then frozen. The 1% target is an operating rule for this experiment, not a guarantee on new data. Evaluate MLP seeds 42, 1024, and 2026 on the same split. Report precision, recall, macro/weighted F1, FPR, confusion counts, training time and prediction latency per 1,000 prepared flows; include trainable parameter count for the MLP.

For the shift check, use a fixed high-rate test slice: `Flow Packets/s` strictly above the 90th percentile of finite retained training values, and compare with the complementary test slice using the same trained models and thresholds. Report slice class prevalence and support; AP depends on prevalence. This is a retrospective stress check, not a causal claim or a simulation of an attack.

## Reproduce on Windows (PowerShell)

Run from the repository root with Python 3.13. Place all eight CSVs from the [pinned release](../../data/cic-ids2017/README.md) in `data/cic-ids2017/raw/`. Filenames and hashes must match the original manifest. Use a fresh output directory for each benchmark. The commands below write to an ignored directory and leave the published report intact.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r assignments/assignment-01/requirements.txt
$python = '.\.venv\Scripts\python.exe'
$work = 'artifacts/reference'
New-Item -ItemType Directory -Path $work -ErrorAction Stop
& $python -I scripts/audit_cic_ids2017.py data/cic-ids2017/raw --output "$work/audit.json"
& $python -I assignments/assignment-01/prepare.py --raw data/cic-ids2017/raw --audit data/cic-ids2017/audit.json --output "$work/prepared"
& $python -I assignments/assignment-01/profile_capture_proxies.py --raw data/cic-ids2017/raw --split-audit "$work/prepared/split_audit.json" --output "$work/prepared/capture_proxy_audit.json"
& $python -I assignments/assignment-01/train.py --prepared "$work/prepared/prepared.npz" --output "$work/runs" --threads 4
& $python -I assignments/assignment-01/evaluate.py --prepared "$work/prepared/prepared.npz" --runs "$work/runs" --output "$work/results"
& $python -I assignments/assignment-01/plot_learning.py --runs "$work/runs/runs.json" --output "$work/results"
Copy-Item "$work/prepared/*.json", "$work/runs/training-summary.json" -Destination "$work/results/"
& $python -I -m unittest discover -s assignments/assignment-01/tests
```

The report uses the tracked `results/` directory. To inspect a new run, compare the generated files in `$work/results` with those snapshots. The tests include both synthetic fixtures and checks of the published evidence. To execute the notebook interactively, install Jupyter in the same environment with `& $python -m pip install notebook` and run `& $python -m notebook assignments/assignment-01/review.ipynb`.

The rerun used one AMD Ryzen 5 5600XT CPU with a four-thread limit for every model. Timings reflect local load and exclude the other tuning trials. The MLP fit time includes its per-epoch validation and checkpoint selection. Latency is the median of ten warmed 1,000-flow batches on the same CPU with the same thread limit, after preprocessing. The MLP uses a residual layer and a narrower bottleneck: the skip lets the network preserve its first representation, while the bottleneck limits the feature dimension seen by the output. MLP hyperparameters are selected on seed 7, separate from the three reported runs.

## Data audit

The full input has **2,830,743 rows × 79 columns**, including the target. It contains 2,273,097 benign rows and 557,646 attack rows. The raw audit found 308,381 extra copies of complete rows, 1,358 missing cells, 4,376 positive infinities and no negative infinities. All nonfinite values occur in `Flow Bytes/s` or `Flow Packets/s`.

The label, destination port (service proxy) and duplicate header at the second `Fwd Header Length` position are excluded. On Train, eight columns are constant and four more have a dominant value in at least 99.9% of finite rows (`Fwd URG Flags`, `RST Flag Count`, `CWE Flag Count`, `ECE Flag Count`). The remaining 64 features use training medians for missing and infinite values, followed by a training-fitted StandardScaler. The split audit lists every column by position.

## Prepared data

The [initial raw-data audit](../../data/cic-ids2017/audit.json) and [split audit](results/split_audit.json) record what was measured. The preprocessing fit uses only the assigned training captures, before deduplication, so the resulting model vectors can be used to identify copies. In train → validation → test priority, keep the first occurrence of each exact canonical float32 feature vector; labels do not determine which row survives. This alters the original prevalence and can remove legitimate repeated behavior. An exact feature match is not a session ID.

| Split | After deduplication | Benign | Attack |
| --- | ---: | ---: | ---: |
| Train | 1,463,445 (66.52%) | 1,265,783 | 197,662 |
| Validation | 368,130 (16.73%) | 358,978 | 9,152 |
| Test | 368,428 (16.75%) | 239,012 | 129,416 |

The 630,740 removed rows include flows that became indistinguishable after preprocessing. Of 158,930 PortScan records, only 1,851 remain. Before filtering, 310 feature-hash groups carried conflicting binary labels. Choosing the first row avoids label-based selection, but can suppress rare patterns.

Retained attack prevalence is **13.51% / 2.49% / 35.13%** in Train / Validation / Test. Train includes 11 Heartbleed and 36 Infiltration flows. Validation attacks are FTP-Patator (5,933) and SSH-Patator (3,219). Test attacks are Bot (1,403) and DDoS (128,013). The notebook tabulates all original labels and all removals.

No model-feature hashes overlap across the retained splits. The grouped allocation approximates 70/15/15 before deduplication; the measured proportions are not forced back to target by row shuffling. There are 64 retained model features. The fixed shift cut is `Flow Packets/s > 23,255.81395`; 16,340 test rows meet it, including 236 attacks.

A [capture proxy screen](results/capture_proxy_audit.json) compares the retained features across benign training captures, so a changing attack mix does not drive the screen. `PSH Flag Count` had the largest fraction of variance explained by differences in capture means (2.12%). All others were below 1%. This is a limited mean-based check, not proof that the model cannot learn nonlinear capture proxies. No features or splits were changed in response to this screen.

## Model and threshold selection

- **Logistic Regression.** The original run left only one converged candidate. To compare multiple valid fits, the rerun used stronger regularization with `C` in {0.001, 0.01, 0.1}. All converged. Validation AP was 0.04543, 0.06303 and 0.07164 respectively. The winner remained 0.1.
- **Histogram Gradient Boosting.** The four combinations of 15 or 31 leaves and L2 penalty 0 or 1 used balanced weights, 100 iterations and no internal holdout. The best validation AP was 0.14172 with 15 leaves and L2 = 1.
- **MLP.** Hidden widths 64 → 64 → 32 use GELU, LayerNorm and dropout 0.15. AdamW tested learning rates 0.001 and 0.0003 with weight decays 0.0001 and 0.001. Weighted BCE uses 1,265,783 / 197,662 as the positive weight. The best validation AP on seed 7 selected learning rate 0.001 and weight decay 0.0001. Each run restores the maximum-AP checkpoint, with patience 4 and a 20-epoch limit.
- **Alerts.** On Validation, sweep the distinct benign-score boundaries, keeping ties together. For each cap take the lowest feasible threshold to maximize recall. The [sweep](results/training-summary.json) reports seven caps, with only the original 1% used for Test. The earlier test results were already known when the convergence issue was reviewed. This rerun uses the same held-out examples and cannot provide an independent replication on new traffic.

## Benchmark results

Fixed test: 368,428 flows. AP is average precision (the reported PR-AUC convention). Threshold-dependent metrics use the operating point locked on validation. `±` is sample standard deviation across the three MLP seeds; each classical baseline has one run.

| Model | AP | Precision | Recall | Macro F1 | Weighted F1 | FPR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9633 | 0.9570 | 0.6292 | 0.8302 | 0.8513 | 1.530% |
| Histogram Gradient Boosting | 0.9687 | 0.9863 | 0.6295 | 0.8375 | 0.8580 | 0.472% |
| PyTorch MLP | 0.9163 ± 0.0697 | 0.9903 ± 0.0017 | 0.6753 ± 0.1420 | 0.8579 ± 0.0655 | 0.8759 ± 0.0558 | 0.348 ± 0.025% |

| Model | Fit time (s) | Inference (ms / 1,000 flows) | Trainable MLP parameters |
| --- | ---: | ---: | ---: |
| Logistic Regression | 4.65 | 0.125 | — |
| Histogram Gradient Boosting | 17.18 | 5.179 | — |
| PyTorch MLP | 29.22 ± 4.52 | 0.732 ± 0.013 | 10,753 |

**Interpretation.** Histogram Gradient Boosting had the highest test AP among the baselines and exceeded the MLP mean. The best individual MLP run had AP 0.9920; it is not the representative result because seed variability was large. At the fixed operating points the MLP mean recall was higher than either baseline, but thresholds caught very few validation attacks and no run detected a labeled attack in the predefined high-rate slice. The validation/test class mixes and capture conditions differ; high aggregate test AP is not evidence of dependable detection across scenarios. The validation FPR target did not guarantee the same test FPR.

### Where performance breaks down

On Validation, the locked rule detected only 0 of 9,152 attacks for Logistic Regression, 22 for boosting and 44, 23 and 0 for the MLP seeds respectively. The validation attack types never appear in Train. The large improvement on Test reflects a different setting and cannot establish that the rule works on every attack type.

| Detector | Bot hits / 1,403 | DDoS hits / 128,013 | AP on complement | AP on high-rate flows | Recall on complement | Recall on high-rate flows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 1 | 81,430 | 0.9643 | 0.0131 | 63.04% | 0% |
| Histogram Gradient Boosting | 0 | 81,467 | 0.9699 | 0.0268 | 63.06% | 0% |
| MLP 42 | 0 | 72,811 | 0.8674 | 0.0159 | 56.36% | 0% |
| MLP 1024 | 0 | 81,340 | 0.9111 | 0.0202 | 62.97% | 0% |
| MLP 2026 | 0 | 108,046 | 0.9930 | 0.0184 | 83.64% | 0% |

DDoS represents 98.92% of test attacks, so aggregate recall mostly reflects DDoS. In the high-rate slice, Bot accounts for 146 of 236 attacks. Boosting retains the highest AP in that slice, but every alert from every model is a false positive there. Attack prevalence falls from 36.69% in the complement to 1.44% in the slice. AP therefore has a much lower reference level, and the shift in attack mix prevents attributing the drop to packet rate alone. The [confusion matrices and validation sweep](review.ipynb) show why weighted F1 alone is misleading.

**Evidence.** [per-run metrics and confusion counts](results/metrics.csv) · [mean and sample SD](results/metrics.json) · [shift comparison](results/shift_metrics.csv) · [three error cases](results/error-analysis.md) · [model selection and timing metadata](results/training-summary.json) · [learning curves](results/learning_curves.png) ([CSV](results/learning_curves.csv)).

Prepared data, model checkpoints and per-row prediction arrays are not tracked.

## Data and AI assistance

The [input notes](../../data/cic-ids2017/README.md) cite the CIC-IDS2017 authors and identify the exact mirror revision. OpenAI Codex assisted with this revision by reviewing the code, adjusting the logistic grid, implementing the validation sweep and per-attack report, adding tests, and updating the notebook and explanations. Verification included a full offline rerun, comparison with the earlier benchmark, and an independent scikit-learn check of the five test runs and their ten slice evaluations. All five sets of test classification metrics matched the prior results. Training and inference timings were measured again.
