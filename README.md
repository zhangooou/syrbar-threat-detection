# Syrbar: Deep Learning for Threat Detection

A Deep Learning in Cybersecurity course project exploring how neural detectors can help security operations center (SOC) analysts triage suspicious activity. The models will be evaluated on prepared datasets, with Syrbar as the planned platform for demonstrating how an analyst could review the results.

## Project status

[Assignment 1](assignments/assignment-01/README.md) compares Logistic Regression, Histogram Gradient Boosting and a residual MLP on CIC-IDS2017. The [executed notebook](assignments/assignment-01/review.ipynb) shows the split audit, validation choices, test confusion matrices and recall by attack type. [Assignment 2](assignments/assignment-02/README.md) compares URL and HDFS classifiers and includes an offline scoring CLI.

- [Experiment plan](docs/experiment-plan.md) — baseline comparison, held-out attack types, and how false alarms will be measured.
- [Dataset inventory](data/README.md) — datasets for each track and checks to run before using them.

## Research focus

**Which model detects the most network attacks of types not seen during training, while keeping false alarms low?**

The main study will compare logistic regression, Random Forest, a multilayer perceptron (MLP), and an autoencoder on CIC-IDS2017. Selected attack types will be held out of training and validation for a separate test. Decision thresholds will be set on validation data before final testing. The primary comparison will be attack recall at a low false-positive rate, with 1% as a candidate operating target, not a claimed result.

The working hypothesis is that an autoencoder trained on normal traffic may catch some attacks missed by supervised models, but may also flag unusual legitimate traffic.

## Detection tracks

| Track | Dataset | Planned models |
| --- | --- | --- |
| Network intrusion detection · main study | CIC-IDS2017 | MLP and autoencoder, with logistic regression and Random Forest as baselines |
| Phishing URL classification | PhiUSIIL | Character-level CNN and compact Transformer |
| Log anomaly detection | Loghub HDFS_v1 | LSTM or GRU |

Each track will be evaluated separately. The URL and log experiments are part of the coursework; the final research study centers on network intrusion detection.

## Assignments

| # | Planned work |
| --- | --- |
| 01 | Prepare network flow data and compare an MLP with classical baselines on the same splits. |
| 02 | Train a CNN for phishing URLs and an LSTM or GRU for log sequences; compare with baselines and analyze errors. |
| 03 | Evaluate an autoencoder and a compact Transformer; analyze model explanations, calibration, and decision thresholds. |
| 04 | Evaluate detector robustness and build an inference and monitoring prototype. |

Assignment materials will be linked here as they are added.
