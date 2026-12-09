# Network Intrusion Detection: Experiment Plan

**Status:** Draft protocol. Dataset preparation, model training, and evaluation have not started.

## Research question

How well do detectors identify attack types absent from training when thresholds are chosen to keep false alarms low? An autoencoder trained on normal traffic might detect patterns missed by supervised models, but it might also flag unusual legitimate traffic.

## Planned comparison

| Evaluation | Training data | Test data |
| --- | --- | --- |
| Coursework baseline | Normal flows and labeled attacks in the training split | Normal flows and attacks from the held-out test split |
| Unseen-type study | Normal flows and known attack types; autoencoder fits normal flows only | Normal flows and at least one attack type excluded from both training and validation |

The baseline comparison will use logistic regression, Random Forest, and an MLP. The research study will add an autoencoder. Choose the held-out type and grouping rule after checking class counts and capture metadata, before training. Document whether capture time or recording conditions differ across splits so their effects are not mistaken for generalization to unseen attacks.

## Checks before reporting results

- Keep related and duplicate records from crossing split boundaries. Fit scaling, imputation, and similar transformations on training data only.
- Share the same validation and test data across models. Select an operating threshold on validation data with a proposed false-positive budget of 1%; freeze the threshold before testing.
- Report recall for each held-out attack type and the observed false-positive rate on normal traffic. Also report precision, F1, PR-AUC, and inference time. The validation budget does not guarantee a 1% test false-positive rate.
- Repeat the main comparison with at least three seeds and report the spread. Compare results with and without one feature group, initially proposed as timing features.

## Demo scope

Show how an analyst could review a flagged example from prepared test data in Syrbar. A flag means **needs review**, not **confirmed incident**. Live traffic monitoring and production integration are outside this initial plan.
