# Operation Night Shift | Assignment 2

Zhangir Konirkulzhayev · 241114 · CS-2409 · individual project

The two detectors work offline. Never visit, resolve or register any URL from an input file. Treat the files as text. The challenge contains ten fictional scenarios. Task 3 reports the final challenge separately from the held-out test. Appendix B records contributions and AI assistance. If the input changes, repeat notebooks 03 and 05 and refresh the report.

## Run an existing checkpoint

Start in the folder containing this README. Use Python 3.13 and a fresh environment. Install the pinned dependencies with `python -m pip install -r requirements.txt`. The submission archive includes models. The source checkout excludes generated checkpoints and raw inputs.

```sh
python predict.py --input redteam_urls.csv --output local_urls.csv
python predict.py --input results/blocks20.csv --output local_blocks.csv
python -m unittest -v
```

Use UTF-8 CSV with a header and exactly one of `url` or `events`. Extra columns are preserved. Event IDs may be space-separated or in a quoted CSV field such as "[E5,E22,E9]". Each output row receives a sigmoid score and a binary alert at the saved threshold. Scores are ranking signals from weighted training, not calibrated risks. No labels, data downloads or notebook state are needed for inference. Use only trusted model files.

## Reproduce from raw data

Place the assignment under assignments/assignment-02. Paths below are relative to this folder.

1. Extract [UCI PhiUSIIL](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset) into `../../data/phiusiil/PhiUSIIL_Phishing_URL_Dataset.csv`.
2. Extract the preprocessed folder of [Loghub HDFS_v1.zip](https://zenodo.org/records/8196385) into `../../data/hdfs_v1/preprocessed/`. Keep Event_traces.csv, anomaly_label.csv and HDFS.log_templates.csv. Archive MD5 from Zenodo is 76a24b4d9a6164d543fb275f89773260.
3. Run `python run_notebooks.py` in this folder, or open the five notebooks in Jupyter or VS Code, select the environment above and execute in numerical order. Use a fresh kernel for each. A full run replaces local models, tables and notebook outputs. Do not retune after viewing test outputs.

| Notebook | Role |
| --- | --- |
| 01_urls_baseline | Audit labels, split domains, compare raw and normalized features |
| 02_char_cnn | Train the CNN, freeze thresholds and evaluate both URL models |
| 03_redteam | Score 10 offline scenarios with url, intent (0 or 1), technique |
| 04_hdfs_rnn | Train count and GRU detectors, measure novelty and order sensitivity |
| 05_handover | Run the CLI, verify prediction parity, estimate workload |

Seed 42 controls the split and training. PR-AUC denotes scikit-learn average precision. Models use train-only vocabularies and retain the first L symbols or events. Each .pt stores weights, vocabulary, length, selected epoch and validation threshold. The TF-IDF pipeline uses url.joblib with url_lr_threshold.npy. The event pipeline stores its threshold in counts.joblib. Work files are regenerated locally. Do not submit work/ or data/.

## Checks and local packaging

Notebook 04 measures the effect of shuffling complete traces before encoding. A second experiment shuffles only the retained events, so that truncation cannot change which events reach the GRU. Both experiments keep the original validation threshold and weights.

After training, `python run_notebooks.py 3 5` reruns just the two offline demonstrations using the local checkpoints, results and work files. The ten fictional examples are fixed. The report counts missed simulated positives separately from false alerts and from errors on held-out domains.

Run `python -m unittest -v` to check parsing, CSV preservation, threshold handling, padding and the four model artifacts. Check that the report matches your run before executing `python package_submission.py`. The command builds `DLC_A2_Syrbar.zip` in this folder from a fixed file list, including the English report, executed notebooks, inference and training code, models, thresholds and results. It excludes raw data, private case files and intermediate files. It does not upload anything.
