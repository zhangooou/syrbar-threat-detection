# Operation Night Shift | Assignment 2

Zhangir Konirkulzhayev · 241114 · CS-2409 · individual project

The two detectors work offline. Never visit, resolve or register any URL from an input file. Treat the files as text. The challenge contains ten fictional scenarios. See Appendix B for contributions and the Task 3 limitation. If the input changes, repeat notebooks 03 and 05 and refresh the report.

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
3. Open the five notebooks in Jupyter or VS Code, select the environment above and execute in numerical order. Use a fresh kernel for each. Do not retune after viewing test outputs.

| Notebook | Role |
| --- | --- |
| 01_urls_baseline | Audit labels, split domains, compare raw and normalized features |
| 02_char_cnn | Train the CNN, freeze thresholds and evaluate both URL models |
| 03_redteam | Score 10 offline scenarios with url, intent (0 or 1), technique |
| 04_hdfs_rnn | Train count and GRU detectors, measure novelty and order sensitivity |
| 05_handover | Run the CLI, verify prediction parity, estimate workload |

Seed 42 controls the split and training. PR-AUC denotes scikit-learn average precision. Models use train-only vocabularies and retain the first L symbols or events. Each .pt stores weights, vocabulary, length, selected epoch and validation threshold. The TF-IDF pipeline uses url.joblib with url_lr_threshold.npy. The event pipeline stores its threshold in counts.joblib. Work files are regenerated locally. Do not submit work/ or data/.
