"""Create a local ZIP from a fixed list of submission files. No network access."""
import csv
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
MODELS = ["url.pt", "events.pt", "url.joblib", "url_lr_threshold.npy", "counts.joblib"]
NOTEBOOKS = ["01_urls_baseline", "02_char_cnn", "03_redteam", "04_hdfs_rnn", "05_handover"]
RESULTS = ["url_history", "events_history", "url_test", "log_test", "redteam_analysis",
           "redteam_scored", "blocks20", "blocks20_scored"]


def validate():
    if sum((ROOT / "models" / f).stat().st_size for f in MODELS) >= 50_000_000:
        raise ValueError("Models exceed the submission limit")
    for name in NOTEBOOKS:
        notebook = json.loads((ROOT / f"{name}.ipynb").read_text(encoding="utf-8"))
        code = [c for c in notebook["cells"] if c["cell_type"] == "code"]
        if not code or any(not c["execution_count"] or not c["outputs"] or
                           any(o["output_type"] == "error" for o in c["outputs"]) for c in code):
            raise ValueError(f"Check execution of {name}")
    for source, output, size in [("redteam_urls.csv", "redteam_scored", 10),
                                 ("results/blocks20.csv", "blocks20_scored", 20)]:
        with (ROOT / source).open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.reader(f))
        with (ROOT / "results" / f"{output}.csv").open(encoding="utf-8", newline="") as f:
            scored = list(csv.reader(f))
        if (len(rows) != size + 1 or rows != [r[:-2] for r in scored]
                or scored[0][-2:] != ["score", "alert"]
                or any(not 0 <= float(r[-2]) <= 1 or r[-1] not in ("0", "1")
                       for r in scored[1:])):
            raise ValueError(f"Invalid scored file for {source}")


def package():
    validate()
    files = ["README.md", "requirements.txt", "predict.py", "detectors.py", "study.py",
             "test_detectors.py", "run_notebooks.py", "package_submission.py",
             "redteam_urls.csv", "DLC_A2_Syrbar_report.pdf"]
    files += [f"{name}.ipynb" for name in NOTEBOOKS]
    files += [f"models/{name}" for name in MODELS]
    files += [f"results/{name}.csv" for name in RESULTS]
    archive = ROOT / "DLC_A2_Syrbar.zip"
    temporary = archive.with_suffix(".zip.tmp")
    with ZipFile(temporary, "w", ZIP_DEFLATED) as z:
        for name in files:
            if not (ROOT / name).stat().st_size:
                raise ValueError(f"Empty file: {name}")
            z.write(ROOT / name, name)
    with ZipFile(temporary) as z:
        if z.testzip() is not None:
            raise ValueError("Archive integrity check failed")
    temporary.replace(archive)
    print(f"{archive.name}: {len(files)} files, {archive.stat().st_size:,} bytes")


if __name__ == "__main__":
    package()
