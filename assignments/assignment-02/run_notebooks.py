"""Run the assignment notebooks in independent Python kernels."""
import argparse
import os
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient


def execute(path):
    print(f"Running {path.name}", flush=True)
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=3600, kernel_name="python3",
                            record_timing=False, allow_errors=False)
    # Force the current interpreter even when the default Jupyter kernel is global.
    client.km = client.create_kernel_manager()
    client.km.kernel_spec.argv[0] = sys.executable
    client.execute(cleanup_kc=True)
    nbformat.validate(notebook)
    for cell in notebook.cells:
        if cell.cell_type == "code" and cell.source.strip():
            if cell.execution_count is None or not cell.outputs:
                raise RuntimeError(f"Missing evidence in {path.name}: {cell.source[:60]}")
    temporary = path.with_suffix(".ipynb.tmp")
    nbformat.write(notebook, temporary)
    temporary.replace(path)
    print(f"Saved {path.name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="*", type=int, help="Task numbers, default 1 through 5")
    args = parser.parse_args()
    os.chdir(Path(__file__).resolve().parent)
    # Limit BLAS overhead during sparse logistic regression.
    os.environ.update(OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for folder in ("models", "work", "results"):
        Path(folder).mkdir(exist_ok=True)
    for task in args.tasks or range(1, 6):
        path, = Path.cwd().glob(f"{task:02}_*.ipynb")
        execute(path)
