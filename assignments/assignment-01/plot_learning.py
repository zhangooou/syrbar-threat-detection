"""Export static, print-ready views of the selected MLP learning curves."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator

BLUE = "#257de0"
ORANGE = "#e76624"
INK = "#191919"
GRID = "#e8ebee"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="training runs.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    entries = json.loads(args.runs.read_text(encoding="utf-8"))
    mlp = sorted((entry for entry in entries if entry["model"] == "mlp"), key=lambda e: e["seed"])
    if len(mlp) < 3:
        parser.error("need the completed runs for at least three MLP seeds")
    args.output.mkdir(parents=True, exist_ok=True)

    with (args.output / "learning_curves.csv").open("w", newline="", encoding="utf-8") as handle:
        keys = ["seed", "epoch", "train_weighted_loss", "validation_weighted_loss", "validation_ap", "selected"]
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        for entry in mlp:
            for row in entry["history"]:
                writer.writerow({"seed": entry["seed"], **row, "selected": row["epoch"] == entry["best_epoch"]})

    plt.rcParams.update({"text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GRID,
                         "xtick.color": INK, "ytick.color": INK, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(len(mlp), 2, squeeze=False, sharex=True,
                             figsize=(9, 2.05 * len(mlp) + 1.2), layout="constrained")
    peak_ap = max(row["validation_ap"] for entry in mlp for row in entry["history"])
    for i, (entry, (loss, ap)) in enumerate(zip(mlp, axes)):
        history = entry["history"]
        epoch = [row["epoch"] for row in history]
        best = entry["best_epoch"]
        for axis in (loss, ap):
            axis.grid(axis="y", color=GRID, linewidth=0.8)
            axis.set_axisbelow(True)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        loss.plot(epoch, [r["train_weighted_loss"] for r in history], color=BLUE, lw=2,
                  marker="o" if len(epoch) == 1 else None, label="Train")
        loss.plot(epoch, [r["validation_weighted_loss"] for r in history], color=ORANGE, lw=2,
                  linestyle="--", marker="s" if len(epoch) == 1 else None, label="Validation")
        loss.legend(frameon=False, loc="best", fontsize=8)
        ap.plot(epoch, [r["validation_ap"] for r in history], color=BLUE, lw=2)
        ap.scatter([best], [entry["validation_ap"]], c=BLUE, s=64, edgecolors="white", linewidths=1.5, zorder=4)
        ap.set_title(f"Seed {entry['seed']} · best epoch {best}", loc="left", fontsize=10)
        ap.set_ylim(bottom=0, top=min(1.05, max(0.01, 1.15 * peak_ap)))
        loss.set_title(f"Seed {entry['seed']}", loc="left", fontsize=10)
        loss.set_ylabel("Weighted BCE")
        ap.set_ylabel("Validation AP")
        if i == len(mlp) - 1:
            loss.set_xlabel("Epoch")
            ap.set_xlabel("Epoch")
    fig.suptitle("MLP learning curves | fixed capture split", fontsize=15, fontweight="bold")
    fig.savefig(args.output / "learning_curves.png", dpi=190, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
