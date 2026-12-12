"""Cross-check the published offline report without private arrays or checkpoints."""

import csv
import json
from pathlib import Path
from statistics import mean, stdev
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class ReportTests(unittest.TestCase):
    def test_group_and_feature_independence(self):
        raw = json.loads((ROOT.parents[1] / "data/cic-ids2017/audit.json").read_text(encoding="utf-8"))
        audit = read("split_audit.json")
        groups = audit["split_files_in_priority_order"]
        files = [f for group in groups.values() for f in group]
        self.assertCountEqual(files, [c["file"] for c in raw["captures"]])
        for c in raw["captures"]:
            group = audit["captures"][c["file"]]
            self.assertIn(c["file"], groups[group["split"]])
            self.assertEqual(c["sha256"], group["verified_sha256"])
        for pair in audit["duplicates"]["after"]["cross_split_pairs"].values():
            self.assertEqual(pair["shared_hashes"], 0)
        self.assertEqual(raw["columns"], [c["header"] for c in audit["columns"]])
        retained = [c["header"] for c in audit["columns"] if c["decision"] == "retained_model_feature"]
        self.assertEqual(retained, audit["preprocessing"]["feature_names"])
        self.assertTrue(set(retained).isdisjoint({"Destination Port", "Label"}))

    def test_selected_runs_use_validation_only(self):
        training = read("training-summary.json")
        metrics = read("metrics.json")
        selected = {(r["model"], r["seed"]): r for r in training["selected_runs"]}
        curves = rows("learning_curves.csv")
        for result in metrics["runs"]:
            model, seed = result["model"], result["seed"]
            run = selected[model, seed]
            eligible = [r for r in training["tuning"][model] if r.get("converged", True)]
            self.assertGreaterEqual(len(eligible), 2)
            self.assertEqual(run["config"], max(eligible, key=lambda r: r["validation_ap"])["config"])
            locked, = [p for p in run["validation_sweep"] if p["validation_fpr_budget"] == 0.01]
            self.assertLessEqual(locked["validation_fpr"], 0.01)
            self.assertEqual(locked["threshold"], run["threshold"])
            self.assertEqual(result["threshold"], run["threshold"])
            self.assertTrue(result["test_order_verified"])
            if model == "mlp":
                history = [r for r in curves if int(r["seed"]) == seed]
                best, = [r for r in history if r["selected"] == "True"]
                self.assertEqual(int(best["epoch"]), run["best_epoch"])
                self.assertEqual(float(best["validation_ap"]), max(float(r["validation_ap"]) for r in history))
                self.assertEqual(float(best["validation_ap"]), run["validation_ap"])

    def test_report_totals_and_seed_spread(self):
        report = read("metrics.json")
        shift = rows("shift_metrics.csv")
        test = read("split_audit.json")["splits"]["test"]["retained"]
        for run in report["runs"]:
            def matches(r):
                return r["model"] == run["model"] and int(r["seed"]) == run["seed"]

            slices = [r for r in shift if matches(r)]
            self.assertCountEqual([r["slice"] for r in slices], ["high_rate", "complement"])
            self.assertTrue(all(float(r["threshold"]) == run["threshold"] for r in slices))
            for key in ("tn", "fp", "fn", "tp"):
                self.assertEqual(sum(int(r[key]) for r in slices), run[key])
            self.assertEqual(run["support"], test["rows"])
            labels = [r for r in report["per_attack"] if matches(r)]
            for key in ("tp", "fn"):
                self.assertEqual(sum(r[key] for r in labels), run[key])
            for r in labels:
                self.assertEqual(r["support"], test["original_class_counts"][r["attack"]])
                self.assertAlmostEqual(r["recall"], r["tp"] / r["support"])
        neural = [r for r in report["runs"] if r["model"] == "mlp"]
        self.assertGreaterEqual(len({r["seed"] for r in neural}), 3)
        for key in ("pr_auc", "precision", "recall", "macro_f1", "weighted_f1", "fpr",
                    "fit_seconds", "inference_ms_per_1000", "parameters"):
            values = [r[key] for r in neural]
            self.assertAlmostEqual(report["models"]["mlp"]["mean"][key], mean(values))
            self.assertAlmostEqual(report["models"]["mlp"]["sd"][key], stdev(values))
