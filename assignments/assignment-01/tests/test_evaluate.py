"""Synthetic offline tests; run with python -B -m unittest discover -s assignments/assignment-01/tests."""

import csv
import json
import statistics
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate as part_d


class MetricsTests(unittest.TestCase):
    def test_average_precision_uses_scores_and_threshold_is_inclusive(self):
        metrics = part_d.compute_metrics([0, 1, 1, 0], [0.5, 0.5, 0.25, 0.1], 0.5)
        self.assertAlmostEqual(metrics["pr_auc"], 7 / 12)
        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        for name in ("precision", "recall", "fpr", "macro_f1", "weighted_f1"):
            self.assertEqual(metrics[name], 0.5)
        higher_threshold = part_d.compute_metrics([0, 1], np.array([0.5, 0.5], dtype=np.float32),
                                                  np.nextafter(0.5, 1.0))
        self.assertEqual(higher_threshold["confusion_matrix"], [[1, 0], [1, 0]])
        self.assertEqual(higher_threshold["precision"], 0.0)
        imbalanced = part_d.compute_metrics([0, 0, 0, 1], [0.1, 0.2, 0.3, 0.1], 0.5)
        self.assertAlmostEqual(imbalanced["macro_f1"], 3 / 7)
        self.assertAlmostEqual(imbalanced["weighted_f1"], 9 / 14)

    def test_undefined_metrics_retain_observable_counts(self):
        negatives = part_d.compute_metrics([0, 0], [0.1, 0.6], 0.5)
        self.assertEqual(negatives["confusion_matrix"], [[1, 1], [0, 0]])
        self.assertEqual(negatives["fpr"], 0.5)
        self.assertIsNone(negatives["recall"])
        self.assertIsNone(negatives["pr_auc"])
        self.assertIsNone(negatives["macro_f1"])
        empty = part_d.compute_metrics(np.array([], dtype=int), [], 0.5)
        self.assertEqual(empty["confusion_matrix"], [[0, 0], [0, 0]])
        for name in (*part_d.METRIC_FIELDS, "positive_prevalence"):
            self.assertIsNone(empty[name])


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.runs = root / "runs"
        self.runs.mkdir()
        self.prepared = root / "prepared.npz"
        self.output = root / "output"
        self.arrays = {
            "y_test": np.array([0, 1, 0, 1, 0, 1], dtype=np.uint8),
            "label_test": np.array(["BENIGN", "A", "BENIGN", "B", "BENIGN", "A"]),
            "capture_test": np.array(["z.csv", "a.csv", "z.csv", "a.csv", "z.csv", "a.csv"]),
            "row_test": np.array([5, 5, 7, 2, 11, 9]),
            "shift_test": np.array([True, False, True, False, True, False]),
            "X_test": np.array([[4, 1], [1, 1], [0, 1], [10, 1], [2, 1], [3, 1]], dtype=np.float32),
            "feature_names": np.array(["rate", "constant"]),
        }
        self.save_prepared()
        manifest = []
        good = [0.1, 0.9, 0.1, 0.9, 0.1, 0.9]
        for model, seed, threshold, fit, scores in [
            ("mlp", 2026, 0.5, 5.0, good),
            ("logistic_regression", 42, 0.5, 1.0, good),
            ("mlp", 42, 0.5, 1.0, [0.85, 0.1, 0.05, 0.9, 0.2, 0.8]),
            ("hist_gradient_boosting", 42, 0.4, 2.0, [0.8, 0.15, 0.1, 0.2, 0.1, 0.9]),
            ("mlp", 1024, 0.5, 3.0, good),
        ]:
            filename = f"{model}-{seed}.npy"
            np.save(self.runs / filename, scores)
            manifest.append({"model": model, "seed": seed, "threshold": threshold, "fit_seconds": fit,
                             "parameters": 16 if model == "mlp" else None, "inference_ms_per_1000": 0.5,
                             "score_file": filename})
        manifest[0]["test_order_sha256"] = self.order_digest()
        self.manifest = manifest
        self.save_manifest()

    def save_manifest(self):
        (self.runs / "runs.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def save_prepared(self):
        np.savez(self.prepared, **self.arrays)

    def order_digest(self):
        return part_d.test_order_sha256(self.arrays["capture_test"], self.arrays["row_test"])

    def errors(self):
        return json.loads((self.output / "errors.json").read_text(encoding="utf-8"))

    def test_cli_artifacts_and_reproducible_examples(self):
        part_d.main(["--prepared", str(self.prepared), "--runs", str(self.runs), "--output", str(self.output)])
        files = {p.name: p.read_bytes() for p in self.output.iterdir()}
        self.assertEqual(set(files), {"metrics.json", "metrics.csv", "shift_metrics.csv", "errors.json"})
        metrics = json.loads(files["metrics.json"])
        self.assertEqual(metrics["models"]["mlp"]["seeds"], [42, 1024, 2026])
        by_attack = [r for r in metrics["per_attack"] if r["model"] == "mlp" and r["seed"] == 42]
        self.assertEqual([(r["attack"], r["support"], r["recall"]) for r in by_attack],
                         [("A", 2, 0.5), ("B", 1, 1.0)])
        self.assertEqual(metrics["models"]["mlp"]["mean"]["fit_seconds"], 3.0)
        self.assertEqual(metrics["models"]["mlp"]["sd"]["fit_seconds"], statistics.stdev([1, 3, 5]))
        self.assertIsNone(metrics["models"]["logistic_regression"]["sd"]["pr_auc"])
        self.assertTrue(metrics["runs"][-1]["test_order_verified"])
        self.assertFalse(metrics["runs"][0]["test_order_verified"])
        shift = list(csv.DictReader(files["shift_metrics.csv"].decode().splitlines()))
        self.assertEqual(len(shift), 10)
        self.assertEqual((shift[0]["slice"], shift[0]["support"], shift[0]["positive_support"]),
                         ("high_rate", "3", "0"))
        self.assertEqual((shift[0]["pr_auc"], shift[0]["recall"], shift[1]["fpr"]), ("null", "null", "null"))
        self.assertEqual(shift[3]["threshold"], "0.4")
        errors = self.errors()
        self.assertEqual(errors["representative_mlp_seed"], 42)
        cases = {case["category"]: case for case in errors["cases"]}
        self.assertEqual(set(cases), {"false_positive", "false_negative", "mlp_tree_disagreement"})
        self.assertEqual({(c["capture"], c["row"]) for c in cases.values()},
                         {("z.csv", 5), ("a.csv", 5), ("a.csv", 2)})
        fp = cases["false_positive"]
        self.assertEqual((fp["label"], fp["test_index"], fp["mlp"]["threshold"]), ("BENIGN", 0, 0.5))
        self.assertEqual(fp["local_reference"], {"scope": "same_test_capture", "support": 3})
        self.assertEqual([f["feature"] for f in fp["feature_evidence"]], ["rate"])
        self.assertAlmostEqual(fp["feature_evidence"][0]["z_score"], 1.224744871391589)
        self.manifest.reverse()
        self.save_manifest()
        part_d.evaluate(self.prepared, self.runs, self.output)
        self.assertEqual({p.name: p.read_bytes() for p in self.output.iterdir()}, files)

    def test_reports_three_observed_rows_without_inventing_other_categories(self):
        for run in self.manifest:
            np.save(self.runs / run["score_file"], np.full(6, 0.9))
            if run["model"] == "mlp" and run["seed"] == 42:
                run["seed"] = 23
        self.save_manifest()
        part_d.evaluate(self.prepared, self.runs, self.output)
        errors = self.errors()
        self.assertEqual(errors["representative_mlp_seed"], 23)
        self.assertEqual(errors["observed_case_counts"],
                         {"false_positive": 3, "false_negative": 0, "mlp_tree_disagreement": 0})
        self.assertEqual([case["test_index"] for case in errors["cases"]], [0, 2, 4])

    def test_rejects_inconsistent_label_and_zero_row_id(self):
        self.arrays["row_test"][0] = 0
        self.save_prepared()
        with self.assertRaisesRegex(ValueError, "row_test"):
            part_d.evaluate(self.prepared, self.runs, self.output)
        self.arrays["row_test"][0] = 5
        self.arrays["label_test"][0] = "A"
        self.save_prepared()
        with self.assertRaisesRegex(ValueError, "label_test"):
            part_d.evaluate(self.prepared, self.runs, self.output)

    def test_rejects_shape_and_invalid_probabilities(self):
        path = self.runs / self.manifest[0]["score_file"]
        for scores in (np.zeros((6, 1)), np.zeros(5), np.full(6, np.nan), np.full(6, 1.1)):
            with self.subTest(scores=scores):
                np.save(path, scores)
                with self.assertRaisesRegex(ValueError, "one-dimensional|finite probabilities"):
                    part_d.evaluate(self.prepared, self.runs, self.output)
                self.assertFalse(self.output.exists())

    def test_rejects_missing_or_duplicate_seeds(self):
        run = self.manifest.pop()
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "at least three distinct seeds"):
            part_d.evaluate(self.prepared, self.runs, self.output)
        self.manifest.extend([run, run])
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "duplicate run"):
            part_d.evaluate(self.prepared, self.runs, self.output)

    def test_rejects_duplicate_ids_and_mismatched_order_fingerprint(self):
        row_ids = self.arrays["row_test"].copy()
        self.arrays["row_test"][2] = self.arrays["row_test"][0]
        self.save_prepared()
        with self.assertRaisesRegex(ValueError, r"duplicate \(capture_test, row_test\)"):
            part_d.evaluate(self.prepared, self.runs, self.output)
        self.arrays["row_test"] = row_ids[::-1]
        self.save_prepared()
        with self.assertRaisesRegex(ValueError, "does not match prepared row order"):
            part_d.evaluate(self.prepared, self.runs, self.output)

    def test_rejects_non_basename_score_path(self):
        self.manifest[0]["score_file"] = "..\\example.npy"
        self.save_manifest()
        with self.assertRaisesRegex(ValueError, "score_file must be a .npy basename"):
            part_d.evaluate(self.prepared, self.runs, self.output)


if __name__ == "__main__":
    unittest.main()
