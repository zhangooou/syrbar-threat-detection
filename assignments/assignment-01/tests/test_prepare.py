"""Synthetic pipeline checks; no real captures are opened."""

import csv
import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np


PREPARE = Path(__file__).resolve().parents[1] / "prepare.py"
spec = importlib.util.spec_from_file_location("assignment_prepare", PREPARE)
prepare = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare)

FIELDS = ["Destination Port", "Flow ID", "Fwd Header Length", "Flow Packets/s", "Slope",
          "Always Zero", "Fwd Header Length", "Label"]
ATTACK = "Web Attack � XSS"


def row(rate, header, slope, label="BENIGN", port=80, constant=0, second_header=None):
    return [port, f"flow-{port}", header, rate, slope, constant,
            header if second_header is None else second_header, label]


class PrepareTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = self.root / "raw"
        self.raw.mkdir()
        self.audit = self.root / "audit.json"
        self.output = self.root / "out"
        self.contents = dict(zip(prepare.SPLIT_FILES["train"], [
            [row(10, 1, 1), row(20, 2, 2), row(20, 2, 2, "Other", port=323)],
            [row(30, 3, 3), row(40, 4, 4)],
            [row(50, 5, "", ATTACK), row(60, 6, 6)],
            [row(70, 7, 7)],
            [row(80, 8, 8), row(90, 9, 9), row(100, 10, 10)],
        ]))
        self.contents[prepare.SPLIT_FILES["val"][0]] = [
            row(20, 2, 2, "Other", port=44, constant=999), row(110, 11, 11), row(115, 12, 12),
        ]
        self.contents.update(zip(prepare.SPLIT_FILES["test"], [
            [row(110, 11, 11), row(91, 13, 13), row(92, 14, 14, ATTACK),
             row("Infinity", 15, 15), row("-Infinity", 16, 16)],
            [row(50, 5, 5), row(99, 17, 17, f" {ATTACK} ")],
        ]))

    def write_fixture(self):
        entries = []
        all_counts = Counter()
        for name, rows in self.contents.items():
            path = self.raw / name
            with path.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow([f" {field}" for field in FIELDS])
                writer.writerows(rows)
            counts = Counter(values[-1].strip() for values in rows)
            all_counts.update(counts)
            entries.append({"file": name, "bytes": path.stat().st_size,
                            "sha256": prepare.sha256_file(path), "rows": len(rows),
                            "blank_lines": 0, "repeated_headers": 0, "class_counts": counts})
        self.audit.write_text(json.dumps({"file_count": len(entries), "columns": FIELDS,
                                          "column_count_including_label": len(FIELDS), "captures": entries,
                                          "totals": {"rows": sum(all_counts.values())}, "class_counts": all_counts}),
                              encoding="utf-8")

    def test_capture_cannot_be_reused_in_test(self):
        self.write_fixture()
        overlap = prepare.SPLIT_FILES["test"] + prepare.SPLIT_FILES["val"]
        with patch.dict(prepare.SPLIT_FILES, test=overlap):
            with self.assertRaisesRegex(ValueError, "exactly once"):
                prepare.prepare(self.raw, self.audit, self.output)

    def test_pipeline_keeps_priority_and_train_only_parameters(self):
        self.write_fixture()
        # Force duplicate groups and preprocessing batches to span chunk boundaries.
        with patch.object(prepare, "CHUNK_ROWS", 2):
            prepare.prepare(self.raw, self.audit, self.output)
        report = json.loads((self.output / "split_audit.json").read_text(encoding="utf-8"))
        with np.load(self.output / "prepared.npz", allow_pickle=False) as data:
            np.testing.assert_array_equal(data["feature_names"], ["Fwd Header Length", "Flow Packets/s", "Slope"])
            for split, rows in {"train": 10, "val": 2, "test": 5}.items():
                x, y = data[f"X_{split}"], data[f"y_{split}"]
                self.assertEqual(x.shape, (rows, 3))
                self.assertEqual(x.dtype, np.float32)
                self.assertTrue(np.isfinite(x).all())
                self.assertEqual(y.shape, (rows,))
                self.assertNotIn("Other", report["splits"][split]["retained"]["original_class_counts"])
            np.testing.assert_array_equal(data["row_test"], [2, 3, 4, 5, 2])
            self.assertEqual(data["capture_test"].tolist(), [prepare.SPLIT_FILES["test"][0]] * 4 +
                             [prepare.SPLIT_FILES["test"][1]])
            np.testing.assert_array_equal(data["y_test"], [0, 1, 0, 0, 1])
            np.testing.assert_array_equal(data["label_test"], ["BENIGN", ATTACK, "BENIGN", "BENIGN", ATTACK])
            np.testing.assert_array_equal(data["shift_test"], [False, True, False, False, True])
            self.assertEqual(data["shift_test"].dtype, np.bool_)
            scale = report["preprocessing"]
            self.assertEqual(scale["median"], [5.0, 50.0, 5.0])
            self.assertAlmostEqual(scale["mean"][1], (sum(range(10, 101, 10)) + 20) / 11)
            np.testing.assert_allclose(data["X_test"][2:4, 1], (50 - scale["mean"][1]) / scale["scale"][1])
        duplicates = report["duplicates"]
        self.assertEqual(duplicates["before"]["cross_split_pairs"]["train__val"],
                         {"shared_hashes": 1, "rows_in_train": 2, "rows_in_val": 1})
        self.assertEqual(duplicates["before"]["cross_split_pairs"]["train__test"]["shared_hashes"], 1)
        self.assertEqual(duplicates["before"]["cross_split_pairs"]["val__test"]["shared_hashes"], 1)
        self.assertEqual(duplicates["before"]["binary_label_conflicts"]["hash_groups"], 2)
        self.assertTrue(all(not pair["shared_hashes"] for pair in duplicates["after"]["cross_split_pairs"].values()))
        self.assertEqual(report["shift"]["threshold"], 91)
        self.assertEqual(report["shift"]["nonfinite_retained_test_rows"], 2)
        self.assertEqual(report["splits"]["test"]["retained"]["rows_with_any_nonfinite"], 2)
        self.assertEqual(report["duplicate_header_check"]["positions_1_based"], [3, 7])

    def test_hash_mismatch_fails_before_export(self):
        self.write_fixture()
        path = self.raw / prepare.SPLIT_FILES["test"][0]
        body = path.read_bytes()
        path.write_bytes(body.replace(b"110", b"111", 1))
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            prepare.prepare(self.raw, self.audit, self.output)
        self.assertFalse(self.output.exists())

    def test_different_duplicate_header_fails_even_with_audited_bytes(self):
        self.contents[prepare.SPLIT_FILES["test"][0]][1] = row(91, 13, 13, second_header=9)
        self.write_fixture()
        with self.assertRaisesRegex(ValueError, "data row 2: positional Fwd Header Length columns differ"):
            prepare.prepare(self.raw, self.audit, self.output)
        self.assertFalse(self.output.exists())

    def test_fixed_near_constant_rule(self):
        train = np.zeros((1000, 4), dtype=np.float64)
        train[:, 0] = np.nan
        train[-1, 2] = 1
        train[-2:, 3] = 1
        columns = [{} for _ in range(4)]
        selected, medians = prepare.fit_features(train, list(range(4)), columns)
        self.assertEqual(selected, [3])
        np.testing.assert_array_equal(medians, [0.0])
        self.assertEqual([col["decision"] for col in columns],
                         ["all_train_values_missing", "exactly_constant_on_finite_train",
                          "near_constant_on_finite_train", "retained_model_feature"])
        self.assertEqual(columns[2]["train_dominant_fraction"], 0.999)


if __name__ == "__main__":
    unittest.main()
