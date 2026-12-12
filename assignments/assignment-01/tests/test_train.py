import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

FILE = Path(__file__).resolve().parents[1] / "train.py"
SPEC = importlib.util.spec_from_file_location("assignment01_train", FILE)
train = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = train
SPEC.loader.exec_module(train)


class TrainingTests(unittest.TestCase):
    def test_sweep_maximizes_recall_under_each_cap(self):
        y = np.array([0, 1, 0, 0, 1, 0, 1, 1])
        scores = np.array([0, 0, .2, .2, .2, .8, .5, 1])
        for point in train.threshold_sweep(y, scores, [0, .25, .5, .75]):
            budget = point["validation_fpr_budget"]
            candidates = np.r_[scores, 1.0]
            feasible = [t for t in candidates if np.mean(scores[y == 0] >= t) <= budget]
            expected = max(np.mean(scores[y == 1] >= t) for t in feasible)
            self.assertEqual(point["validation_recall"], expected)
            self.assertLessEqual(point["validation_fpr"], budget)
            self.assertEqual(point["validation_true_positives"], int(expected * 4))

    def test_sweep_rejects_unaligned_or_nonbinary_labels(self):
        for labels in ([0, 1], [0, 1, 2]):
            with self.assertRaises(ValueError):
                train.threshold_sweep(labels, [.1, .5, .7])

    def test_threshold_uses_a_strict_boundary_for_tied_normal_scores(self):
        y = np.r_[np.zeros(100, dtype=np.uint8), np.ones(2, dtype=np.uint8)]
        p = np.r_[np.repeat(0.1, 97), [0.2, 0.8, 0.8, 0.8, 0.9]]
        result = train.operating_point(y, p)
        self.assertGreater(result["threshold"], 0.8)
        self.assertEqual(result["validation_false_positives"], 0)
        self.assertEqual(result["validation_recall"], 0.5)

    def test_threshold_can_reject_saturated_probabilities(self):
        result = train.operating_point(np.array([0, 1]), np.array([1.0, 1.0]))
        self.assertEqual(result["threshold"], 1.0)
        self.assertEqual(result["validation_fpr"], 0.0)

    def test_threshold_rejects_single_class_validation(self):
        with self.assertRaises(ValueError):
            train.operating_point(np.array([0]), np.array([0.1]))

    def test_checkpoint_restoration_on_synthetic_flows(self):
        torch.set_num_threads(1)
        rng = np.random.default_rng(5)
        data = rng.normal(size=(100, 4)).astype(np.float32)
        target = (data[:, 0] > 0).astype(np.uint8)
        config = train.NeuralConfig(0.01, 0.001, batch_size=16, max_epochs=3, patience=2)
        model, scores, info = train.fit_neural(data[:80], target[:80], data[80:], target[80:], 42, config)
        self.assertEqual(scores.shape, (20,))
        self.assertTrue(np.all((scores >= 0) & (scores <= 1)))
        self.assertEqual(info["validation_ap"], max(row["validation_ap"] for row in info["history"]))
        self.assertFalse(model.training)


if __name__ == "__main__":
    unittest.main()
