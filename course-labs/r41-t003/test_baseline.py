"""Unit tests for R41-T003 majority-class text baseline (offline, CPU-only, fixed seed)."""

import copy
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from baseline import MajorityClassBaseline, run_baseline_experiment
from fixture import DATASET_NOTICE, FIXED_SPLITS, SYNTHETIC_FIXTURE


class TestMajorityClassBaseline(unittest.TestCase):
    def setUp(self):
        random.seed(41)
        self.fixture = copy.deepcopy(SYNTHETIC_FIXTURE)

    def test_literal_fixture_and_majority_baseline_predictions(self):
        self.assertIn("SYNTHETIC PIPELINE VERIFICATION ONLY", DATASET_NOTICE)
        self.assertEqual([r["record_id"] for r in self.fixture], ["t1", "t2", "t3", "t4", "t5", "t6"])
        self.assertEqual(
            [r["text"] for r in self.fixture],
            ["red apple", "green apple", "blue sky", "dark sky", "red fruit", "blue cloud"],
        )
        self.assertEqual([r["label"] for r in self.fixture], [1, 1, 0, 0, 1, 0])

        result = run_baseline_experiment(self.fixture, FIXED_SPLITS)
        # Train split has t1(1), t2(1), t3(0) -> majority class is 1
        self.assertEqual(result["learned_majority_label"], 1)
        self.assertEqual(result["train_class_counts"], {0: 1, 1: 2})

        # Held-out validation split [t4(0)] -> predicts [1], accuracy 0.0
        self.assertEqual(result["validation"]["predictions"], [1])
        self.assertEqual(result["validation"]["accuracy"], 0.0)

        # Held-out test split [t5(1), t6(0)] -> predicts [1, 1], accuracy 0.5
        self.assertEqual(result["test"]["predictions"], [1, 1])
        self.assertEqual(result["test"]["accuracy"], 0.5)

    def test_baseline_parameters_ignore_heldout_labels(self):
        # Even if held-out test labels are flipped, learned majority_label depends ONLY on train
        modified = copy.deepcopy(self.fixture)
        for row in modified:
            if row["record_id"] in ("t4", "t5", "t6"):
                row["label"] = 0

        result = run_baseline_experiment(modified, FIXED_SPLITS)
        self.assertEqual(result["learned_majority_label"], 1)
        self.assertEqual(result["test"]["predictions"], [1, 1])
        self.assertEqual(result["test"]["accuracy"], 0.0)

    def test_failure_cases_unfit_empty_or_overlapping_splits(self):
        model = MajorityClassBaseline()
        with self.assertRaises(RuntimeError):
            model.predict(self.fixture)

        with self.assertRaises(ValueError):
            model.fit([])

        leaky_splits = {
            "train": ["t1", "t2", "t3"],
            "validation": ["t3", "t4"],  # t3 overlaps train
            "test": ["t5", "t6"],
        }
        with self.assertRaises(ValueError):
            run_baseline_experiment(self.fixture, leaky_splits)


if __name__ == "__main__":
    unittest.main()
