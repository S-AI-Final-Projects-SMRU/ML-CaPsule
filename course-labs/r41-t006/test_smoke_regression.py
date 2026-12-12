"""Unit tests for R41-T006 bounded CPU regression smoke test."""

import copy
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import DATASET_NOTICE, FIXED_SPLITS, SYNTHETIC_FIXTURE
from smoke_regression import BoundedLinearSmokeRegressor, run_smoke_pipeline


class TestBoundedRegressionSmokePipeline(unittest.TestCase):
    def setUp(self):
        random.seed(41)
        self.fixture = copy.deepcopy(SYNTHETIC_FIXTURE)

    def test_literal_fixture_and_bounded_smoke_run_outputs(self):
        self.assertIn("SYNTHETIC PIPELINE VERIFICATION ONLY", DATASET_NOTICE)
        self.assertEqual([r["record_id"] for r in self.fixture], ["r1", "r2", "r3", "r4", "r5", "r6"])
        self.assertEqual([r["x1"] for r in self.fixture], [0, 1, 2, 3, 4, 5])
        self.assertTrue(all(r["x2"] == 1 for r in self.fixture))
        self.assertEqual([r["target"] for r in self.fixture], [2 * r["x1"] + 1 for r in self.fixture])

        res = run_smoke_pipeline(self.fixture, FIXED_SPLITS, update_steps=10, learning_rate=0.05, seed=41)
        self.assertEqual(res["sample_count"], 6)
        self.assertLessEqual(res["sample_count"], 32)
        self.assertEqual(res["step_count"], 10)
        self.assertLessEqual(res["step_count"], 20)
        self.assertFalse(res["is_constant_baseline"])

        res_repeat = run_smoke_pipeline(self.fixture, FIXED_SPLITS, update_steps=10, learning_rate=0.05, seed=41)
        self.assertEqual(res["test"]["predictions"], res_repeat["test"]["predictions"])
        self.assertAlmostEqual(res["test"]["predictions"][0], 11.037794422762948, places=12)

        for split_name, expected_len in (("train", 4), ("validation", 1), ("test", 1)):
            split_out = res[split_name]
            self.assertEqual(split_out["prediction_shape"], [expected_len])
            self.assertEqual(len(split_out["predictions"]), expected_len)
            self.assertTrue(all(math.isfinite(p) for p in split_out["predictions"]))
            self.assertTrue(math.isfinite(split_out["mse_loss"]))

    def test_failure_cases_caps_unfit_and_overlapping_splits(self):
        with self.assertRaises(ValueError):
            BoundedLinearSmokeRegressor(update_steps=25)

        with self.assertRaises(RuntimeError):
            BoundedLinearSmokeRegressor().predict(self.fixture)

        oversized = [
            {"record_id": f"r{i}", "x1": i, "x2": 1, "target": 2 * i + 1} for i in range(33)
        ]
        with self.assertRaises(ValueError):
            run_smoke_pipeline(oversized, FIXED_SPLITS)

        leaky_splits = {
            "train": ["r1", "r2", "r3", "r4"],
            "validation": ["r4", "r5"],
            "test": ["r6"],
        }
        with self.assertRaises(ValueError):
            run_smoke_pipeline(self.fixture, leaky_splits)


if __name__ == "__main__":
    unittest.main()
