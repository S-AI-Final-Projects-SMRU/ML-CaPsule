"""Unit tests for R41-T005 train-only numeric preprocessing (offline, CPU-only, fixed seed)."""

import copy
import math
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import DATASET_NOTICE, FEATURE_ORDER, FIXED_SPLITS, SYNTHETIC_FIXTURE
from preprocess import TrainOnlyNumericPreprocessor, run_preprocessing_pipeline


class TestTrainOnlyNumericPreprocessor(unittest.TestCase):
    def setUp(self):
        random.seed(41)
        self.fixture = copy.deepcopy(SYNTHETIC_FIXTURE)

    def test_literal_fixture_formula_and_transformed_values_dtype_shape(self):
        self.assertIn("SYNTHETIC PIPELINE VERIFICATION ONLY", DATASET_NOTICE)
        self.assertEqual([r["x1"] for r in self.fixture], [0, 1, 2, 3, 4, 5])
        self.assertTrue(all(r["x2"] == 1 for r in self.fixture))
        self.assertEqual([r["target"] for r in self.fixture], [2 * r["x1"] + 1 for r in self.fixture])

        result = run_preprocessing_pipeline(self.fixture, FIXED_SPLITS)
        self.assertEqual(tuple(result["feature_order"]), FEATURE_ORDER)

        # Training rows r1..r4 have x1=[0,1,2,3] -> mean=1.5, std=sqrt(1.25); x2=[1,1,1,1] -> mean=1.0, std=0.0
        expected_std_x1 = math.sqrt(1.25)
        self.assertAlmostEqual(result["fitted_params"]["means"]["x1"], 1.5, places=12)
        self.assertAlmostEqual(result["fitted_params"]["stds"]["x1"], expected_std_x1, places=12)
        self.assertAlmostEqual(result["fitted_params"]["means"]["x2"], 1.0, places=12)
        self.assertAlmostEqual(result["fitted_params"]["stds"]["x2"], 0.0, places=12)

        # Check shape and exact float dtype across train (4x2), validation (1x2), and test (1x2)
        self.assertEqual((len(result["train_X"]), len(result["train_X"][0])), (4, 2))
        self.assertEqual((len(result["validation_X"]), len(result["validation_X"][0])), (1, 2))
        self.assertEqual((len(result["test_X"]), len(result["test_X"][0])), (1, 2))

        for split_key in ("train_X", "validation_X", "test_X"):
            for row in result[split_key]:
                self.assertEqual(len(row), 2)
                self.assertTrue(all(type(val) is float for val in row))

        # Validation r5 (x1=4, x2=1) and Test r6 (x1=5, x2=1)
        self.assertAlmostEqual(result["validation_X"][0][0], (4.0 - 1.5) / expected_std_x1, places=12)
        self.assertEqual(result["validation_X"][0][1], 0.0)
        self.assertAlmostEqual(result["test_X"][0][0], (5.0 - 1.5) / expected_std_x1, places=12)
        self.assertEqual(result["test_X"][0][1], 0.0)

    def test_transform_cannot_fit_or_mutate_parameters_from_heldout_input(self):
        by_id = {r["record_id"]: r for r in self.fixture}
        train_rows = [by_id[rid] for rid in FIXED_SPLITS["train"]]
        prep = TrainOnlyNumericPreprocessor().fit(train_rows)
        params_before = copy.deepcopy(prep.fitted_params)

        # Pass extreme held-out values and missing values into transform()
        extreme_heldout = [
            {"record_id": "r5", "x1": 10000, "x2": None, "target": 20001},
            {"record_id": "r6", "x1": None, "x2": 999, "target": 0},
        ]
        transformed = prep.transform(extreme_heldout)

        # Fitted parameters remain completely unchanged after transform()
        self.assertEqual(prep.fitted_params, params_before)
        # Missing x1 imputes training mean 1.5 -> scaled value is 0.0
        self.assertEqual(transformed[1][0], 0.0)
        # Missing x2 imputes training mean 1.0 -> scaled value is 0.0
        self.assertEqual(transformed[0][1], 0.0)

    def test_deliberate_contamination_and_unfit_calls_are_rejected(self):
        prep = TrainOnlyNumericPreprocessor()
        with self.assertRaises(RuntimeError):
            prep.transform(self.fixture)

        # Deliberate contamination: held-out test record r6 also placed in train split
        contaminated_splits = {
            "train": ["r1", "r2", "r3", "r4", "r6"],
            "validation": ["r5"],
            "test": ["r6"],
        }
        with self.assertRaises(ValueError) as ctx:
            run_preprocessing_pipeline(self.fixture, contaminated_splits)
        self.assertIn("Contamination detected", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
