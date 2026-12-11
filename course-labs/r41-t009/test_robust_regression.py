"""Unit tests for R41-T009 tabular interface robustness and unsupported input rejection."""

import copy
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import DATASET_NOTICE, FIXED_SPLITS, SYNTHETIC_FIXTURE
from robust_regression import run_robustness_pipeline


class TestTabularInterfaceRobustness(unittest.TestCase):
    def setUp(self):
        random.seed(41)
        self.fixture = copy.deepcopy(SYNTHETIC_FIXTURE)

    def test_literal_fixture_and_record_order_invariance_with_id_alignment(self):
        self.assertIn("SYNTHETIC PIPELINE VERIFICATION ONLY", DATASET_NOTICE)
        self.assertEqual([r["x1"] for r in self.fixture], [0, 1, 2, 3, 4, 5])
        self.assertTrue(all(r["x2"] == 1 for r in self.fixture))
        self.assertEqual([r["target"] for r in self.fixture], [2 * r["x1"] + 1 for r in self.fixture])

        baseline = run_robustness_pipeline(self.fixture, FIXED_SPLITS, seed=41)

        # Valid tabular transformation: permute record list order while preserving stable record_ids
        reordered_fixture = [
            self.fixture[5],  # r6
            self.fixture[2],  # r3
            self.fixture[0],  # r1
            self.fixture[4],  # r5
            self.fixture[1],  # r2
            self.fixture[3],  # r4
        ]
        permuted_result = run_robustness_pipeline(reordered_fixture, FIXED_SPLITS, seed=41)

        self.assertEqual(baseline, permuted_result)
        self.assertAlmostEqual(permuted_result["weights"]["w_x1"], 2.0, places=12)
        self.assertAlmostEqual(permuted_result["weights"]["w_bias_x2"], 1.0, places=12)
        self.assertEqual(permuted_result["validation"][0]["record_id"], "r5")
        self.assertAlmostEqual(permuted_result["validation"][0]["prediction"], 9.0, places=12)
        self.assertEqual(permuted_result["test"][0]["record_id"], "r6")
        self.assertAlmostEqual(permuted_result["test"][0]["prediction"], 11.0, places=12)

    def test_rejects_missing_field_unseen_token_and_shape_mismatch(self):
        # 1. Missing required field ('x2' removed from r3)
        missing_field_fixture = copy.deepcopy(self.fixture)
        del missing_field_fixture[2]["x2"]
        with self.assertRaises(ValueError) as ctx1:
            run_robustness_pipeline(missing_field_fixture, FIXED_SPLITS, seed=41)
        self.assertIn("Missing required field", str(ctx1.exception))

        # 2. Unseen categorical/string token in numeric feature ('UNKNOWN')
        unseen_token_fixture = copy.deepcopy(self.fixture)
        unseen_token_fixture[4]["x1"] = "UNKNOWN"
        with self.assertRaises(ValueError) as ctx2:
            run_robustness_pipeline(unseen_token_fixture, FIXED_SPLITS, seed=41)
        self.assertIn("non-numeric", str(ctx2.exception))

        # 3. Feature shape mismatch (unexpected extra column 'x3')
        shape_mismatch_fixture = copy.deepcopy(self.fixture)
        shape_mismatch_fixture[0]["x3"] = 99
        with self.assertRaises(ValueError) as ctx3:
            run_robustness_pipeline(shape_mismatch_fixture, FIXED_SPLITS, seed=41)
        self.assertIn("Shape mismatch", str(ctx3.exception))


if __name__ == "__main__":
    unittest.main()
