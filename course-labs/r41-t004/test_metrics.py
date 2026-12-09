"""Unit tests for R41-T004 classification evaluation metrics (offline, CPU-only, fixed seed)."""

import copy
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import (
    CANONICAL_PREDICTION,
    CANONICAL_TRUTH,
    DATASET_NOTICE,
    FIXED_STRATIFIED_SPLIT,
    SYNTHETIC_FIXTURE,
)
from metrics import compute_classification_metrics, cross_check_metrics, validate_splits


class TestClassificationEvaluationMetrics(unittest.TestCase):
    def setUp(self):
        random.seed(41)
        self.fixture = copy.deepcopy(SYNTHETIC_FIXTURE)

    def test_canonical_truth_and_prediction_precision_recall_half(self):
        res = cross_check_metrics(
            CANONICAL_TRUTH, CANONICAL_PREDICTION, average="binary", pos_label=1, zero_division=0.0
        )
        self.assertEqual(res["precision"], 0.5)
        self.assertEqual(res["recall"], 0.5)
        self.assertEqual(res["f1"], 0.5)
        self.assertEqual(res["accuracy"], 0.5)
        self.assertEqual(res["confusion_pos_label"], {"tp": 1, "fp": 1, "fn": 1, "tn": 1})

    def test_synthetic_fixture_schema_and_heldout_split_evaluation(self):
        self.assertIn("SYNTHETIC PIPELINE VERIFICATION ONLY", DATASET_NOTICE)
        self.assertEqual([r["x1"] for r in self.fixture], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(r["x2"] == 1 for r in self.fixture))
        self.assertEqual([r["label"] for r in self.fixture], [0, 0, 0, 0, 1, 1, 1, 1])

        by_id = validate_splits(self.fixture, FIXED_STRATIFIED_SPLIT)
        # Held-out validation + test rows: rec-02(0), rec-06(1), rec-03(0), rec-07(1)
        heldout_ids = FIXED_STRATIFIED_SPLIT["validation"] + FIXED_STRATIFIED_SPLIT["test"]
        heldout_truth = [by_id[rid]["label"] for rid in heldout_ids]  # [0, 1, 0, 1]
        heldout_pred = [1, 1, 0, 0]  # 1 TP, 1 FP, 1 FN, 1 TN -> precision=0.5, recall=0.5

        eval_res = cross_check_metrics(heldout_truth, heldout_pred, average="binary", zero_division=0.0)
        self.assertEqual(eval_res["precision"], 0.5)
        self.assertEqual(eval_res["recall"], 0.5)

        macro_res = compute_classification_metrics(heldout_truth, heldout_pred, average="macro", zero_division=0.0)
        self.assertEqual(macro_res["precision"], 0.5)
        self.assertEqual(macro_res["recall"], 0.5)

    def test_zero_denominator_behavior_default_and_raise(self):
        # All-zero predictions -> TP + FP == 0 (undefined precision denominator)
        y_true = [1, 1, 0, 0]
        y_pred_none_positive = [0, 0, 0, 0]

        safe_res = compute_classification_metrics(y_true, y_pred_none_positive, average="binary", zero_division=0.0)
        self.assertEqual(safe_res["precision"], 0.0)
        self.assertEqual(safe_res["recall"], 0.0)
        self.assertEqual(safe_res["f1"], 0.0)

        with self.assertRaises(ValueError) as ctx:
            compute_classification_metrics(y_true, y_pred_none_positive, average="binary", zero_division="raise")
        self.assertIn("Zero denominator", str(ctx.exception))

    def test_failure_cases_invalid_inputs_and_overlapping_splits(self):
        with self.assertRaises(ValueError):
            compute_classification_metrics([1, 0], [1])  # length mismatch

        with self.assertRaises(ValueError):
            compute_classification_metrics([1, 2], [1, 0])  # non-binary label

        with self.assertRaises(ValueError):
            compute_classification_metrics([1, 0], [1, 0], average="micro")  # unsupported average

        leaky_splits = {
            "train": ["rec-00", "rec-01", "rec-04", "rec-05"],
            "validation": ["rec-02", "rec-06", "rec-00"],  # overlapping rec-00
            "test": ["rec-03", "rec-07"],
        }
        with self.assertRaises(ValueError):
            validate_splits(self.fixture, leaky_splits)


if __name__ == "__main__":
    unittest.main()
