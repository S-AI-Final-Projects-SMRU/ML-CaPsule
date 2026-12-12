"""Unit tests for R41-T008 moving-average forecast error-analysis report."""

import copy
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from error_analysis import (
    build_error_analysis_report,
    run_error_analysis_pipeline,
    trailing_moving_average_forecast,
)
from fixture import DATASET_NOTICE, FIXED_CHRONOLOGICAL_SPLITS, SYNTHETIC_FIXTURE


class TestMovingAverageErrorAnalysis(unittest.TestCase):
    def setUp(self):
        random.seed(41)
        self.fixture = copy.deepcopy(SYNTHETIC_FIXTURE)

    def test_literal_fixture_and_injected_wrong_prediction_report(self):
        self.assertIn("SYNTHETIC PIPELINE VERIFICATION ONLY", DATASET_NOTICE)
        self.assertEqual([r["record_id"] for r in self.fixture], [f"d{i}" for i in range(1, 11)])
        self.assertEqual([r["value"] for r in self.fixture], [10, 12, 11, 13, 15, 14, 16, 18, 17, 19])
        self.assertEqual(FIXED_CHRONOLOGICAL_SPLITS["train"], ["d1", "d2", "d3", "d4", "d5", "d6"])
        self.assertEqual(FIXED_CHRONOLOGICAL_SPLITS["validation"], ["d7", "d8"])
        self.assertEqual(FIXED_CHRONOLOGICAL_SPLITS["test"], ["d9", "d10"])

        # Window=3 trailing moving averages:
        # d7 (expected 16): mean(13, 15, 14) = 14.0  -> lag_underprediction
        # d8 (expected 18): mean(15, 14, 16) = 15.0  -> lag_underprediction
        # d9 (expected 17): mean(14, 16, 18) = 16.0  -> lag_underprediction
        # d10 (expected 19): deliberately wrong prediction = 99.0 -> injected_test_error
        res = run_error_analysis_pipeline(
            self.fixture,
            FIXED_CHRONOLOGICAL_SPLITS,
            window=3,
            tolerance=1e-9,
            injected_errors={"d10": 99.0},
        )
        report = res["report"]

        # Verify injected wrong prediction appears with exact record_id, values, and category
        by_err_id = {row["record_id"]: row for row in report["error_rows"]}
        self.assertIn("d10", by_err_id)
        self.assertEqual(by_err_id["d10"]["expected_value"], 19.0)
        self.assertEqual(by_err_id["d10"]["predicted_value"], 99.0)
        self.assertEqual(by_err_id["d10"]["reason_category"], "injected_test_error")

        # Verify aggregate error counts match the detailed rows
        self.assertEqual(report["total_error_count"], len(report["error_rows"]))
        self.assertEqual(report["total_error_count"], 4)
        self.assertEqual(
            report["counts_by_category"],
            {
                "injected_test_error": 1,
                "lag_underprediction": 3,
                "lag_overprediction": 0,
            },
        )
        self.assertEqual(sum(report["counts_by_category"].values()), report["total_error_count"])

    def test_correct_prediction_is_excluded_from_error_report(self):
        # Construct forecasts where d7 is exact (16.0 == 16.0) and d10 has a deliberate wrong prediction (5.0 != 19.0)
        sample_forecasts = [
            {
                "record_id": "d7",
                "split": "validation",
                "expected_value": 16.0,
                "predicted_value": 16.0,
                "is_injected": False,
            },
            {
                "record_id": "d10",
                "split": "test",
                "expected_value": 19.0,
                "predicted_value": 5.0,
                "is_injected": True,
            },
        ]
        report = build_error_analysis_report(sample_forecasts, tolerance=1e-9)
        reported_ids = [row["record_id"] for row in report["error_rows"]]

        self.assertNotIn("d7", reported_ids)
        self.assertEqual(reported_ids, ["d10"])
        self.assertEqual(report["correct_count"], 1)
        self.assertEqual(report["total_error_count"], 1)
        self.assertEqual(report["counts_by_category"]["injected_test_error"], 1)

    def test_failure_cases_shuffled_splits_and_unknown_injection(self):
        shuffled_splits = {
            "train": ["d1", "d3", "d2", "d4", "d5", "d6"],
            "validation": ["d7", "d8"],
            "test": ["d9", "d10"],
        }
        with self.assertRaises(ValueError) as ctx1:
            trailing_moving_average_forecast(self.fixture, shuffled_splits, window=3)
        self.assertIn("Chronological order violated", str(ctx1.exception))

        with self.assertRaises(ValueError):
            trailing_moving_average_forecast(
                self.fixture, FIXED_CHRONOLOGICAL_SPLITS, window=3, injected_errors={"d99": 0.0}
            )


if __name__ == "__main__":
    unittest.main()
