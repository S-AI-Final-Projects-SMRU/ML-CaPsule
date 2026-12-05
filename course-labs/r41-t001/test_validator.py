"""Unit tests for R41-T001 schema validator (offline, CPU-only, fixed seed)."""

import copy
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import DATASET_NOTICE, STRATIFIED_SPLIT, SYNTHETIC_FIXTURE
from validator import validate_records


class TestSchemaValidator(unittest.TestCase):
    def setUp(self):
        random.seed(41)
        self.fixture = copy.deepcopy(SYNTHETIC_FIXTURE)

    def test_valid_synthetic_fixture_and_stratified_split(self):
        self.assertIn("SYNTHETIC PIPELINE VERIFICATION ONLY", DATASET_NOTICE)
        self.assertEqual([r["x1"] for r in self.fixture], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(r["x2"] == 1 for r in self.fixture))
        self.assertEqual([r["label"] for r in self.fixture], [0, 0, 0, 0, 1, 1, 1, 1])

        all_split_ids = (
            STRATIFIED_SPLIT["train"]
            + STRATIFIED_SPLIT["validation"]
            + STRATIFIED_SPLIT["test"]
        )
        self.assertEqual(len(all_split_ids), 8)
        self.assertEqual(len(set(all_split_ids)), 8)

        by_id = {r["record_id"]: r for r in self.fixture}
        for split_name, ids in STRATIFIED_SPLIT.items():
            labels = [by_id[rid]["label"] for rid in ids]
            self.assertEqual(labels.count(0), labels.count(1), f"Unbalanced split: {split_name}")

        result = validate_records(self.fixture)
        self.assertTrue(result["valid"])
        self.assertEqual(result["total_records"], 8)
        self.assertEqual(result["errors"], [])

    def test_missing_ids_fail_with_specific_reasons(self):
        rows = [
            {"group_id": "grp-0", "x1": 0, "x2": 1, "label": 0},
            {"record_id": "rec-01", "group_id": "", "x1": 1, "x2": 1, "label": 1},
        ]
        result = validate_records(rows)
        self.assertFalse(result["valid"])
        self.assertEqual(result["total_records"], 2)
        self.assertEqual(len(result["errors"]), 2)
        self.assertEqual(result["errors"][0]["field"], "record_id")
        self.assertIn("Missing", result["errors"][0]["reason"])
        self.assertEqual(result["errors"][1]["record_id"], "rec-01")
        self.assertEqual(result["errors"][1]["field"], "group_id")

    def test_duplicate_record_id_reported_without_dropping_records(self):
        rows = [
            {"record_id": "rec-dup", "group_id": "grp-0", "x1": 0, "x2": 1, "label": 0},
            {"record_id": "rec-dup", "group_id": "grp-1", "x1": "bad", "x2": 1, "label": 1},
        ]
        result = validate_records(rows)
        self.assertFalse(result["valid"])
        self.assertEqual(result["total_records"], 2)
        fields_reported = [(e["record_id"], e["field"]) for e in result["errors"]]
        self.assertIn(("rec-dup", "record_id"), fields_reported)
        self.assertIn(("rec-dup", "x1"), fields_reported)

    def test_malformed_numeric_text_and_tensor_data(self):
        rows = [
            {"record_id": "rec-text", "group_id": "grp-0", "x1": "not-a-number", "x2": 1, "label": 0},
            {"record_id": "rec-tensor", "group_id": "grp-1", "x1": 2, "x2": [[1.0, 2.0]], "label": 1},
            {"record_id": 12345, "group_id": "grp-2", "x1": 3, "x2": 1, "label": "yes"},
        ]
        result = validate_records(rows)
        self.assertFalse(result["valid"])
        self.assertEqual(result["total_records"], 3)
        self.assertEqual(len(result["errors"]), 4)
        reasons = " | ".join(e["reason"] for e in result["errors"])
        self.assertIn("Malformed numeric data in 'x1'", reasons)
        self.assertIn("Malformed numeric data in 'x2'", reasons)
        self.assertIn("Malformed record_id", reasons)
        self.assertIn("Malformed label", reasons)


if __name__ == "__main__":
    unittest.main()
