"""Unit tests for R41-T002 deterministic split manifest (offline, CPU-only, fixed seed)."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import DATASET_NOTICE, FIXED_STRATIFIED_SPLIT, SYNTHETIC_FIXTURE
from split_manifest import build_deterministic_manifest, validate_split_manifest


class TestDeterministicSplitManifest(unittest.TestCase):
    def setUp(self):
        self.fixture = copy.deepcopy(SYNTHETIC_FIXTURE)

    def test_fixed_stratified_manifest_is_disjoint_group_isolated_and_repeatable(self):
        self.assertIn("SYNTHETIC PIPELINE VERIFICATION ONLY", DATASET_NOTICE)
        self.assertEqual([r["x1"] for r in self.fixture], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(r["x2"] == 1 for r in self.fixture))
        self.assertEqual([r["label"] for r in self.fixture], [0, 0, 0, 0, 1, 1, 1, 1])

        with tempfile.TemporaryDirectory() as tmpdir:
            out_a = Path(tmpdir) / "manifest_a.json"
            out_b = Path(tmpdir) / "manifest_b.json"

            m1 = build_deterministic_manifest(
                self.fixture, seed=41, preset_splits=FIXED_STRATIFIED_SPLIT, output_path=str(out_a)
            )
            m2 = build_deterministic_manifest(
                self.fixture, seed=41, preset_splits=FIXED_STRATIFIED_SPLIT, output_path=str(out_b)
            )

            # Repeated runs produce identical manifests and identical written JSON files
            self.assertEqual(m1, m2)
            self.assertEqual(out_a.read_text(), out_b.read_text())

            written = json.loads(out_a.read_text())
            self.assertEqual(written["splits"]["train"], ["rec-00", "rec-01", "rec-04", "rec-05"])
            self.assertEqual(written["splits"]["validation"], ["rec-02", "rec-06"])
            self.assertEqual(written["splits"]["test"], ["rec-03", "rec-07"])

            # Verify stratified 50/50 class balance in every split
            by_id = {r["record_id"]: r for r in self.fixture}
            for split_name, rids in written["splits"].items():
                labels = [by_id[rid]["label"] for rid in rids]
                self.assertEqual(labels.count(0), labels.count(1), f"Unbalanced split: {split_name}")

    def test_overlapping_record_ids_rejected(self):
        bad_splits = {
            "train": ["rec-00", "rec-01", "rec-04", "rec-05"],
            "validation": ["rec-02", "rec-06", "rec-00"],  # rec-00 overlaps with train
            "test": ["rec-03", "rec-07"],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_split_manifest(self.fixture, bad_splits)
        self.assertIn("Overlapping record_id 'rec-00'", str(ctx.exception))

    def test_overlapping_group_ids_rejected(self):
        # Swap rec-06 (grp-2) and rec-07 (grp-3) so grp-2 and grp-3 leak across validation and test
        leaky_splits = {
            "train": ["rec-00", "rec-01", "rec-04", "rec-05"],
            "validation": ["rec-02", "rec-07"],  # grp-2 and grp-3
            "test": ["rec-03", "rec-06"],        # grp-3 and grp-2
        }
        with self.assertRaises(ValueError) as ctx:
            validate_split_manifest(self.fixture, leaky_splits)
        self.assertIn("Group leakage detected", str(ctx.exception))

    def test_timeseries_splits_are_chronological_and_reject_future_leakage(self):
        ts_records = [
            {"record_id": f"rec-0{i}", "group_id": f"grp-{i}", "x1": i, "x2": 1, "label": i // 4, "timestamp": 100 + i}
            for i in range(8)
        ]
        manifest = build_deterministic_manifest(ts_records, seed=41)
        self.assertTrue(manifest["isolation"]["chronological"])
        self.assertEqual(manifest["splits"]["train"], ["rec-00", "rec-01", "rec-02", "rec-03"])
        self.assertEqual(manifest["splits"]["validation"], ["rec-04", "rec-05"])
        self.assertEqual(manifest["splits"]["test"], ["rec-06", "rec-07"])

        # Swapping a future test record into train must fail chronological validation
        non_chrono_splits = {
            "train": ["rec-00", "rec-01", "rec-02", "rec-07"],
            "validation": ["rec-04", "rec-05"],
            "test": ["rec-06", "rec-03"],
        }
        with self.assertRaises(ValueError) as ctx:
            validate_split_manifest(ts_records, non_chrono_splits, enforce_chronological=True)
        self.assertIn("Chronological", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
