"""Unit tests for R41-T007 serializable configuration and deterministic replay."""

import copy
import json
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config_pipeline import (
    build_default_config,
    deserialize_config,
    run_configured_pipeline,
    serialize_config,
)
from fixture import DATASET_NOTICE, FIXED_STRATIFIED_SPLIT, SYNTHETIC_FIXTURE


class TestSerializableClassificationConfig(unittest.TestCase):
    def setUp(self):
        random.seed(41)
        self.fixture = copy.deepcopy(SYNTHETIC_FIXTURE)
        self.config = build_default_config()

    def test_literal_fixture_and_reloaded_config_reconstructs_splits_and_predictions(self):
        self.assertIn("SYNTHETIC PIPELINE VERIFICATION ONLY", DATASET_NOTICE)
        self.assertEqual([r["x1"] for r in self.fixture], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(r["x2"] == 1 for r in self.fixture))
        self.assertEqual([r["label"] for r in self.fixture], [0, 0, 0, 0, 1, 1, 1, 1])
        self.assertEqual(self.config["splits"], FIXED_STRATIFIED_SPLIT)

        original_run = run_configured_pipeline(self.config, self.fixture)

        # Serialize to JSON string and reload from scratch
        raw_json = serialize_config(self.config)
        reloaded_cfg = deserialize_config(raw_json, self.fixture)
        reloaded_run = run_configured_pipeline(reloaded_cfg, self.fixture)

        self.assertEqual(original_run, reloaded_run)
        self.assertEqual(reloaded_run["splits"]["train"]["record_ids"], ["rec-00", "rec-01", "rec-04", "rec-05"])
        self.assertEqual(reloaded_run["splits"]["validation"]["record_ids"], ["rec-02", "rec-06"])
        self.assertEqual(reloaded_run["splits"]["test"]["record_ids"], ["rec-03", "rec-07"])
        self.assertEqual(reloaded_run["splits"]["test"]["y_pred"], [0, 1])
        self.assertEqual(reloaded_run["splits"]["test"]["accuracy"], 1.0)

    def test_rejects_unknown_fields_contradictory_settings_and_incompatible_shapes(self):
        # 1. Unknown top-level field
        bad_unknown = copy.deepcopy(self.config)
        bad_unknown["unexpected_flag"] = True
        with self.assertRaises(ValueError) as ctx1:
            deserialize_config(json.dumps(bad_unknown), self.fixture)
        self.assertIn("Unknown configuration fields", str(ctx1.exception))

        # 2. Unknown algorithm field
        bad_algo_field = copy.deepcopy(self.config)
        bad_algo_field["algorithm"]["learning_rate"] = 0.01
        with self.assertRaises(ValueError) as ctx2:
            deserialize_config(json.dumps(bad_algo_field), self.fixture)
        self.assertIn("Unknown algorithm fields", str(ctx2.exception))

        # 3. Contradictory decision_feature not in feature_order
        bad_contradiction = copy.deepcopy(self.config)
        bad_contradiction["algorithm"]["decision_feature"] = "x99"
        with self.assertRaises(ValueError) as ctx3:
            deserialize_config(json.dumps(bad_contradiction), self.fixture)
        self.assertIn("Contradictory algorithm setting", str(ctx3.exception))

        # 4. Contradictory overlapping split IDs
        bad_overlap = copy.deepcopy(self.config)
        bad_overlap["splits"]["test"] = ["rec-03", "rec-00"]
        with self.assertRaises(ValueError) as ctx4:
            deserialize_config(json.dumps(bad_overlap), self.fixture)
        self.assertIn("Contradictory split assignment", str(ctx4.exception))

        # 5. Incompatible input feature_order shape (1 feature instead of 2)
        bad_shape = copy.deepcopy(self.config)
        bad_shape["feature_order"] = ["x1"]
        with self.assertRaises(ValueError) as ctx5:
            deserialize_config(json.dumps(bad_shape), self.fixture)
        self.assertIn("Incompatible feature_order shape", str(ctx5.exception))


if __name__ == "__main__":
    unittest.main()
