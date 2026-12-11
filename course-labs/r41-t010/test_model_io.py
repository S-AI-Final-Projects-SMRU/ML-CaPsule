"""Unit tests for R41-T010 JSON-only save/reload and schema-validated inference."""

import copy
import json
import pickle
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixture import DATASET_NOTICE, FIXED_STRATIFIED_SPLIT, SYNTHETIC_FIXTURE
from model_io import SafeJsonBinaryClassifier, run_save_reload_verification


class TestSafeJsonModelSerializationAndInference(unittest.TestCase):
    def setUp(self):
        random.seed(41)
        self.fixture = copy.deepcopy(SYNTHETIC_FIXTURE)

    def test_literal_fixture_and_before_after_reload_predictions_agree(self):
        self.assertIn("SYNTHETIC PIPELINE VERIFICATION ONLY", DATASET_NOTICE)
        self.assertEqual([r["x1"] for r in self.fixture], [0, 1, 2, 3, 4, 5, 6, 7])
        self.assertTrue(all(r["x2"] == 1 for r in self.fixture))
        self.assertEqual([r["label"] for r in self.fixture], [0, 0, 0, 0, 1, 1, 1, 1])

        with tempfile.TemporaryDirectory() as tmpdir:
            artifact_file = Path(tmpdir) / "stroke_smoke_model.json"
            res = run_save_reload_verification(
                self.fixture, FIXED_STRATIFIED_SPLIT, artifact_path=artifact_file, seed=41
            )

            self.assertLessEqual(res["max_probability_diff"], 1e-12)
            self.assertEqual(res["before_validation"], res["after_validation"])
            self.assertEqual(res["before_test"], res["after_test"])
            self.assertEqual([r["predicted_label"] for r in res["after_test"]], [0, 1])

    def test_rejects_schema_version_mismatch_untrusted_pickle_and_bad_inference_schema(self):
        by_id = {r["record_id"]: r for r in self.fixture}
        train_rows = [by_id[rid] for rid in FIXED_STRATIFIED_SPLIT["train"]]
        clf = SafeJsonBinaryClassifier.train(train_rows, seed=41)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)

            # 1. Schema version mismatch in saved artifact
            bad_version_path = tmp_path / "bad_version.json"
            payload = clf.to_dict()
            payload["schema_version"] = "9.9"
            bad_version_path.write_text(json.dumps(payload))
            with self.assertRaises(ValueError) as ctx1:
                SafeJsonBinaryClassifier.load_json(bad_version_path)
            self.assertIn("Schema version mismatch", str(ctx1.exception))

            # 2. Untrusted pickle artifact must be rejected and never loaded
            pkl_path = tmp_path / "untrusted.pkl"
            pkl_path.write_bytes(pickle.dumps(payload))
            with self.assertRaises(ValueError) as ctx2:
                SafeJsonBinaryClassifier.load_json(pkl_path)
            self.assertIn("pickle", str(ctx2.exception).lower())

            # 3. Inference input missing required field ('x2' omitted)
            valid_json = clf.save_json(tmp_path / "valid.json")
            reloaded = SafeJsonBinaryClassifier.load_json(valid_json)
            with self.assertRaises(ValueError) as ctx3:
                reloaded.predict_records([{"record_id": "rec-03", "group_id": "grp-3", "x1": 3}])
            self.assertIn("Missing required inference field", str(ctx3.exception))

            # 4. Inference input with non-numeric feature value
            with self.assertRaises(ValueError) as ctx4:
                reloaded.predict_records(
                    [{"record_id": "rec-03", "group_id": "grp-3", "x1": "bad", "x2": 1}]
                )
            self.assertIn("Invalid numeric feature", str(ctx4.exception))


if __name__ == "__main__":
    unittest.main()
