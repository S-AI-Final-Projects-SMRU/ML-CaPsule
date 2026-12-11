# R41-T010: Safe JSON Model Serialization & Inference (Stroke Prediction – Class Imbalance)

> **Important Notice:** All fixture rows, model weights, and predictions in this lab are **synthetic pipeline verification** only. They are **not** observations from the real *Stroke Prediction* dataset and must **not** be cited as evidence of real-world or clinical performance.

## Data Contract & Fixed Stratified Split
Each synthetic record follows the schema `(record_id, group_id, x1, x2, label)`:
- **Fixture:** 8 synthetic rows with `x1 = [0, 1, 2, 3, 4, 5, 6, 7]`, `x2 = 1`, and `label = [0, 0, 0, 0, 1, 1, 1, 1]`.
- **Fixed Stratified Split (Seed `41`):**
  - `train`: `rec-00`, `rec-01`, `rec-04`, `rec-05` (`grp-0`, `grp-1`)
  - `validation`: `rec-02`, `rec-06` (`grp-2`)
  - `test`: `rec-03`, `rec-07` (`grp-3`)

## Safe Serialization & Standalone Inference Contract
- **JSON-Only Artifact (`no pickle`):** `SafeJsonBinaryClassifier` saves `schema_version` (`"1.0"`), `artifact_format` (`"json-only-no-pickle"`), `seed`, `feature_order`, `weights`, `bias`, and `threshold` to UTF-8 JSON. Pickle files (`.pkl`/`.pickle`) or non-JSON payloads are strictly rejected.
- **Standalone Inference:** `reloaded.predict_records(...)` requires zero training data, target labels, credentials, or network access, validates `record_id`, `group_id`, `x1`, and `x2` schemas, and reproduces pre-save probabilities within `1e-12` tolerance.

## Limits & Optional Real-Data Extension
- **Limits:** Verifies deterministic JSON model persistence and schema-checked CPU inference on an 8-row synthetic fixture; does not evaluate clinical sensitivity/specificity on real patient records.
- **Optional Real-Data Extension:** Any future extension to the real *Stroke Prediction* dataset must separately record its source URL, licence terms, ethics/access governance, and patient-level stratified split design before reporting clinical metrics.

## How to Run Checks
```bash
python3 -m unittest discover -s course-labs/r41-t010 -p "test_*.py" -v
```
