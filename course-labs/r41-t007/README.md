# R41-T007: Serializable Classification Configuration (Spotify Tracks – Genre Classification)

> **Important Notice:** All fixture rows and predictions in this lab are **synthetic pipeline verification** only. They are **not** observations from the real *Spotify Tracks* dataset and must **not** be cited as evidence of real-world or clinical model performance.

## Data Contract & Fixed Stratified Split
Each synthetic record follows the schema `(record_id, group_id, x1, x2, label)`:
- **Fixture:** 8 synthetic rows with `x1 = [0, 1, 2, 3, 4, 5, 6, 7]`, `x2 = 1`, and `label = [0, 0, 0, 0, 1, 1, 1, 1]`.
- **Fixed Stratified Split (Seed `41`):**
  - `train`: `rec-00`, `rec-01`, `rec-04`, `rec-05` (`grp-0`, `grp-1`)
  - `validation`: `rec-02`, `rec-06` (`grp-2`)
  - `test`: `rec-03`, `rec-07` (`grp-3`)

## Serializable Configuration Contract
`config_pipeline.py` enforces strict JSON configuration validation:
- **Required Top-Level Keys:** `schema_version` (`"1.0"`), `seed` (`41`), `feature_order` (`["x1", "x2"]`), `splits` (`train`, `validation`, `test`), and `algorithm` (`name`, `decision_feature`, `threshold`, `tie_break`).
- **Strict Rejection Rules:** Unknown top-level or algorithm keys, contradictory `decision_feature` references, overlapping split IDs, and incompatible `feature_order` shapes raise `ValueError`.
- **Deterministic Replay:** Serializing to JSON and reloading reconstructs identical split assignments and predictions across `train`, `validation`, and `test`.

## Limits & Optional Real-Data Extension
- **Limits:** Verifies serializable configuration validation and deterministic CPU replay on an 8-row synthetic fixture; does not model real audio features or multi-genre Spotify tracks.
- **Optional Real-Data Extension:** Any future extension to the real *Spotify Tracks* dataset must separately record its source URL, licence terms, access requirements, and artist/track group-aware split design before reporting classification performance.

## How to Run Checks
```bash
python3 -m unittest discover -s course-labs/r41-t007 -p "test_*.py" -v
```
