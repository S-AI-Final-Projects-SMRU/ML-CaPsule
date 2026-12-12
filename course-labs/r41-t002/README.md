# R41-T002: Deterministic Split Manifest (Parkinson's Voice Features – SVM)

> **Important Notice:** All fixture data and test results in this lab are **synthetic pipeline verification** only. They are **not** real observations from the *Parkinson's voice features* dataset and must **not** be cited as evidence of real-world or clinical model performance.

## Data Contract & Isolation Rules
Each input record follows the schema `(record_id, group_id, x1, x2, label)` (with optional `timestamp` for time-series splits):
- **Record Disjointness:** Every `record_id` is assigned to exactly one split (`train`, `validation`, or `test`).
- **Group / Speaker Isolation:** Every `group_id` is confined to a single split so multiple recordings from the same subject never leak across train and evaluation sets.
- **Chronological Ordering:** When timestamps are present, splits are ordered strictly chronologically (`max(train) <= min(validation)` and `max(validation) <= min(test)`).

## Synthetic Fixture & Fixed Stratified Split
- **Fixture:** 8 synthetic rows with `x1 = [0, 1, 2, 3, 4, 5, 6, 7]`, `x2 = 1`, and `label = [0, 0, 0, 0, 1, 1, 1, 1]`.
- **Fixed Stratified & Group-Isolated Split (Seed `41`):**
  - `train`: `rec-00`, `rec-01`, `rec-04`, `rec-05` (`grp-0`, `grp-1` — 2 class-0, 2 class-1)
  - `validation`: `rec-02`, `rec-06` (`grp-2` — 1 class-0, 1 class-1)
  - `test`: `rec-03`, `rec-07` (`grp-3` — 1 class-0, 1 class-1)

## Limits & Optional Real-Data Extension
- **Limits:** Operates on a bounded 8-row synthetic verification fixture and does not train an SVM classifier.
- **Optional Real-Data Extension:** Any future use of the real *Parkinson's voice features* dataset must separately document its repository/source URL, licence terms, subject-level `group_id` mapping, and access requirements before training.

## How to Run Checks
```bash
python3 -m unittest discover -s course-labs/r41-t002 -p "test_*.py" -v
```
