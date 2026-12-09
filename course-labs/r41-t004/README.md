# R41-T004: Evaluation Metric Verification (Pokemon Stats – Legendary Classifier)

> **Important Notice:** All fixture rows and metric outputs in this lab are **synthetic pipeline verification** only. They are **not** observations from the real *Pokemon stats* dataset and must **not** be cited as evidence of real-world or clinical model performance.

## Data Contract & Fixed Stratified Split
Each synthetic record follows the schema `(record_id, group_id, x1, x2, label)`:
- **Fixture:** 8 synthetic rows with `x1 = [0, 1, 2, 3, 4, 5, 6, 7]`, `x2 = 1`, and `label = [0, 0, 0, 0, 1, 1, 1, 1]`.
- **Fixed Stratified Split (Seed `41`):**
  - `train`: `rec-00`, `rec-01`, `rec-04`, `rec-05` (`grp-0`, `grp-1` — 2 class-0, 2 class-1)
  - `validation`: `rec-02`, `rec-06` (`grp-2` — 1 class-0, 1 class-1)
  - `test`: `rec-03`, `rec-07` (`grp-3` — 1 class-0, 1 class-1)

## Explicit Metric Definitions (Averaging & Zero-Denominator Rules)
- **Canonical Check:** For `truth = [1, 1, 0, 0]` and `prediction = [1, 0, 1, 0]`, `TP = 1, FP = 1, FN = 1, TN = 1`, yielding `precision = 0.5`, `recall = 0.5`, `f1 = 0.5`, and `accuracy = 0.5`.
- **Averaging Modes:**
  - `binary` (default, `pos_label = 1`): Computes precision `TP / (TP + FP)` and recall `TP / (TP + FN)` directly on the positive class (`1`).
  - `macro`: Unweighted arithmetic mean across classes `0` and `1`.
  - `weighted`: Support-weighted mean across classes `0` and `1`.
- **Zero-Denominator Policy (`zero_division`):**
  - When `TP + FP == 0` (no positive predictions) or `TP + FN == 0` (no positive ground truths), `zero_division = 0.0` (default) deterministically returns `0.0`; setting `zero_division = "raise"` raises a `ValueError`.

## Limits & Optional Real-Data Extension
- **Limits:** Verifies binary classification metric calculations on bounded synthetic arrays and does not train a classifier on real Pokemon attributes.
- **Optional Real-Data Extension:** Any future extension using the real *Pokemon stats* dataset must separately record its source URL, licence terms, access requirements, and leakage-free split design before reporting model metrics.

## How to Run Checks
```bash
python3 -m unittest discover -s course-labs/r41-t004 -p "test_*.py" -v
```
