# R41-T005: Train-Only Numeric Preprocessing (Student Performance – Regression)

> **Important Notice:** All fixture rows and transformed outputs in this lab are **synthetic pipeline verification** only. They come from a deterministic formula fixture (`target = 2*x1 + 1`), **not** the real *UCI Student Performance* dataset, and must **not** be cited as evidence of real-world or clinical performance.

## Data Contract & Split Design
Each synthetic record follows the schema `(record_id, x1, x2, target)` with fixed feature order `("x1", "x2")`:
- **Fixture:** 6 synthetic rows with `x1 = [0, 1, 2, 3, 4, 5]`, `x2 = 1`, and `target = 2*x1 + 1 = [1, 3, 5, 7, 9, 11]`.
- **Explicit Split Separation (Seed `41`):**
  - `train`: `r1`, `r2`, `r3`, `r4` (`x1 in [0, 1, 2, 3]`, `x2 = 1`)
  - `validation`: `r5` (`x1 = 4`, `x2 = 1`)
  - `test`: `r6` (`x1 = 5`, `x2 = 1`)

## Preprocessing Rules & Leakage Prevention
- **Train-Only Fitting:** `TrainOnlyNumericPreprocessor.fit()` computes per-feature imputation means and population standard deviations strictly from `train` rows (`mean(x1) = 1.5`, `std(x1) = sqrt(1.25)`, `mean(x2) = 1.0`, `std(x2) = 0.0`).
- **Frozen Public `transform()` Interface:** `transform()` applies frozen training statistics, preserves feature order `("x1", "x2")` and `float` dtype, maps zero-variance features (`std == 0.0`) safely to `0.0`, and never updates parameters from validation or test inputs.
- **Contamination Rejection:** Any overlap of `record_id`s across `train`, `validation`, and `test` raises a `ValueError`.

## Limits & Optional Real-Data Extension
- **Limits:** Verifies deterministic numeric imputation and scaling on a 6-row formula fixture and does not fit a regression model on real student records.
- **Optional Real-Data Extension:** Any future extension to the real *UCI Student Performance* dataset must separately record its UCI repository source URL, licence terms, access requirements, and leakage-free split design before reporting regression metrics.

## How to Run Checks
```bash
python3 -m unittest discover -s course-labs/r41-t005 -p "test_*.py" -v
```
