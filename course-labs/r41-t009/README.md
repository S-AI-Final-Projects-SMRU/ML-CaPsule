# R41-T009: Tabular Interface Robustness (Kaggle House Prices – Feature Engineering)

> **Important Notice:** All fixture rows and predictions in this lab are **synthetic pipeline verification** only. They come from a deterministic formula fixture (`target = 2*x1 + 1`), **not** observations from the real *Kaggle House Prices* dataset, and must **not** be cited as evidence of real-world or clinical performance.

## Data Contract & Split Design
Each synthetic record follows the schema `(record_id, x1, x2, target)`:
- **Fixture:** 6 synthetic rows with `x1 = [0, 1, 2, 3, 4, 5]`, `x2 = 1`, and `target = 2*x1 + 1 = [1, 3, 5, 7, 9, 11]`.
- **Explicit Split Separation (Seed `41`):**
  - `train`: `r1`, `r2`, `r3`, `r4`
  - `validation`: `r5`
  - `test`: `r6`

## Stated Robustness Property & Boundaries
- **Valid Modality Transformation (Record-Order Invariance via ID Alignment):** For independent tabular records identified by stable `record_id`s, permuting input list order leaves ID-aligned engineered features `(x1, x2, x1*x2)` and regression predictions identical (`test` `r6` prediction = `11.0`).
- **Explicit Rejection of Unsupported Inputs:** Missing required fields, unseen non-numeric tokens (e.g., `"UNKNOWN"`), and unexpected extra columns (shape mismatches) raise `ValueError`.
- **Scope Boundary:** This check verifies deterministic ID-aligned permutation invariance and schema validation on a 6-row synthetic fixture; it does **not** claim broad adversarial robustness.

## Limits & Optional Real-Data Extension
- **Limits:** Verifies tabular feature-engineering alignment on a 6-row formula fixture and does not model real residential property attributes.
- **Optional Real-Data Extension:** Any future extension to the real *Kaggle House Prices* dataset must separately record its competition/repository source URL, licence terms, access requirements, and leakage-free split design before reporting regression metrics.

## How to Run Checks
```bash
python3 -m unittest discover -s course-labs/r41-t009 -p "test_*.py" -v
```
