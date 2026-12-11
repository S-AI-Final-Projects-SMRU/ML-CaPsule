# R41-T006: Bounded CPU Regression Smoke Test (Forest Fires – Regression)

> **Important Notice:** All fixture rows and metrics in this lab are **synthetic pipeline verification** only. They come from a deterministic formula fixture (`target = 2*x1 + 1`), **not** the real *Forest Fires* dataset, and must **not** be cited as evidence of real-world or clinical performance.

## Data Contract & Split Design
Each synthetic record follows the schema `(record_id, x1, x2, target)`:
- **Fixture:** 6 synthetic rows (`<= 32` smoke-test cap) with `x1 = [0, 1, 2, 3, 4, 5]`, `x2 = 1`, and `target = 2*x1 + 1 = [1, 3, 5, 7, 9, 11]`.
- **Explicit Split Separation (Seed `41`):**
  - `train`: `r1`, `r2`, `r3`, `r4`
  - `validation`: `r5`
  - `test`: `r6`

## Smoke Model & Resource Bounds
- **Model Label:** `bounded_cpu_linear_gd_smoke_model` (explicitly non-constant 2-parameter linear regression trained via batch gradient descent on CPU).
- **Execution Bounds:** `sample_count = 6` (`<= 32`), `step_count = 10` (`<= 20`), `seed = 41`, zero GPU/network/credential dependencies.
- **Interface Checks:** Verifies finite weights/losses/predictions, exact prediction shapes (`[4]`, `[1]`, `[1]`), and recorded update step counts.

## Limits & Optional Real-Data Extension
- **Limits:** Smoke-tests regression interface mechanics on a 6-row synthetic formula fixture and makes no claim of predictive accuracy on real wildfire data.
- **Optional Real-Data Extension:** Any future extension to the real *Forest Fires* dataset must separately record its UCI/repository source URL, licence terms, access requirements, and spatial/temporal split design before reporting regression metrics.

## How to Run Checks
```bash
python3 -m unittest discover -s course-labs/r41-t006 -p "test_*.py" -v
```
