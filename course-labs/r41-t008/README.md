# R41-T008: Moving-Average Forecast Error Analysis (Air Passengers – Forecast)

> **Important Notice:** All fixture rows and forecast errors in this lab are **synthetic pipeline verification** only. They are **not** observations from the real *Air Passengers* dataset and must **not** be cited as evidence of real-world or clinical performance.

## Data Contract & Chronological Split Design
Each synthetic record follows the schema `(record_id, timestamp, value)`:
- **Fixture:** 10 consecutive daily observations (`d1..d10`) with `value = [10, 12, 11, 13, 15, 14, 16, 18, 17, 19]`.
- **Chronological Split (No Shuffling, Seed `41`):**
  - `train`: `d1..d6` (`[10, 12, 11, 13, 15, 14]`)
  - `validation`: `d7..d8` (`[16, 18]`)
  - `test`: `d9..d10` (`[17, 19]`)

## Forecast & Error-Analysis Report Rules
- **Causal Moving Average (`window = 3`):** Each held-out point (`d7..d10`) is predicted strictly from its immediately preceding 3 actual observations.
- **Deliberate Error Injection:** Prediction for `d10` (`expected = 19.0`) is overridden to `99.0` (`reason_category = "injected_test_error"`) so the error-reporting pipeline is deterministically testable.
- **Report Filtering & Aggregation:** Correct predictions (`|predicted - expected| <= 1e-9`) are excluded from `error_rows`; every erroneous row records `record_id`, `expected_value`, `predicted_value`, and `reason_category`, and `counts_by_category` sums exactly to `total_error_count`.

## Limits & Optional Real-Data Extension
- **Limits:** Verifies causal moving-average error reporting on a 10-point synthetic series and does not model multi-year monthly airline seasonality.
- **Optional Real-Data Extension:** Any future extension to the real *Air Passengers* dataset must separately record its source URL, licence terms, access requirements, and rolling-origin temporal split design before reporting forecast accuracy.

## How to Run Checks
```bash
python3 -m unittest discover -s course-labs/r41-t008 -p "test_*.py" -v
```
