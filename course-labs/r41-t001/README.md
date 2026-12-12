# R41-T001: Schema Validator for Classification Inputs (IPL Matches – EDA + Win Predictor)

> **Important Notice:** All fixture data and test results in this lab are **synthetic pipeline verification** only. They are **not** real observations from the *IPL matches* dataset and must **not** be cited as evidence of real-world or clinical model performance.

## Data Contract
Each input record must be a dictionary containing 5 required fields:
- `record_id` (`str`, non-empty, unique across the batch)
- `group_id` (`str`, non-empty grouping identifier)
- `x1` (`int` or `float`, finite scalar; rejects text, booleans, `NaN`/`Inf`, and lists/tensors)
- `x2` (`int` or `float`, finite scalar; rejects text, booleans, `NaN`/`Inf`, and lists/tensors)
- `label` (`int`, strictly `0` or `1`; rejects booleans, text, floats, and tensors)

### Failure Handling
`validate_records()` inspects every record without silently dropping malformed rows and returns structured error entries containing `record_id`, `field`, and `reason`.

## Synthetic Fixture & Fixed Stratified Split
- **Fixture:** 8 synthetic rows with `x1 = [0, 1, 2, 3, 4, 5, 6, 7]`, `x2 = 1`, and `label = [0, 0, 0, 0, 1, 1, 1, 1]`.
- **Stratified Split (Seed `41`):**
  - `train`: `rec-00`, `rec-01`, `rec-04`, `rec-05` (2 class-0, 2 class-1)
  - `validation`: `rec-02`, `rec-06` (1 class-0, 1 class-1)
  - `test`: `rec-03`, `rec-07` (1 class-0, 1 class-1)

## Limits & Optional Real-Data Extension
- **Limits:** Validates structural types and uniqueness only; does not perform domain-level statistical drift checks or model training.
- **Optional Real-Data Extension:** Any future integration with the real *IPL matches* dataset must separately document its data source URL, licence terms, access requirements, and leak-free match/season split design before training.

## How to Run Checks
```bash
python3 -m unittest discover -s course-labs/r41-t001 -p "test_*.py" -v


