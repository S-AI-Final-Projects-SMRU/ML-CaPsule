# R41-T003: Majority-Class Baseline (SMS Spam Collection – Naive Bayes)

> **Important Notice:** All fixture records and metrics in this lab are **synthetic pipeline verification** only. They are **not** observations from the real *SMS Spam Collection* corpus and must **not** be cited as evidence of real-world or clinical model performance.

## Data Contract
Each record follows the schema `(record_id, text, label)`:
- `record_id` (`str`, unique identifier `t1`..`t6`)
- `text` (`str`, fictional short text input)
- `label` (`int`, binary target `0` or `1`)

## Baseline & Split Design
- **Model:** `MajorityClassBaseline` computes class counts strictly on the `train` split and predicts the most frequent training class (`1`) for all held-out records without inspecting validation or test labels.
- **Explicit Split Separation (Seed `41`):**
  - `train`: `t1` (`1`), `t2` (`1`), `t3` (`0`) $\rightarrow$ majority label `1` (`{0: 1, 1: 2}`)
  - `validation`: `t4` (`0`) $\rightarrow$ predicted `[1]`, accuracy `0.0`
  - `test`: `t5` (`1`), `t6` (`0`) $\rightarrow$ predicted `[1, 1]`, accuracy `0.5`

## Limits & Optional Real-Data Extension
- **Limits:** A majority-class baseline ignores text tokens entirely and serves only as a sanity-check lower bound on a 6-row synthetic fixture.
- **Optional Real-Data Extension:** Any future extension to the real *SMS Spam Collection* dataset must separately document its UCI/repository source URL, licence terms, access requirements, and deduplicated/stratified split design before reporting model metrics.

## How to Run Checks
```bash
python3 -m unittest discover -s course-labs/r41-t003 -p "test_*.py" -v

