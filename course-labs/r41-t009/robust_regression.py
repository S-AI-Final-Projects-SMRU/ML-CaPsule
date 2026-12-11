"""ID-aligned tabular feature engineering and deterministic regression robustness check for R41-T009."""

import math
import random
from typing import Any, Dict, List, Tuple

REQUIRED_RECORD_KEYS = {"record_id", "x1", "x2", "target"}
ENGINEERED_FEATURE_NAMES: Tuple[str, str, str] = ("x1", "x2", "x1_x2_interaction")


def validate_and_align_records(
    records: List[Dict[str, Any]], splits: Dict[str, List[str]]
) -> Dict[str, Dict[str, Any]]:
    """
    Validate schema, types, and split isolation, returning records indexed by stable record_id.
    Rejects missing fields, extra shape-mismatched fields, non-numeric tokens, and split overlaps.
    """
    if not isinstance(records, list) or not records:
        raise ValueError("Records must be a non-empty list")

    required_splits = ("train", "validation", "test")
    if set(splits.keys()) != set(required_splits):
        raise ValueError(f"Splits must have exact keys {required_splits}, got {tuple(splits.keys())}")

    by_id: Dict[str, Dict[str, Any]] = {}
    for row in records:
        if not isinstance(row, dict):
            raise ValueError("Each record must be a dictionary")

        missing = REQUIRED_RECORD_KEYS - set(row.keys())
        if missing:
            raise ValueError(f"Missing required field(s) {sorted(missing)} in record {row!r}")

        extra = set(row.keys()) - REQUIRED_RECORD_KEYS
        if extra:
            raise ValueError(f"Shape mismatch: unexpected field(s) {sorted(extra)} in record {row!r}")

        rid = row["record_id"]
        if not rid or not isinstance(rid, str):
            raise ValueError(f"Invalid record_id: {rid!r}")
        if rid in by_id:
            raise ValueError(f"Duplicate record_id: {rid!r}")

        for num_field in ("x1", "x2", "target"):
            val = row[num_field]
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(
                    f"Unsupported non-numeric or non-finite value {val!r} for '{num_field}' in {rid!r}"
                )

        by_id[rid] = row

    seen = set()
    for split_name in required_splits:
        if not splits[split_name]:
            raise ValueError(f"Split '{split_name}' must be non-empty")
        for rid in splits[split_name]:
            if rid not in by_id:
                raise ValueError(f"Unknown record_id '{rid}' in split '{split_name}'")
            if rid in seen:
                raise ValueError(f"Overlapping record_id '{rid}' across splits")
            seen.add(rid)

    return by_id


def engineer_row_features(row: Dict[str, Any]) -> List[float]:
    """Compute deterministic tabular features (x1, x2, x1*x2) for a single validated record."""
    x1 = float(row["x1"])
    x2 = float(row["x2"])
    return [x1, x2, x1 * x2]


class DeterministicTabularRegressor:
    """
    Exact closed-form linear regressor on engineered features (x1, x2, x1*x2) fit on train IDs only.
    Because records are aligned by canonical split record_ids, predictions are invariant to
    input list permutation.
    """

    def __init__(self, seed: int = 41) -> None:
        self.seed = seed
        self.w_x1: float = 0.0
        self.w_bias_x2: float = 0.0
        self._is_fitted: bool = False

    def fit(self, train_rows: List[Dict[str, Any]]) -> "DeterministicTabularRegressor":
        if len(train_rows) < 2:
            raise ValueError("Need at least 2 training rows to fit slope and intercept")

        rng = random.Random(self.seed)
        _ = rng.random()  # deterministic seed initialization

        feats = [engineer_row_features(r) for r in train_rows]
        ys = [float(r["target"]) for r in train_rows]

        xs = [f[0] for f in feats]
        mean_x = sum(xs) / len(xs)
        mean_y = sum(ys) / len(ys)
        denom = sum((x - mean_x) ** 2 for x in xs)
        if denom == 0.0:
            raise ValueError("Zero variance in x1 across training rows")

        self.w_x1 = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / denom
        self.w_bias_x2 = mean_y - self.w_x1 * mean_x
        self._is_fitted = True
        return self

    def predict_rows(self, rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not self._is_fitted:
            raise RuntimeError("Model must be fit before calling predict_rows()")

        outputs: List[Dict[str, Any]] = []
        for row in rows:
            f = engineer_row_features(row)
            # f[1] is x2 (=1), f[2] is interaction x1*x2
            pred = self.w_x1 * f[0] + self.w_bias_x2 * f[1] + 0.0 * f[2]
            outputs.append(
                {
                    "record_id": row["record_id"],
                    "features": f,
                    "prediction": float(pred),
                    "target": float(row["target"]),
                }
            )
        return outputs


def run_robustness_pipeline(
    records: List[Dict[str, Any]], splits: Dict[str, List[str]], seed: int = 41
) -> Dict[str, Any]:
    """
    Align records by stable record_id, fit strictly on training IDs, and return
    ID-aligned engineered features and predictions for train, validation, and test.
    """
    by_id = validate_and_align_records(records, splits)
    train_rows = [by_id[rid] for rid in splits["train"]]
    val_rows = [by_id[rid] for rid in splits["validation"]]
    test_rows = [by_id[rid] for rid in splits["test"]]

    model = DeterministicTabularRegressor(seed=seed).fit(train_rows)
    return {
        "seed": seed,
        "feature_names": list(ENGINEERED_FEATURE_NAMES),
        "weights": {"w_x1": model.w_x1, "w_bias_x2": model.w_bias_x2},
        "train": model.predict_rows(train_rows),
        "validation": model.predict_rows(val_rows),
        "test": model.predict_rows(test_rows),
    }
