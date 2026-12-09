"""Leakage-free numeric imputer and standard scaler fit strictly on training rows (R41-T005)."""

import math
from typing import Any, Dict, List, Sequence, Tuple

FEATURE_ORDER: Tuple[str, str] = ("x1", "x2")


def validate_no_contamination(
    records: List[Dict[str, Any]], splits: Dict[str, List[str]]
) -> Dict[str, Dict[str, Any]]:
    """Reject unknown, empty, duplicate, or cross-split contaminated record_ids."""
    required = ("train", "validation", "test")
    if set(splits.keys()) != set(required):
        raise ValueError(f"Splits must have exact keys {required}, got {tuple(splits.keys())}")

    by_id: Dict[str, Dict[str, Any]] = {}
    for row in records:
        rid = row.get("record_id")
        if not rid or not isinstance(rid, str):
            raise ValueError(f"Invalid record_id: {rid!r}")
        if rid in by_id:
            raise ValueError(f"Duplicate record_id in dataset: {rid!r}")
        by_id[rid] = row

    seen = set()
    for split_name in required:
        if not splits[split_name]:
            raise ValueError(f"Split '{split_name}' must be non-empty")
        for rid in splits[split_name]:
            if rid not in by_id:
                raise ValueError(f"Unknown record_id '{rid}' in split '{split_name}'")
            if rid in seen:
                raise ValueError(f"Contamination detected: record_id '{rid}' appears in multiple splits")
            seen.add(rid)

    return by_id


class TrainOnlyNumericPreprocessor:
    """
    Fits missing-value means and standard-scaling parameters on training rows only.
    The public transform() interface never mutates fitted parameters.
    """

    def __init__(self, feature_names: Sequence[str] = FEATURE_ORDER) -> None:
        self.feature_names: Tuple[str, ...] = tuple(feature_names)
        self._means: Dict[str, float] = {}
        self._stds: Dict[str, float] = {}
        self._is_fitted: bool = False

    @property
    def fitted_params(self) -> Dict[str, Dict[str, float]]:
        if not self._is_fitted:
            raise RuntimeError("Preprocessor has not been fitted yet")
        return {
            "means": dict(self._means),
            "stds": dict(self._stds),
        }

    def fit(self, train_rows: List[Dict[str, Any]]) -> "TrainOnlyNumericPreprocessor":
        if not train_rows:
            raise ValueError("Cannot fit preprocessor on empty training rows")

        means: Dict[str, float] = {}
        stds: Dict[str, float] = {}

        for feat in self.feature_names:
            observed: List[float] = []
            for row in train_rows:
                val = row.get(feat)
                if val is None or (isinstance(val, float) and math.isnan(val)):
                    continue
                if isinstance(val, bool) or not isinstance(val, (int, float)):
                    raise ValueError(f"Non-numeric value {val!r} for feature '{feat}'")
                observed.append(float(val))

            if not observed:
                raise ValueError(f"Feature '{feat}' has no non-missing values in training split")

            mean_val = sum(observed) / len(observed)
            var_val = sum((v - mean_val) ** 2 for v in observed) / len(observed)
            std_val = math.sqrt(var_val)
            means[feat] = float(mean_val)
            stds[feat] = float(std_val)

        self._means = means
        self._stds = stds
        self._is_fitted = True
        return self

    def transform(self, rows: List[Dict[str, Any]]) -> List[List[float]]:
        """Transform rows using frozen training parameters; preserves numeric float dtype and feature order."""
        if not self._is_fitted:
            raise RuntimeError("Must call fit() on training rows before transform()")

        matrix: List[List[float]] = []
        for row in rows:
            out_row: List[float] = []
            for feat in self.feature_names:
                raw = row.get(feat)
                if raw is None or (isinstance(raw, float) and math.isnan(raw)):
                    val = self._means[feat]
                else:
                    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                        raise ValueError(f"Non-numeric value {raw!r} for feature '{feat}'")
                    val = float(raw)

                std = self._stds[feat]
                scaled = 0.0 if std == 0.0 else (val - self._means[feat]) / std
                out_row.append(float(scaled))
            matrix.append(out_row)

        return matrix


def run_preprocessing_pipeline(
    records: List[Dict[str, Any]], splits: Dict[str, List[str]]
) -> Dict[str, Any]:
    """Validate clean split isolation, fit on train only, and transform train/validation/test."""
    by_id = validate_no_contamination(records, splits)
    train_rows = [by_id[rid] for rid in splits["train"]]
    val_rows = [by_id[rid] for rid in splits["validation"]]
    test_rows = [by_id[rid] for rid in splits["test"]]

    prep = TrainOnlyNumericPreprocessor(FEATURE_ORDER).fit(train_rows)
    return {
        "feature_order": list(prep.feature_names),
        "fitted_params": prep.fitted_params,
        "train_X": prep.transform(train_rows),
        "validation_X": prep.transform(val_rows),
        "test_X": prep.transform(test_rows),
    }
