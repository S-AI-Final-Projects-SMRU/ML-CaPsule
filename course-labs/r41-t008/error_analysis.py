"""Moving-average forecast and error-analysis report builder for R41-T008."""

import math
from typing import Any, Dict, List, Optional

ALLOWED_REASON_CATEGORIES = (
    "injected_test_error",
    "lag_underprediction",
    "lag_overprediction",
)


def validate_chronological_splits(
    records: List[Dict[str, Any]], splits: Dict[str, List[str]]
) -> Dict[str, Dict[str, Any]]:
    """Enforce exact chronological order (no shuffling) and disjoint train/validation/test splits."""
    required = ("train", "validation", "test")
    if set(splits.keys()) != set(required):
        raise ValueError(f"Splits must contain exact keys {required}, got {tuple(splits.keys())}")

    by_id: Dict[str, Dict[str, Any]] = {}
    ordered_ids: List[str] = []
    prev_ts: Optional[str] = None

    for row in records:
        rid = row.get("record_id")
        ts = row.get("timestamp")
        val = row.get("value")
        if not rid or not isinstance(rid, str):
            raise ValueError(f"Invalid record_id: {rid!r}")
        if rid in by_id:
            raise ValueError(f"Duplicate record_id: {rid!r}")
        if not ts or not isinstance(ts, str):
            raise ValueError(f"Invalid timestamp for {rid!r}: {ts!r}")
        if prev_ts is not None and ts <= prev_ts:
            raise ValueError(f"Timestamps must be strictly increasing (no shuffling): {ts!r} after {prev_ts!r}")
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            raise ValueError(f"Invalid numeric value for {rid!r}: {val!r}")
        prev_ts = ts
        by_id[rid] = row
        ordered_ids.append(rid)

    combined_split_ids = splits["train"] + splits["validation"] + splits["test"]
    if combined_split_ids != ordered_ids:
        raise ValueError(
            "Chronological order violated or shuffled splits detected: "
            f"expected {ordered_ids}, got {combined_split_ids}"
        )

    for split_name in required:
        if not splits[split_name]:
            raise ValueError(f"Split '{split_name}' must be non-empty")

    return by_id


def trailing_moving_average_forecast(
    records: List[Dict[str, Any]],
    splits: Dict[str, List[str]],
    window: int = 3,
    injected_errors: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """
    Generate causal trailing moving-average predictions for held-out (validation + test) rows.
    Optional `injected_errors` maps record_id -> overridden prediction for deterministic error testing.
    """
    if window < 1:
        raise ValueError(f"Moving-average window must be >= 1, got {window}")

    by_id = validate_chronological_splits(records, splits)
    if len(splits["train"]) < window:
        raise ValueError(f"Training split length {len(splits['train'])} is smaller than window={window}")

    injected = dict(injected_errors or {})
    unknown_injected = set(injected.keys()) - set(by_id.keys())
    if unknown_injected:
        raise ValueError(f"Unknown record_id in injected_errors: {sorted(unknown_injected)}")

    id_to_idx = {row["record_id"]: idx for idx, row in enumerate(records)}
    eval_splits = [("validation", rid) for rid in splits["validation"]] + [
        ("test", rid) for rid in splits["test"]
    ]

    forecasts: List[Dict[str, Any]] = []
    for split_name, rid in eval_splits:
        idx = id_to_idx[rid]
        history_slice = records[idx - window : idx]
        predicted = sum(float(item["value"]) for item in history_slice) / float(window)
        is_injected = False
        if rid in injected:
            predicted = float(injected[rid])
            is_injected = True

        forecasts.append(
            {
                "record_id": rid,
                "split": split_name,
                "timestamp": by_id[rid]["timestamp"],
                "expected_value": float(by_id[rid]["value"]),
                "predicted_value": float(predicted),
                "is_injected": is_injected,
            }
        )

    return forecasts


def classify_error_reason(expected_value: float, predicted_value: float, is_injected: bool) -> str:
    """Assign a deterministic reason category for an erroneous forecast row."""
    if is_injected:
        return "injected_test_error"
    if predicted_value < expected_value:
        return "lag_underprediction"
    return "lag_overprediction"


def build_error_analysis_report(
    forecasts: List[Dict[str, Any]], tolerance: float = 1e-9
) -> Dict[str, Any]:
    """
    Build an error-analysis report containing only predictions whose absolute error exceeds `tolerance`.
    Correct predictions are excluded; aggregate error counts match the detailed error rows.
    """
    if tolerance < 0.0 or not math.isfinite(tolerance):
        raise ValueError(f"Invalid tolerance: {tolerance!r}")

    error_rows: List[Dict[str, Any]] = []
    counts_by_category: Dict[str, int] = {cat: 0 for cat in ALLOWED_REASON_CATEGORIES}

    for item in forecasts:
        expected = float(item["expected_value"])
        predicted = float(item["predicted_value"])
        abs_error = abs(predicted - expected)
        if abs_error <= tolerance:
            # Correct prediction: intentionally excluded from the error report
            continue

        reason = classify_error_reason(expected, predicted, bool(item.get("is_injected", False)))
        counts_by_category[reason] = counts_by_category.get(reason, 0) + 1
        error_rows.append(
            {
                "record_id": item["record_id"],
                "split": item["split"],
                "expected_value": expected,
                "predicted_value": predicted,
                "signed_error": predicted - expected,
                "abs_error": abs_error,
                "reason_category": reason,
            }
        )

    total_errors = len(error_rows)
    if sum(counts_by_category.values()) != total_errors:
        raise AssertionError("Aggregate category counts do not match detailed error rows")

    return {
        "evaluated_count": len(forecasts),
        "correct_count": len(forecasts) - total_errors,
        "total_error_count": total_errors,
        "counts_by_category": counts_by_category,
        "error_rows": error_rows,
    }


def run_error_analysis_pipeline(
    records: List[Dict[str, Any]],
    splits: Dict[str, List[str]],
    window: int = 3,
    tolerance: float = 1e-9,
    injected_errors: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Run causal moving-average forecast and return both full forecasts and error-analysis report."""
    forecasts = trailing_moving_average_forecast(
        records=records, splits=splits, window=window, injected_errors=injected_errors
    )
    report = build_error_analysis_report(forecasts=forecasts, tolerance=tolerance)
    return {
        "window": window,
        "tolerance": tolerance,
        "forecasts": forecasts,
        "report": report,
    }
