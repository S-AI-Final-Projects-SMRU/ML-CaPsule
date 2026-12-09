"""Binary classification evaluation metrics with explicit averaging & zero-division rules (R41-T004)."""

from typing import Any, Dict, List, Union


def validate_splits(records: List[Dict[str, Any]], splits: Dict[str, List[str]]) -> Dict[str, Dict[str, Any]]:
    """Verify train/validation/test splits are known, non-empty, and strictly disjoint."""
    required = ("train", "validation", "test")
    if set(splits.keys()) != set(required):
        raise ValueError(f"Splits must contain exact keys {required}, got {tuple(splits.keys())}")

    by_id = {row["record_id"]: row for row in records}
    if len(by_id) != len(records):
        raise ValueError("Duplicate record_id detected in records")

    seen = set()
    for split_name in required:
        if not splits[split_name]:
            raise ValueError(f"Split '{split_name}' cannot be empty")
        for rid in splits[split_name]:
            if rid not in by_id:
                raise ValueError(f"Unknown record_id '{rid}' in split '{split_name}'")
            if rid in seen:
                raise ValueError(f"Overlapping record_id '{rid}' across splits")
            seen.add(rid)
    return by_id


def _safe_divide(numerator: float, denominator: float, zero_division: Union[float, str], context: str) -> float:
    if denominator == 0:
        if zero_division == "raise":
            raise ValueError(f"Zero denominator encountered when computing {context}")
        if isinstance(zero_division, (int, float)) and not isinstance(zero_division, bool):
            return float(zero_division)
        raise ValueError(f"Invalid zero_division policy: {zero_division!r}")
    return numerator / denominator


def compute_classification_metrics(
    y_true: List[int],
    y_pred: List[int],
    average: str = "binary",
    pos_label: int = 1,
    zero_division: Union[float, str] = 0.0,
) -> Dict[str, Any]:
    """
    Compute precision, recall, F1, and accuracy with explicit averaging and zero-denominator rules.

    Supported averaging modes:
    - 'binary': evaluates positive class `pos_label` (default 1).
    - 'macro': unweighted mean across classes {0, 1}.
    - 'weighted': support-weighted mean across classes {0, 1}.
    """
    if not y_true or len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must be non-empty lists of equal length")
    if average not in ("binary", "macro", "weighted"):
        raise ValueError(f"Unsupported average mode {average!r}; expected 'binary', 'macro', or 'weighted'")
    if pos_label not in (0, 1):
        raise ValueError(f"pos_label must be 0 or 1, got {pos_label!r}")

    for idx, (yt, yp) in enumerate(zip(y_true, y_pred)):
        if isinstance(yt, bool) or yt not in (0, 1) or isinstance(yp, bool) or yp not in (0, 1):
            raise ValueError(f"Labels must be binary integers 0 or 1; invalid pair at index {idx}: ({yt!r}, {yp!r})")

    per_class: Dict[int, Dict[str, float]] = {}
    for cls in (0, 1):
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp != cls)

        prec = _safe_divide(tp, tp + fp, zero_division, f"precision (class={cls})")
        rec = _safe_divide(tp, tp + fn, zero_division, f"recall (class={cls})")
        f1 = _safe_divide(2.0 * prec * rec, prec + rec, zero_division, f"f1 (class={cls})")

        per_class[cls] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "support": tp + fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }

    accuracy = sum(int(yt == yp) for yt, yp in zip(y_true, y_pred)) / len(y_true)

    if average == "binary":
        precision = per_class[pos_label]["precision"]
        recall = per_class[pos_label]["recall"]
        f1 = per_class[pos_label]["f1"]
    elif average == "macro":
        precision = 0.5 * (per_class[0]["precision"] + per_class[1]["precision"])
        recall = 0.5 * (per_class[0]["recall"] + per_class[1]["recall"])
        f1 = 0.5 * (per_class[0]["f1"] + per_class[1]["f1"])
    else:  # weighted
        total = len(y_true)
        precision = sum(per_class[c]["precision"] * per_class[c]["support"] for c in (0, 1)) / total
        recall = sum(per_class[c]["recall"] * per_class[c]["support"] for c in (0, 1)) / total
        f1 = sum(per_class[c]["f1"] * per_class[c]["support"] for c in (0, 1)) / total

    return {
        "average": average,
        "pos_label": pos_label,
        "zero_division": zero_division,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "confusion_pos_label": {
            "tp": per_class[pos_label]["tp"],
            "fp": per_class[pos_label]["fp"],
            "fn": per_class[pos_label]["fn"],
            "tn": per_class[pos_label]["tn"],
        },
    }


def cross_check_metrics(
    y_true: List[int],
    y_pred: List[int],
    average: str = "binary",
    pos_label: int = 1,
    zero_division: Union[float, str] = 0.0,
) -> Dict[str, Any]:
    """Independently cross-check primary metrics against a second reference calculation."""
    primary = compute_classification_metrics(
        y_true, y_pred, average=average, pos_label=pos_label, zero_division=zero_division
    )
    # Independent matrix-based cross-check for binary positive class
    tp = sum(1 for t, p in zip(y_true, y_pred) if t == pos_label and p == pos_label)
    pred_pos = sum(1 for p in y_pred if p == pos_label)
    actual_pos = sum(1 for t in y_true if t == pos_label)

    ref_precision = 0.0 if pred_pos == 0 else tp / pred_pos
    ref_recall = 0.0 if actual_pos == 0 else tp / actual_pos

    if average == "binary" and zero_division != "raise":
        assert abs(primary["precision"] - ref_precision) < 1e-12
        assert abs(primary["recall"] - ref_recall) < 1e-12

    return primary
