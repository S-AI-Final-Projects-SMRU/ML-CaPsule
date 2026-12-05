"""Schema validator for classification input records (R41-T001)."""

import math
from typing import Any, Dict, List

REQUIRED_FIELDS = ("record_id", "group_id", "x1", "x2", "label")


def _is_valid_number(value: Any) -> bool:
    """Return True only for finite real numbers (reject bools, text, lists/tensors, NaN/Inf)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def validate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Validate classification records without silently dropping any row.

    Returns a summary dict containing:
      - valid: bool (True only when errors list is empty)
      - total_records: int
      - errors: list of {"record_id": str, "field": str, "reason": str}
    """
    errors: List[Dict[str, str]] = []
    seen_record_ids = set()

    for idx, row in enumerate(records):
        if not isinstance(row, dict):
            errors.append({
                "record_id": f"<row-{idx}>",
                "field": "<row>",
                "reason": f"Expected dict record, got {type(row).__name__}",
            })
            continue

        raw_id = row.get("record_id")
        display_id = (
            raw_id.strip()
            if isinstance(raw_id, str) and raw_id.strip()
            else f"<missing-id-row-{idx}>"
        )

        # 1. Validate record_id (must be non-empty string and unique)
        if "record_id" not in row or raw_id is None:
            errors.append({
                "record_id": display_id,
                "field": "record_id",
                "reason": "Missing required record_id",
            })
        elif not isinstance(raw_id, str) or not raw_id.strip():
            errors.append({
                "record_id": display_id,
                "field": "record_id",
                "reason": f"Malformed record_id: expected non-empty string, got {type(raw_id).__name__}",
            })
        else:
            if raw_id in seen_record_ids:
                errors.append({
                    "record_id": raw_id,
                    "field": "record_id",
                    "reason": f"Duplicate record_id '{raw_id}'",
                })
            seen_record_ids.add(raw_id)

        # 2. Validate group_id (must be non-empty string)
        group_id = row.get("group_id")
        if "group_id" not in row or group_id is None:
            errors.append({
                "record_id": display_id,
                "field": "group_id",
                "reason": "Missing required group_id",
            })
        elif not isinstance(group_id, str) or not group_id.strip():
            errors.append({
                "record_id": display_id,
                "field": "group_id",
                "reason": f"Malformed group_id: expected non-empty string, got {type(group_id).__name__}",
            })

        # 3. Validate numeric feature fields x1 and x2 (reject text, tensors/lists, bools, NaN)
        for feat in ("x1", "x2"):
            if feat not in row or row[feat] is None:
                errors.append({
                    "record_id": display_id,
                    "field": feat,
                    "reason": f"Missing required numeric field '{feat}'",
                })
            elif not _is_valid_number(row[feat]):
                errors.append({
                    "record_id": display_id,
                    "field": feat,
                    "reason": (
                        f"Malformed numeric data in '{feat}': expected finite int/float, "
                        f"got {type(row[feat]).__name__} ({row[feat]!r})"
                    ),
                })

        # 4. Validate binary classification label (must be integer 0 or 1, not bool/text/tensor)
        label = row.get("label")
        if "label" not in row or label is None:
            errors.append({
                "record_id": display_id,
                "field": "label",
                "reason": "Missing required label",
            })
        elif isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
            errors.append({
                "record_id": display_id,
                "field": "label",
                "reason": (
                    f"Malformed label: expected binary int 0 or 1, "
                    f"got {type(label).__name__} ({label!r})"
                ),
            })

    return {
        "valid": len(errors) == 0,
        "total_records": len(records),
        "errors": errors,
    }
