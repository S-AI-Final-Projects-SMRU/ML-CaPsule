"""Simplest honest majority-class baseline for text classification (R41-T003)."""

from collections import Counter
from typing import Any, Dict, List


def validate_splits(records: List[Dict[str, Any]], splits: Dict[str, List[str]]) -> Dict[str, Dict[str, Any]]:
    """Ensure train/validation/test record_ids are known, non-empty, and strictly disjoint."""
    required = ("train", "validation", "test")
    if set(splits.keys()) != set(required):
        raise ValueError(f"Splits must contain exact keys {required}, got {tuple(splits.keys())}")

    by_id = {}
    for row in records:
        rid = row.get("record_id")
        if not rid or not isinstance(rid, str):
            raise ValueError(f"Invalid record_id: {rid!r}")
        if rid in by_id:
            raise ValueError(f"Duplicate record_id: {rid!r}")
        by_id[rid] = row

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


class MajorityClassBaseline:
    """Fits strictly on training labels and predicts the training majority class."""

    def __init__(self) -> None:
        self.majority_label: int | None = None
        self.class_counts: Dict[int, int] = {}

    def fit(self, train_records: List[Dict[str, Any]]) -> "MajorityClassBaseline":
        if not train_records:
            raise ValueError("Cannot fit MajorityClassBaseline on empty training records")
        counts: Counter = Counter()
        for row in train_records:
            label = row.get("label")
            if isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1):
                raise ValueError(f"Invalid binary label {label!r} in record {row.get('record_id')!r}")
            counts[label] += 1

        self.class_counts = dict(sorted(counts.items()))
        # Highest frequency wins; deterministic tie-break chooses smaller label
        self.majority_label = max(sorted(counts.keys()), key=lambda lbl: counts[lbl])
        return self

    def predict(self, records: List[Dict[str, Any]]) -> List[int]:
        if self.majority_label is None:
            raise RuntimeError("MajorityClassBaseline must be fit before calling predict()")
        return [self.majority_label for _ in records]

    def evaluate_accuracy(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not records:
            raise ValueError("Cannot evaluate on empty records")
        preds = self.predict(records)
        truths = [row["label"] for row in records]
        correct = sum(int(p == y) for p, y in zip(preds, truths))
        return {
            "predictions": preds,
            "targets": truths,
            "correct": correct,
            "total": len(records),
            "accuracy": correct / len(records),
        }


def run_baseline_experiment(
    records: List[Dict[str, Any]], splits: Dict[str, List[str]]
) -> Dict[str, Any]:
    """Fit majority-class baseline on train split only and evaluate on held-out splits."""
    by_id = validate_splits(records, splits)
    train_rows = [by_id[rid] for rid in splits["train"]]
    val_rows = [by_id[rid] for rid in splits["validation"]]
    test_rows = [by_id[rid] for rid in splits["test"]]

    model = MajorityClassBaseline().fit(train_rows)
    val_metrics = model.evaluate_accuracy(val_rows)
    test_metrics = model.evaluate_accuracy(test_rows)

    return {
        "baseline_type": "majority_class",
        "learned_majority_label": model.majority_label,
        "train_class_counts": model.class_counts,
        "validation": val_metrics,
        "test": test_metrics,
    }
