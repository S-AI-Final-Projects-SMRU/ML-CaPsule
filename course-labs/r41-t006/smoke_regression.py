"""Bounded CPU-only regression smoke pipeline for R41-T006."""

import math
import random
from typing import Any, Dict, List

MAX_SMOKE_SAMPLES = 32
MAX_UPDATE_STEPS = 20
MODEL_LABEL = "bounded_cpu_linear_gd_smoke_model (non-constant, 2-parameter linear regression)"


def validate_smoke_splits(
    records: List[Dict[str, Any]], splits: Dict[str, List[str]]
) -> Dict[str, Dict[str, Any]]:
    """Enforce sample cap (<= 32) and strict disjoint train/validation/test separation."""
    if not records or len(records) > MAX_SMOKE_SAMPLES:
        raise ValueError(f"Smoke test requires 1..{MAX_SMOKE_SAMPLES} samples, got {len(records)}")

    required = ("train", "validation", "test")
    if set(splits.keys()) != set(required):
        raise ValueError(f"Splits must contain exact keys {required}, got {tuple(splits.keys())}")

    by_id: Dict[str, Dict[str, Any]] = {}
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


class BoundedLinearSmokeRegressor:
    """Small deterministic CPU linear model y_hat = w1*x1 + w2*x2 trained for <= 20 steps."""

    def __init__(self, update_steps: int = 10, learning_rate: float = 0.05, seed: int = 41) -> None:
        if update_steps < 1 or update_steps > MAX_UPDATE_STEPS:
            raise ValueError(f"update_steps must be in 1..{MAX_UPDATE_STEPS}, got {update_steps}")
        if learning_rate <= 0.0 or not math.isfinite(learning_rate):
            raise ValueError(f"Invalid learning_rate: {learning_rate!r}")
        self.update_steps = update_steps
        self.learning_rate = learning_rate
        self.seed = seed
        self.w1: float = 0.0
        self.w2: float = 0.0
        self.step_count: int = 0
        self.loss_history: List[float] = []
        self._is_fitted: bool = False

    def fit(self, train_rows: List[Dict[str, Any]]) -> "BoundedLinearSmokeRegressor":
        if not train_rows or len(train_rows) > MAX_SMOKE_SAMPLES:
            raise ValueError(f"Training rows must be 1..{MAX_SMOKE_SAMPLES}, got {len(train_rows)}")

        rng = random.Random(self.seed)
        self.w1 = rng.uniform(-0.1, 0.1)
        self.w2 = rng.uniform(-0.1, 0.1)
        self.step_count = 0
        self.loss_history = []

        n = float(len(train_rows))
        for _ in range(self.update_steps):
            grad_w1 = 0.0
            grad_w2 = 0.0
            sq_err_sum = 0.0
            for row in train_rows:
                x1 = float(row["x1"])
                x2 = float(row["x2"])
                y = float(row["target"])
                pred = self.w1 * x1 + self.w2 * x2
                err = pred - y
                sq_err_sum += err * err
                grad_w1 += (2.0 / n) * err * x1
                grad_w2 += (2.0 / n) * err * x2

            mse = sq_err_sum / n
            if not math.isfinite(mse):
                raise RuntimeError("Non-finite training loss encountered during smoke run")

            self.loss_history.append(mse)
            self.w1 -= self.learning_rate * grad_w1
            self.w2 -= self.learning_rate * grad_w2
            self.step_count += 1

        if not (math.isfinite(self.w1) and math.isfinite(self.w2)):
            raise RuntimeError("Non-finite model weights after smoke training")

        self._is_fitted = True
        return self

    def predict(self, rows: List[Dict[str, Any]]) -> List[float]:
        if not self._is_fitted:
            raise RuntimeError("Model must be fit before calling predict()")
        preds: List[float] = []
        for row in rows:
            val = float(self.w1 * float(row["x1"]) + self.w2 * float(row["x2"]))
            if not math.isfinite(val):
                raise RuntimeError("Non-finite prediction generated")
            preds.append(val)
        return preds

    def evaluate_mse(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        if not rows:
            raise ValueError("Cannot evaluate on empty rows")
        preds = self.predict(rows)
        targets = [float(r["target"]) for r in rows]
        mse = sum((p - y) ** 2 for p, y in zip(preds, targets)) / len(rows)
        if not math.isfinite(mse):
            raise RuntimeError("Non-finite evaluation loss")
        return {
            "predictions": preds,
            "targets": targets,
            "prediction_shape": [len(preds)],
            "mse_loss": mse,
        }


def run_smoke_pipeline(
    records: List[Dict[str, Any]],
    splits: Dict[str, List[str]],
    update_steps: int = 10,
    learning_rate: float = 0.05,
    seed: int = 41,
) -> Dict[str, Any]:
    """Execute bounded CPU regression smoke test and return interface diagnostics."""
    by_id = validate_smoke_splits(records, splits)
    train_rows = [by_id[rid] for rid in splits["train"]]
    val_rows = [by_id[rid] for rid in splits["validation"]]
    test_rows = [by_id[rid] for rid in splits["test"]]

    model = BoundedLinearSmokeRegressor(
        update_steps=update_steps, learning_rate=learning_rate, seed=seed
    ).fit(train_rows)

    return {
        "model_label": MODEL_LABEL,
        "is_constant_baseline": False,
        "seed": seed,
        "sample_count": len(records),
        "step_count": model.step_count,
        "weights": {"w1": model.w1, "w2": model.w2},
        "final_train_step_loss": model.loss_history[-1],
        "train": model.evaluate_mse(train_rows),
        "validation": model.evaluate_mse(val_rows),
        "test": model.evaluate_mse(test_rows),
    }
