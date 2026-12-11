"""Safe JSON-only classification artifact serialization and schema-validated inference (R41-T010)."""

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

ARTIFACT_SCHEMA_VERSION = "1.0"
ARTIFACT_FORMAT = "json-only-no-pickle"
FEATURE_ORDER: Tuple[str, str] = ("x1", "x2")
REQUIRED_ARTIFACT_KEYS = {
    "schema_version",
    "artifact_format",
    "seed",
    "feature_order",
    "weights",
    "bias",
    "threshold",
    "training_summary",
}
REQUIRED_INFERENCE_FIELDS = {"record_id", "group_id", "x1", "x2"}


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def validate_splits(
    records: List[Dict[str, Any]], splits: Dict[str, List[str]]
) -> Dict[str, Dict[str, Any]]:
    """Enforce disjoint train/validation/test separation and validate dataset records."""
    required = ("train", "validation", "test")
    if set(splits.keys()) != set(required):
        raise ValueError(f"Splits must have exact keys {required}, got {tuple(splits.keys())}")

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
            raise ValueError(f"Split '{split_name}' must be non-empty")
        for rid in splits[split_name]:
            if rid not in by_id:
                raise ValueError(f"Unknown record_id '{rid}' in split '{split_name}'")
            if rid in seen:
                raise ValueError(f"Overlapping record_id '{rid}' across splits")
            seen.add(rid)

    return by_id


def balance_training_rows_deterministic(
    train_rows: List[Dict[str, Any]], seed: int = 41
) -> List[Dict[str, Any]]:
    """
    Deterministic minority-class balancing on training rows only.
    When classes are already balanced, returns a deterministic copy without altering counts.
    """
    rng = random.Random(seed)
    zeros = [dict(r) for r in train_rows if int(r["label"]) == 0]
    ones = [dict(r) for r in train_rows if int(r["label"]) == 1]
    if not zeros or not ones:
        raise ValueError("Training split must contain both class 0 and class 1")

    if len(zeros) == len(ones):
        return zeros + ones

    minority = ones if len(ones) < len(zeros) else zeros
    majority = zeros if len(ones) < len(zeros) else ones
    balanced = list(majority) + list(minority)
    while len(balanced) < 2 * len(majority):
        chosen = dict(minority[rng.randrange(len(minority))])
        balanced.append(chosen)
    return balanced


class SafeJsonBinaryClassifier:
    """
    Small deterministic CPU logistic classifier with safe JSON serialization.
    Never uses pickle; inference requires only the loaded JSON parameters.
    """

    def __init__(
        self,
        feature_order: Sequence[str] = FEATURE_ORDER,
        weights: Sequence[float] = (0.0, 0.0),
        bias: float = 0.0,
        threshold: float = 0.5,
        seed: int = 41,
        schema_version: str = ARTIFACT_SCHEMA_VERSION,
        training_summary: Dict[str, Any] = None,
    ) -> None:
        self.schema_version = schema_version
        self.feature_order: Tuple[str, ...] = tuple(feature_order)
        self.weights: Tuple[float, ...] = tuple(float(w) for w in weights)
        self.bias: float = float(bias)
        self.threshold: float = float(threshold)
        self.seed: int = int(seed)
        self.training_summary: Dict[str, Any] = dict(training_summary or {})

    @classmethod
    def train(
        cls,
        train_rows: List[Dict[str, Any]],
        seed: int = 41,
        steps: int = 200,
        learning_rate: float = 0.25,
    ) -> "SafeJsonBinaryClassifier":
        balanced_rows = balance_training_rows_deterministic(train_rows, seed=seed)
        rng = random.Random(seed)
        w1 = rng.uniform(-0.05, 0.05)
        w2 = rng.uniform(-0.05, 0.05)
        b = 0.0

        n = float(len(balanced_rows))
        for _ in range(steps):
            gw1 = 0.0
            gw2 = 0.0
            gb = 0.0
            for row in balanced_rows:
                x1 = float(row["x1"])
                x2 = float(row["x2"])
                y = float(row["label"])
                prob = _sigmoid(w1 * x1 + w2 * x2 + b)
                diff = prob - y
                gw1 += diff * x1 / n
                gw2 += diff * x2 / n
                gb += diff / n
            w1 -= learning_rate * gw1
            w2 -= learning_rate * gw2
            b -= learning_rate * gb

        summary = {
            "train_record_count": len(train_rows),
            "balanced_train_count": len(balanced_rows),
            "steps": steps,
            "learning_rate": learning_rate,
        }
        return cls(
            feature_order=FEATURE_ORDER,
            weights=(w1, w2),
            bias=b,
            threshold=0.5,
            seed=seed,
            schema_version=ARTIFACT_SCHEMA_VERSION,
            training_summary=summary,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "artifact_format": ARTIFACT_FORMAT,
            "seed": self.seed,
            "feature_order": list(self.feature_order),
            "weights": list(self.weights),
            "bias": self.bias,
            "threshold": self.threshold,
            "training_summary": dict(self.training_summary),
        }

    def save_json(self, path: Union[str, Path]) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        return out_path

    @classmethod
    def load_json(cls, path: Union[str, Path]) -> "SafeJsonBinaryClassifier":
        """Load and strictly validate a JSON model artifact without pickle."""
        in_path = Path(path)
        if in_path.suffix.lower() in {".pkl", ".pickle"}:
            raise ValueError("Refusing pickle file: untrusted pickle deserialization is forbidden")

        raw_bytes = in_path.read_bytes()
        try:
            raw_text = raw_bytes.decode("utf-8")
            payload = json.loads(raw_text)
        except Exception as exc:
            raise ValueError(f"Invalid or non-JSON artifact payload: {exc}") from exc

        if not isinstance(payload, dict):
            raise ValueError("Model artifact root must be a JSON object")

        unknown = set(payload.keys()) - REQUIRED_ARTIFACT_KEYS
        if unknown:
            raise ValueError(f"Unknown artifact fields rejected: {sorted(unknown)}")

        missing = REQUIRED_ARTIFACT_KEYS - set(payload.keys())
        if missing:
            raise ValueError(f"Missing required artifact fields: {sorted(missing)}")

        if payload["schema_version"] != ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                f"Schema version mismatch: expected {ARTIFACT_SCHEMA_VERSION!r}, got {payload['schema_version']!r}"
            )

        if payload["artifact_format"] != ARTIFACT_FORMAT:
            raise ValueError(
                f"Unsupported artifact_format: expected {ARTIFACT_FORMAT!r}, got {payload['artifact_format']!r}"
            )

        feat_order = payload["feature_order"]
        weights = payload["weights"]
        if (
            not isinstance(feat_order, list)
            or tuple(feat_order) != FEATURE_ORDER
            or not isinstance(weights, list)
            or len(weights) != len(feat_order)
        ):
            raise ValueError("Incompatible feature_order or weights shape in artifact")

        for w in weights + [payload["bias"], payload["threshold"]]:
            if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(float(w)):
                raise ValueError(f"Non-numeric or non-finite model parameter: {w!r}")

        return cls(
            feature_order=feat_order,
            weights=weights,
            bias=float(payload["bias"]),
            threshold=float(payload["threshold"]),
            seed=int(payload["seed"]),
            schema_version=str(payload["schema_version"]),
            training_summary=dict(payload["training_summary"]),
        )

    def predict_records(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Standalone inference function with strict input schema validation.
        Needs no training data, credentials, or external state.
        """
        if not isinstance(records, list) or not records:
            raise ValueError("Inference records must be a non-empty list")

        results: List[Dict[str, Any]] = []
        for row in records:
            if not isinstance(row, dict):
                raise ValueError("Each inference record must be a dictionary")

            missing = REQUIRED_INFERENCE_FIELDS - set(row.keys())
            if missing:
                raise ValueError(f"Missing required inference field(s): {sorted(missing)}")

            # Allow optional 'label' key if present on held-out evaluation records, reject any other extra keys
            extra = set(row.keys()) - (REQUIRED_INFERENCE_FIELDS | {"label"})
            if extra:
                raise ValueError(f"Unexpected inference field(s) rejected: {sorted(extra)}")

            rid = row["record_id"]
            gid = row["group_id"]
            if not rid or not isinstance(rid, str) or not gid or not isinstance(gid, str):
                raise ValueError(f"Invalid record_id/group_id in inference row: {row!r}")

            z = self.bias
            for feat, weight in zip(self.feature_order, self.weights):
                val = row[feat]
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise ValueError(f"Invalid numeric feature '{feat}' in record {rid!r}: {val!r}")
                z += weight * float(val)

            prob = _sigmoid(z)
            pred_label = 1 if prob >= self.threshold else 0
            results.append(
                {
                    "record_id": rid,
                    "group_id": gid,
                    "probability": float(prob),
                    "predicted_label": int(pred_label),
                }
            )

        return results


def run_save_reload_verification(
    records: List[Dict[str, Any]],
    splits: Dict[str, List[str]],
    artifact_path: Union[str, Path],
    seed: int = 41,
) -> Dict[str, Any]:
    """Train on train split, save JSON artifact, reload, and verify exact inference agreement."""
    by_id = validate_splits(records, splits)
    train_rows = [by_id[rid] for rid in splits["train"]]
    val_rows = [by_id[rid] for rid in splits["validation"]]
    test_rows = [by_id[rid] for rid in splits["test"]]

    # Strip ground-truth 'label' during inference to prove no target/training data is needed
    val_inputs = [{k: v for k, v in r.items() if k != "label"} for r in val_rows]
    test_inputs = [{k: v for k, v in r.items() if k != "label"} for r in test_rows]

    clf = SafeJsonBinaryClassifier.train(train_rows, seed=seed)
    before_val = clf.predict_records(val_inputs)
    before_test = clf.predict_records(test_inputs)

    saved_path = clf.save_json(artifact_path)
    reloaded = SafeJsonBinaryClassifier.load_json(saved_path)

    after_val = reloaded.predict_records(val_inputs)
    after_test = reloaded.predict_records(test_inputs)

    max_prob_diff = max(
        abs(b["probability"] - a["probability"])
        for b, a in zip(before_val + before_test, after_val + after_test)
    )

    return {
        "artifact_path": str(saved_path),
        "schema_version": reloaded.schema_version,
        "artifact_format": ARTIFACT_FORMAT,
        "max_probability_diff": max_prob_diff,
        "before_validation": before_val,
        "after_validation": after_val,
        "before_test": before_test,
        "after_test": after_test,
    }
