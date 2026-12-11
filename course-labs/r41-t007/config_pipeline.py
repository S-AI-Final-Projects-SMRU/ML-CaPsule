"""Serializable experiment configuration and deterministic CPU classifier for R41-T007."""

import json
import random
from typing import Any, Dict, List

SUPPORTED_SCHEMA_VERSION = "1.0"
ALLOWED_TOP_LEVEL_KEYS = {
    "schema_version",
    "seed",
    "feature_order",
    "splits",
    "algorithm",
}
ALLOWED_SPLIT_KEYS = {"train", "validation", "test"}
ALLOWED_ALGORITHM_KEYS = {"name", "decision_feature", "threshold", "tie_break"}
SUPPORTED_ALGORITHMS = {"threshold_classifier"}


def build_default_config() -> Dict[str, Any]:
    """Return the canonical serializable configuration for the R41-T007 synthetic fixture."""
    return {
        "schema_version": SUPPORTED_SCHEMA_VERSION,
        "seed": 41,
        "feature_order": ["x1", "x2"],
        "splits": {
            "train": ["rec-00", "rec-01", "rec-04", "rec-05"],
            "validation": ["rec-02", "rec-06"],
            "test": ["rec-03", "rec-07"],
        },
        "algorithm": {
            "name": "threshold_classifier",
            "decision_feature": "x1",
            "threshold": 3.5,
            "tie_break": 0,
        },
    }


def validate_config(config: Dict[str, Any], records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Validate serializable configuration against strict schema rules and dataset records.
    Rejects unknown fields, contradictory settings, overlapping splits, and incompatible shapes.
    """
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a dictionary")

    unknown_top = set(config.keys()) - ALLOWED_TOP_LEVEL_KEYS
    if unknown_top:
        raise ValueError(f"Unknown configuration fields rejected: {sorted(unknown_top)}")

    missing_top = ALLOWED_TOP_LEVEL_KEYS - set(config.keys())
    if missing_top:
        raise ValueError(f"Missing required configuration fields: {sorted(missing_top)}")

    if config["schema_version"] != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported schema_version {config['schema_version']!r}; expected {SUPPORTED_SCHEMA_VERSION!r}"
        )

    seed = config["seed"]
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")

    feature_order = config["feature_order"]
    if (
        not isinstance(feature_order, list)
        or len(feature_order) != 2
        or len(set(feature_order)) != 2
        or not all(isinstance(f, str) and f in ("x1", "x2") for f in feature_order)
    ):
        raise ValueError(f"Incompatible feature_order shape or names: {feature_order!r}")

    splits = config["splits"]
    if not isinstance(splits, dict) or set(splits.keys()) != ALLOWED_SPLIT_KEYS:
        raise ValueError(f"splits must have exact keys {sorted(ALLOWED_SPLIT_KEYS)}")

    by_id: Dict[str, Dict[str, Any]] = {}
    for row in records:
        rid = row.get("record_id")
        if not rid or not isinstance(rid, str):
            raise ValueError(f"Invalid record_id in records: {rid!r}")
        if rid in by_id:
            raise ValueError(f"Duplicate record_id in records: {rid!r}")
        for feat in feature_order:
            val = row.get(feat)
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Incompatible input shape/value in record {rid!r} for feature {feat!r}")
        by_id[rid] = row

    seen_ids = set()
    for split_name in ("train", "validation", "test"):
        id_list = splits[split_name]
        if not isinstance(id_list, list) or not id_list:
            raise ValueError(f"Split '{split_name}' must be a non-empty list of record_ids")
        if len(set(id_list)) != len(id_list):
            raise ValueError(f"Duplicate record_id within split '{split_name}'")
        for rid in id_list:
            if rid not in by_id:
                raise ValueError(f"Unknown record_id '{rid}' referenced in split '{split_name}'")
            if rid in seen_ids:
                raise ValueError(f"Contradictory split assignment: '{rid}' appears in multiple splits")
            seen_ids.add(rid)

    algo = config["algorithm"]
    if not isinstance(algo, dict):
        raise ValueError("algorithm must be a dictionary")

    unknown_algo = set(algo.keys()) - ALLOWED_ALGORITHM_KEYS
    if unknown_algo:
        raise ValueError(f"Unknown algorithm fields rejected: {sorted(unknown_algo)}")

    missing_algo = ALLOWED_ALGORITHM_KEYS - set(algo.keys())
    if missing_algo:
        raise ValueError(f"Missing required algorithm fields: {sorted(missing_algo)}")

    if algo["name"] not in SUPPORTED_ALGORITHMS:
        raise ValueError(f"Unsupported algorithm name: {algo['name']!r}")

    if algo["decision_feature"] not in feature_order:
        raise ValueError(
            f"Contradictory algorithm setting: decision_feature {algo['decision_feature']!r} "
            f"not present in feature_order {feature_order!r}"
        )

    thresh = algo["threshold"]
    if isinstance(thresh, bool) or not isinstance(thresh, (int, float)):
        raise ValueError(f"threshold must be numeric, got {thresh!r}")

    if isinstance(algo["tie_break"], bool) or algo["tie_break"] not in (0, 1):
        raise ValueError(f"tie_break must be 0 or 1, got {algo['tie_break']!r}")

    return by_id


def serialize_config(config: Dict[str, Any]) -> str:
    """Serialize configuration deterministically to formatted JSON."""
    return json.dumps(config, indent=2, sort_keys=True) + "\n"


def deserialize_config(raw_json: str, records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Parse JSON configuration and validate it strictly before returning."""
    parsed = json.loads(raw_json)
    validate_config(parsed, records)
    return parsed


def extract_feature_matrix(rows: List[Dict[str, Any]], feature_order: List[str]) -> List[List[float]]:
    """Extract ordered feature matrix and verify exact 2-column row shape."""
    matrix: List[List[float]] = []
    for row in rows:
        vec = [float(row[feat]) for feat in feature_order]
        if len(vec) != len(feature_order):
            raise ValueError(f"Incompatible row feature shape: expected {len(feature_order)}, got {len(vec)}")
        matrix.append(vec)
    return matrix


def run_configured_pipeline(config: Dict[str, Any], records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate config, reconstruct splits, and run deterministic CPU classification."""
    by_id = validate_config(config, records)
    rng = random.Random(config["seed"])
    _ = rng.random()  # deterministic seed initialization

    feature_order = config["feature_order"]
    algo = config["algorithm"]
    feat_idx = feature_order.index(algo["decision_feature"])
    threshold = float(algo["threshold"])
    tie_break = int(algo["tie_break"])

    split_outputs: Dict[str, Any] = {}
    for split_name in ("train", "validation", "test"):
        split_ids = list(config["splits"][split_name])
        rows = [by_id[rid] for rid in split_ids]
        x_mat = extract_feature_matrix(rows, feature_order)
        y_true = [int(r["label"]) for r in rows]
        y_pred: List[int] = []
        for vec in x_mat:
            val = vec[feat_idx]
            if val > threshold:
                y_pred.append(1)
            elif val < threshold:
                y_pred.append(0)
            else:
                y_pred.append(tie_break)

        accuracy = sum(int(t == p) for t, p in zip(y_true, y_pred)) / len(y_true)
        split_outputs[split_name] = {
            "record_ids": split_ids,
            "feature_shape": [len(x_mat), len(feature_order)],
            "y_true": y_true,
            "y_pred": y_pred,
            "accuracy": accuracy,
        }

    return {
        "schema_version": config["schema_version"],
        "seed": config["seed"],
        "feature_order": list(feature_order),
        "splits": split_outputs,
    }
