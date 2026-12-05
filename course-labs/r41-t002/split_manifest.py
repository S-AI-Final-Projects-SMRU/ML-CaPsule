"""Deterministic split manifest builder and validator (R41-T002)."""

import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

SPLIT_NAMES = ("train", "validation", "test")


def validate_split_manifest(
    records: List[Dict[str, Any]],
    splits: Dict[str, List[str]],
    enforce_chronological: bool = False,
) -> Dict[str, Any]:
    """
    Verify that train/validation/test splits are disjoint by record_id and group_id,
    cover all records, and obey chronological order when timestamps exist.
    Raises ValueError on any leakage, overlap, unknown ID, or time-order violation.
    """
    if set(splits.keys()) != set(SPLIT_NAMES):
        raise ValueError(f"Splits must contain exact keys {SPLIT_NAMES}, got {tuple(splits.keys())}")

    by_id: Dict[str, Dict[str, Any]] = {}
    for row in records:
        rid = row.get("record_id")
        if not rid or not isinstance(rid, str):
            raise ValueError(f"Invalid record_id in input records: {rid!r}")
        if rid in by_id:
            raise ValueError(f"Duplicate record_id '{rid}' in input records")
        by_id[rid] = row

    seen_record_ids = set()
    split_groups: Dict[str, set] = {name: set() for name in SPLIT_NAMES}

    for split_name in SPLIT_NAMES:
        split_ids = splits[split_name]
        for rid in split_ids:
            if rid not in by_id:
                raise ValueError(f"Split '{split_name}' references unknown record_id '{rid}'")
            if rid in seen_record_ids:
                raise ValueError(f"Overlapping record_id '{rid}' detected across splits")
            seen_record_ids.add(rid)

            gid = by_id[rid].get("group_id")
            if gid is not None:
                split_groups[split_name].add(gid)

    if len(seen_record_ids) != len(by_id):
        missing = sorted(set(by_id.keys()) - seen_record_ids)
        raise ValueError(f"Unassigned record_ids omitted from manifest: {missing}")

    # Enforce strict group_id isolation across splits
    for i, s1 in enumerate(SPLIT_NAMES):
        for s2 in SPLIT_NAMES[i + 1 :]:
            overlap = split_groups[s1] & split_groups[s2]
            if overlap:
                raise ValueError(
                    f"Group leakage detected between '{s1}' and '{s2}': overlapping group_ids {sorted(overlap)}"
                )

    # Enforce chronological ordering across train -> validation -> test if timestamps are present
    has_timestamps = all("timestamp" in r for r in records)
    if enforce_chronological or has_timestamps:
        split_times = {}
        for split_name in SPLIT_NAMES:
            times = [by_id[rid]["timestamp"] for rid in splits[split_name]]
            if times != sorted(times):
                raise ValueError(f"Split '{split_name}' is not chronologically ordered")
            split_times[split_name] = times

        if split_times["train"] and split_times["validation"]:
            if max(split_times["train"]) > min(split_times["validation"]):
                raise ValueError("Chronological violation: train timestamp exceeds validation timestamp")
        if split_times["validation"] and split_times["test"]:
            if max(split_times["validation"]) > min(split_times["test"]):
                raise ValueError("Chronological violation: validation timestamp exceeds test timestamp")

    return {
        "valid": True,
        "counts": {name: len(splits[name]) for name in SPLIT_NAMES},
        "groups": {name: sorted(split_groups[name]) for name in SPLIT_NAMES},
    }


def build_deterministic_manifest(
    records: List[Dict[str, Any]],
    seed: int = 41,
    preset_splits: Optional[Dict[str, List[str]]] = None,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build a deterministic split manifest with group/user/time isolation and write exact record IDs.
    """
    rng = random.Random(seed)
    has_timestamps = all("timestamp" in r for r in records)

    if preset_splits is not None:
        splits = {name: list(preset_splits[name]) for name in SPLIT_NAMES}
    elif has_timestamps:
        # Chronological split: sort by (timestamp, record_id) and partition 50% / 25% / 25%
        ordered = sorted(records, key=lambda r: (r["timestamp"], r["record_id"]))
        n = len(ordered)
        n_train = max(1, round(n * 0.5))
        n_val = max(1, round(n * 0.25))
        splits = {
            "train": [r["record_id"] for r in ordered[:n_train]],
            "validation": [r["record_id"] for r in ordered[n_train : n_train + n_val]],
            "test": [r["record_id"] for r in ordered[n_train + n_val :]],
        }
    else:
        # Group-isolated deterministic split sorted by group_id, shuffled reproducibly with fixed seed
        groups: Dict[str, List[str]] = {}
        for row in sorted(records, key=lambda r: r["record_id"]):
            gid = row.get("group_id", row["record_id"])
            groups.setdefault(gid, []).append(row["record_id"])

        group_keys = sorted(groups.keys())
        rng.shuffle(group_keys)
        n_g = len(group_keys)
        n_train = max(1, round(n_g * 0.5))
        n_val = max(1, round(n_g * 0.25))

        train_groups = set(group_keys[:n_train])
        val_groups = set(group_keys[n_train : n_train + n_val])
        test_groups = set(group_keys[n_train + n_val :])

        splits = {
            "train": sorted(rid for g in train_groups for rid in groups[g]),
            "validation": sorted(rid for g in val_groups for rid in groups[g]),
            "test": sorted(rid for g in test_groups for rid in groups[g]),
        }

    summary = validate_split_manifest(records, splits, enforce_chronological=has_timestamps)

    manifest = {
        "task_id": "R41-T002",
        "seed": seed,
        "isolation": {
            "record_disjoint": True,
            "group_isolated": True,
            "chronological": has_timestamps,
        },
        "splits": splits,
        "group_assignment": summary["groups"],
        "counts": summary["counts"],
    }

    if output_path is not None:
        Path(output_path).write_text(json.dumps(manifest, indent=2) + "\n")

    return manifest
