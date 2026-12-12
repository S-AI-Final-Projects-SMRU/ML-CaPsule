"""Synthetic fixture for R41-T001 pipeline verification only."""

DATASET_NOTICE = (
    "SYNTHETIC PIPELINE VERIFICATION ONLY: These 8 rows are deterministic "
    "synthetic test inputs, NOT observations from the real IPL matches dataset."
)

SYNTHETIC_FIXTURE = [
    {"record_id": "rec-00", "group_id": "grp-0", "x1": 0, "x2": 1, "label": 0},
    {"record_id": "rec-01", "group_id": "grp-1", "x1": 1, "x2": 1, "label": 0},
    {"record_id": "rec-02", "group_id": "grp-2", "x1": 2, "x2": 1, "label": 0},
    {"record_id": "rec-03", "group_id": "grp-3", "x1": 3, "x2": 1, "label": 0},
    {"record_id": "rec-04", "group_id": "grp-0", "x1": 4, "x2": 1, "label": 1},
    {"record_id": "rec-05", "group_id": "grp-1", "x1": 5, "x2": 1, "label": 1},
    {"record_id": "rec-06", "group_id": "grp-2", "x1": 6, "x2": 1, "label": 1},
    {"record_id": "rec-07", "group_id": "grp-3", "x1": 7, "x2": 1, "label": 1},
]

# Fixed stratified split: preserves the 50/50 class ratio (label 0 vs label 1) in every split
STRATIFIED_SPLIT = {
    "train": ["rec-00", "rec-01", "rec-04", "rec-05"],  # 2 zeros, 2 ones
    "validation": ["rec-02", "rec-06"],                   # 1 zero, 1 one
    "test": ["rec-03", "rec-07"],                         # 1 zero, 1 one
}
