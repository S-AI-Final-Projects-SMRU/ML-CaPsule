"""Synthetic fixture for R41-T010 safe model serialization and inference verification only."""

DATASET_NOTICE = (
    "SYNTHETIC PIPELINE VERIFICATION ONLY: These 8 rows are deterministic "
    "synthetic test inputs, NOT observations from the real Stroke Prediction dataset "
    "and NOT evidence of clinical performance."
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

# Fixed stratified split with stable row/group IDs:
# - train:      4 records (two 0s, two 1s across grp-0, grp-1)
# - validation: 2 records (one 0, one 1 in grp-2)
# - test:       2 records (one 0, one 1 in grp-3)
FIXED_STRATIFIED_SPLIT = {
    "train": ["rec-00", "rec-01", "rec-04", "rec-05"],
    "validation": ["rec-02", "rec-06"],
    "test": ["rec-03", "rec-07"],
}
