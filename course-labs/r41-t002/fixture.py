"""Synthetic fixture for R41-T002 split manifest pipeline verification only."""

DATASET_NOTICE = (
    "SYNTHETIC PIPELINE VERIFICATION ONLY: These 8 rows are deterministic "
    "synthetic test inputs, NOT observations from the real Parkinson's voice features dataset."
)

# Each group_id pairs one label=0 row and one label=1 row so group isolation AND
# 50/50 class stratification hold simultaneously across train, validation, and test splits.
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

# Fixed stratified & group-isolated split:
# - train:      grp-0, grp-1 -> 4 records (two 0s, two 1s)
# - validation: grp-2        -> 2 records (one 0, one 1)
# - test:       grp-3        -> 2 records (one 0, one 1)
FIXED_STRATIFIED_SPLIT = {
    "train": ["rec-00", "rec-01", "rec-04", "rec-05"],
    "validation": ["rec-02", "rec-06"],
    "test": ["rec-03", "rec-07"],
}
