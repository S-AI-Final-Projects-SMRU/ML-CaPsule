"""Synthetic text fixture for R41-T003 pipeline verification only."""

DATASET_NOTICE = (
    "SYNTHETIC PIPELINE VERIFICATION ONLY: These 6 fictional records are a "
    "pipeline fixture, NOT observations from the real SMS Spam Collection corpus."
)

SYNTHETIC_FIXTURE = [
    {"record_id": "t1", "text": "red apple", "label": 1},
    {"record_id": "t2", "text": "green apple", "label": 1},
    {"record_id": "t3", "text": "blue sky", "label": 0},
    {"record_id": "t4", "text": "dark sky", "label": 0},
    {"record_id": "t5", "text": "red fruit", "label": 1},
    {"record_id": "t6", "text": "blue cloud", "label": 0},
]

# Explicit train / validation / test separation (disjoint record_ids):
# - train:      t1 (1), t2 (1), t3 (0) -> majority class is 1 (2 vs 1)
# - validation: t4 (0)                 -> held-out validation check
# - test:       t5 (1), t6 (0)         -> balanced held-out test set
FIXED_SPLITS = {
    "train": ["t1", "t2", "t3"],
    "validation": ["t4"],
    "test": ["t5", "t6"],
}
