"""Synthetic time-series fixture for R41-T008 moving-average error-analysis verification only."""

DATASET_NOTICE = (
    "SYNTHETIC PIPELINE VERIFICATION ONLY: These 10 daily observations are deterministic "
    "synthetic test inputs, NOT observations from the real Air Passengers dataset."
)

SYNTHETIC_FIXTURE = [
    {"record_id": "d1", "timestamp": "2026-01-01", "value": 10},
    {"record_id": "d2", "timestamp": "2026-01-02", "value": 12},
    {"record_id": "d3", "timestamp": "2026-01-03", "value": 11},
    {"record_id": "d4", "timestamp": "2026-01-04", "value": 13},
    {"record_id": "d5", "timestamp": "2026-01-05", "value": 15},
    {"record_id": "d6", "timestamp": "2026-01-06", "value": 14},
    {"record_id": "d7", "timestamp": "2026-01-07", "value": 16},
    {"record_id": "d8", "timestamp": "2026-01-08", "value": 18},
    {"record_id": "d9", "timestamp": "2026-01-09", "value": 17},
    {"record_id": "d10", "timestamp": "2026-01-10", "value": 19},
]

# Chronological split with zero shuffling:
# - train:      first 6 observations (d1..d6)
# - validation: next 2 observations  (d7..d8)
# - test:       final 2 observations (d9..d10)
FIXED_CHRONOLOGICAL_SPLITS = {
    "train": ["d1", "d2", "d3", "d4", "d5", "d6"],
    "validation": ["d7", "d8"],
    "test": ["d9", "d10"],
}
