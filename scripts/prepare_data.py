"""Download (if needed), clean and aggregate the raw data to hourly means.

Usage:  python scripts/prepare_data.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config  # noqa: E402
from household_power.data import prepare_hourly  # noqa: E402

if __name__ == "__main__":
    hourly = prepare_hourly()
    print("Hourly dataset shape:", hourly.shape)
    with open(config.DATA_QUALITY_PATH) as fh:
        qc = json.load(fh)
    for key in (
        "raw_rows",
        "raw_start",
        "raw_end",
        "missing_target_minute_rows",
        "missing_target_minute_pct",
        "hourly_rows",
        "hourly_start",
        "hourly_end",
        "hours_partially_measured",
        "gap_filled_hours_total",
        "gap_filled_hours_2007",
        "gap_filled_hours_2008",
        "gap_filled_hours_2009",
        "gap_filled_hours_2010",
    ):
        print(f"{key}: {qc[key]}")
    print("gap summary:", json.dumps(qc["gap_summary_before_interpolation"], indent=2)[:2000])
    print("train:", qc["train_period"], qc["train_hours"], "hours")
    print("test :", qc["test_period"], qc["test_hours"], "hours")
    print("gap-filled hours in test:", qc["test_gap_filled_hours"])
    print("gap-filled hours in train:", qc["train_gap_filled_hours"])
    print("Saved:", config.PROCESSED_HOURLY_PATH)
    print("Saved:", config.DATA_QUALITY_PATH)
