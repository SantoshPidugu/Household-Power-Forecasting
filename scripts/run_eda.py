"""Run the exploratory data analysis and save figures + summary statistics.

Usage:  python scripts/run_eda.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from household_power import config  # noqa: E402
from household_power.data import load_hourly  # noqa: E402
from household_power.eda import run_eda  # noqa: E402

if __name__ == "__main__":
    hourly = load_hourly()
    summary = run_eda(hourly)
    print(json.dumps(summary, indent=2))
    print("\nSaved figures to", config.FIGURE_DIR)
    print("Saved metrics to", config.METRICS_DIR)
