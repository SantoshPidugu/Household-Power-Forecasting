"""Run the Chronos foundation model over the rolling-origin test design.

Usage:  python scripts/run_foundation.py [--model-path PATH]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from household_power import config  # noqa: E402
from household_power.data import load_hourly, rolling_origins  # noqa: E402
from household_power.forecast_io import save_forecasts  # noqa: E402
from household_power.models import foundation  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model-path",
        default=None,
        help="local directory with the Chronos weights "
        "(defaults to $CHRONOS_MODEL_DIR or the Hugging Face model id)",
    )
    args = parser.parse_args()

    hourly = load_hourly()
    y = hourly[config.TARGET].astype(float)
    y = y.loc[: pd.Timestamp(config.SERIES_END)]
    origins = rolling_origins(y)

    pipe, source = foundation.load_pipeline(args.model_path)
    print(f"Chronos pipeline loaded from: {source}", flush=True)

    frames, info = foundation.rolling_chronos_forecasts(pipe, y, origins)
    info["model_source"] = str(source)
    save_forecasts("chronos", frames)

    with open(config.MODEL_SELECTION_DIR / "chronos_run_info.json", "w") as fh:
        json.dump(info, fh, indent=2)
    print(json.dumps(info, indent=2))
