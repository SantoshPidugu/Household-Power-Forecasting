"""Reading and writing the long-format forecast tables.

Every model script writes ``outputs/forecasts/<model>.csv`` with columns:
``origin, horizon, datetime, forecast, actual[, lower, upper]``.  One row per
(hourly) forecast step; 24 rows per daily origin; 28 origins per model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from household_power import config

COLUMNS = ["origin", "horizon", "datetime", "forecast", "actual", "lower", "upper"]


def frame_from_forecast(
    origin: pd.Timestamp,
    forecast: np.ndarray | pd.Series,
    actual: pd.Series,
    lower: np.ndarray | pd.Series | None = None,
    upper: np.ndarray | pd.Series | None = None,
) -> pd.DataFrame:
    horizon = len(forecast)
    timestamps = actual.index
    if isinstance(forecast, pd.Series):
        forecast = forecast.values
    if lower is None:
        lower = np.full(horizon, np.nan)
    if upper is None:
        upper = np.full(horizon, np.nan)
    return pd.DataFrame(
        {
            "origin": origin,
            "horizon": np.arange(1, horizon + 1),
            "datetime": timestamps,
            "forecast": np.asarray(forecast, dtype=float),
            "actual": np.asarray(actual.values, dtype=float),
            "lower": np.asarray(lower, dtype=float),
            "upper": np.asarray(upper, dtype=float),
        }
    )


def save_forecasts(model: str, frames: list[pd.DataFrame]) -> Path:
    path = config.FORECAST_DIR / f"{model}.csv"
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(path, index=False)
    print(f"saved forecasts: {path} ({len(df)} rows)")
    return path


def load_forecasts(model: str) -> pd.DataFrame:
    path = config.FORECAST_DIR / f"{model}.csv"
    df = pd.read_csv(path, parse_dates=["origin", "datetime"])
    return df


def available_models() -> list[str]:
    """Forecast CSVs present, excluding the combined wide table."""
    return sorted(
        p.stem for p in config.FORECAST_DIR.glob("*.csv") if p.stem != "all_forecasts"
    )
