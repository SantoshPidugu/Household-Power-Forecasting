"""Benchmark forecasters from classical time-series analysis.

Each function receives the full target history up to and including the
forecast origin, and returns ``horizon`` future values as a numpy array.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BENCHMARK_MODELS = [
    "mean",
    "naive",
    "seasonal_naive_daily",
    "seasonal_naive_weekly",
    "drift",
]


def mean_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """Flat forecast at the historical mean of the training data."""
    return np.full(horizon, float(history.mean()))


def naive_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """All future values equal to the last observation."""
    return np.full(horizon, float(history.iloc[-1]))


def seasonal_naive_forecast(
    history: pd.Series, horizon: int, seasonality: int
) -> np.ndarray:
    """Repeat the last ``seasonality`` observed values.

    For hourly data with seasonality=24 this is 'same hour yesterday' and
    with seasonality=168 it is 'same hour last week'.
    """
    values = list(history.astype(float).values)
    out = []
    for _ in range(horizon):
        nxt = values[-seasonality]
        out.append(nxt)
        values.append(nxt)
    return np.asarray(out)


def drift_forecast(history: pd.Series, horizon: int) -> np.ndarray:
    """Random-walk with drift benchmark (Hyndman & Athanasopoulos, ch. 5)."""
    y = history.astype(float).values
    n = len(y)
    slope = (y[-1] - y[0]) / (n - 1)
    return y[-1] + slope * np.arange(1, horizon + 1)


def benchmark_forecast(name: str, history: pd.Series, horizon: int = 24) -> np.ndarray:
    if name == "mean":
        return mean_forecast(history, horizon)
    if name == "naive":
        return naive_forecast(history, horizon)
    if name == "seasonal_naive_daily":
        return seasonal_naive_forecast(history, horizon, seasonality=24)
    if name == "seasonal_naive_weekly":
        return seasonal_naive_forecast(history, horizon, seasonality=168)
    if name == "drift":
        return drift_forecast(history, horizon)
    raise ValueError(f"unknown benchmark: {name}")
