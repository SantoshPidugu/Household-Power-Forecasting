"""Tests for the benchmark forecasting functions."""
import numpy as np
import pandas as pd

from household_power import config
from household_power.models import (
    benchmark_forecast,
    drift_forecast,
    mean_forecast,
    naive_forecast,
    seasonal_naive_forecast,
)


def _history(n: int = 500) -> pd.Series:
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    return pd.Series(np.arange(n, dtype=float), index=idx, name=config.TARGET)


def test_forecast_lengths_match_horizon():
    h = config.HORIZON
    hist = _history()
    for model in ["mean", "naive", "seasonal_naive_daily", "seasonal_naive_weekly", "drift"]:
        fc = benchmark_forecast(model, hist, h)
        assert len(fc) == h
        assert np.isfinite(fc).all()


def test_mean_forecast_is_flat_at_training_mean():
    hist = _history(100)
    fc = mean_forecast(hist, 24)
    assert np.allclose(fc, hist.mean())


def test_naive_forecast_repeats_last_value():
    hist = _history(100)
    fc = naive_forecast(hist, 24)
    assert np.allclose(fc, hist.iloc[-1])


def test_daily_seasonal_naive_repeats_last_day():
    hist = _history(300)
    fc = seasonal_naive_forecast(hist, 24, seasonality=24)
    last_day = hist.iloc[-24:].to_numpy()
    assert np.allclose(fc, last_day)


def test_drift_forecast_formula():
    hist = _history(101)
    y = hist.to_numpy()
    slope = (y[-1] - y[0]) / (len(y) - 1)
    fc = drift_forecast(hist, 5)
    expected = y[-1] + slope * np.arange(1, 6)
    assert np.allclose(fc, expected)
