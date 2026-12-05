"""Tests for the processed dataset and forecast tables."""
import numpy as np
import pandas as pd

from household_power import config
from household_power.forecast_io import available_models, frame_from_forecast


def test_processed_dataset_has_no_missing_target():
    path = config.PROCESSED_HOURLY_PATH
    if not path.exists():
        pytest_skip = True
    else:
        pytest_skip = False
    if pytest_skip:
        import pytest

        pytest.skip("processed dataset not built yet - run scripts/prepare_data.py")
    df = pd.read_csv(path, index_col=0, parse_dates=True)
    assert df[config.TARGET].notna().all()
    assert (df[config.TARGET] > 0).all()


def test_processed_index_is_hourly():
    if not config.PROCESSED_HOURLY_PATH.exists():
        import pytest

        pytest.skip("processed dataset not built yet")
    df = pd.read_csv(config.PROCESSED_HOURLY_PATH, index_col=0, parse_dates=True)
    assert (np.diff(df.index.values) == np.timedelta64(1, "h")).all()


def test_frame_from_forecast_layout():
    origin = pd.Timestamp("2020-01-01 23:00")
    actual = pd.Series(
        np.arange(24, dtype=float),
        index=pd.date_range("2020-01-02", periods=24, freq="h"),
    )
    fc = np.full(24, 0.5)
    frame = frame_from_forecast(origin, fc, actual)
    assert list(frame.columns) == [
        "origin",
        "horizon",
        "datetime",
        "forecast",
        "actual",
        "lower",
        "upper",
    ]
    assert len(frame) == 24
    assert frame["horizon"].tolist() == list(range(1, 25))
    assert frame["lower"].isna().all()


def test_available_models_excludes_wide_table():
    # The combined table must never be mistaken for a single model's output.
    assert "all_forecasts" not in available_models()
