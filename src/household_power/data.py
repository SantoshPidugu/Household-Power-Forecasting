"""Loading, cleaning and hourly aggregation of the UCI household power data.

The raw file contains one row per minute.  Missing measurements are coded as
'?' in the text file.  We aggregate to hourly means, linearly interpolate
internal gaps (never extrapolating past the last observation) and record
which hours were gap-filled so the quality of every modelling window can be
quantified.
"""
from __future__ import annotations

import json
import urllib.request
from zipfile import ZipFile

import numpy as np
import pandas as pd

from household_power import config


# --------------------------------------------------------------------------- #
# Download                                                                     #
# --------------------------------------------------------------------------- #
def download_data() -> None:
    """Download and extract the UCI dataset if the raw file is absent."""
    if config.RAW_TXT_PATH.exists():
        return
    if not config.RAW_ZIP_PATH.exists():
        print("Downloading dataset from UCI ...")
        urllib.request.urlretrieve(config.DATA_URL, str(config.RAW_ZIP_PATH))
    print("Extracting dataset ...")
    with ZipFile(config.RAW_ZIP_PATH) as zf:
        zf.extractall(config.RAW_DIR)


# --------------------------------------------------------------------------- #
# Raw minute-level loading                                                     #
# --------------------------------------------------------------------------- #
def load_minute_data() -> pd.DataFrame:
    """Read the one-minute file and index it by timestamp."""
    download_data()
    df = pd.read_csv(
        config.RAW_TXT_PATH,
        sep=";",
        na_values="?",
        low_memory=False,
    )
    timestamps = pd.to_datetime(
        df["Date"] + " " + df["Time"],
        format="%d/%m/%Y %H:%M:%S",
        errors="coerce",
    )
    df = df.drop(columns=["Date", "Time"])
    df.index = pd.DatetimeIndex(timestamps, name="datetime")
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="first")]
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


# --------------------------------------------------------------------------- #
# Gap diagnostics                                                              #
# --------------------------------------------------------------------------- #
def _gap_runs(is_missing: pd.Series) -> list[dict]:
    """Return start, end and length of every run of missing hours."""
    groups = (is_missing != is_missing.shift()).cumsum()
    runs = []
    for _, idx in is_missing[is_missing].groupby(groups[is_missing]).groups.items():
        idx = pd.DatetimeIndex(idx)
        if len(idx) == 0:
            continue
        runs.append(
            {
                "start": str(idx[0]),
                "end": str(idx[-1]),
                "hours": int(len(idx)),
            }
        )
    return runs


def _summarise_gaps(hourly_target: pd.Series) -> dict:
    missing = hourly_target.isna()
    runs = _gap_runs(missing)
    runs_sorted = sorted(runs, key=lambda r: r["hours"], reverse=True)
    return {
        "missing_hours": int(missing.sum()),
        "total_hours": int(len(hourly_target)),
        "missing_pct": float(100 * missing.mean()),
        "n_gaps": len(runs),
        "n_gaps_over_3h": sum(r["hours"] > 3 for r in runs),
        "n_gaps_over_24h": sum(r["hours"] > 24 for r in runs),
        "longest_gaps": runs_sorted[:10],
    }


# --------------------------------------------------------------------------- #
# Hourly preparation                                                           #
# --------------------------------------------------------------------------- #
def prepare_hourly() -> pd.DataFrame:
    """Produce the cleaned hourly dataset.

    Returns a DataFrame indexed by complete hours with:
      * hourly means of all measured variables,
      * a ``gap_filled`` flag marking hours that had no valid minute and were
        linearly interpolated.

    Interpolation is ``limit_area="inside"`` so the series is never
    extrapolated beyond the final measured minute.
    """
    minute = load_minute_data()

    missing_minute_rows = int(minute[config.TARGET].isna().sum())
    minutes_with_any_missing = int(minute[config.VALUE_COLS].isna().any(axis=1).sum())

    # Aggregate to hourly means; hours without any valid minute become NaN.
    hourly = minute.resample("h").mean()
    valid_minutes_per_hour = minute[config.TARGET].resample("h").count()

    raw_target = hourly[config.TARGET]
    gap_summary = _summarise_gaps(raw_target)

    # Linear time interpolation for internal gaps only.
    hourly[config.VALUE_COLS] = hourly[config.VALUE_COLS].interpolate(
        method="time", limit_area="inside"
    )
    hourly[config.GAP_FLAG_COL] = (
        raw_target.isna() & hourly[config.TARGET].notna()
    ).astype(int)

    qc = {
        "raw_rows": int(len(minute)),
        "raw_start": str(minute.index.min()),
        "raw_end": str(minute.index.max()),
        "missing_target_minute_rows": missing_minute_rows,
        "missing_target_minute_pct": float(
            100 * missing_minute_rows / len(minute)
        ),
        "minutes_with_any_missing_value": minutes_with_any_missing,
        "hourly_rows": int(len(hourly)),
        "hourly_start": str(hourly.index.min()),
        "hourly_end": str(hourly.index.max()),
        "hours_partially_measured": int(
            ((valid_minutes_per_hour > 0) & (valid_minutes_per_hour < 60)).sum()
        ),
        "gap_summary_before_interpolation": gap_summary,
        "gap_filled_hours_total": int(hourly[config.GAP_FLAG_COL].sum()),
        "gap_filled_hours_2007": int(
            hourly.loc["2007", config.GAP_FLAG_COL].sum()
        ),
        "gap_filled_hours_2008": int(
            hourly.loc["2008", config.GAP_FLAG_COL].sum()
        ),
        "gap_filled_hours_2009": int(
            hourly.loc["2009", config.GAP_FLAG_COL].sum()
        ),
        "gap_filled_hours_2010": int(
            hourly.loc["2010", config.GAP_FLAG_COL].sum()
        ),
        "interpolated_hours_after_series_end_excluded": "interpolation is "
        "limited to internal gaps (limit_area='inside')",
    }

    # Quality of the evaluation windows.
    series_end = pd.Timestamp(config.SERIES_END)
    modelling = hourly.loc[:series_end]
    test_start = series_end - pd.Timedelta(hours=config.TEST_STEPS - 1)
    train = modelling.loc[: test_start - pd.Timedelta(hours=1)]
    test = modelling.loc[test_start:]
    sarimax_start = test_start - pd.Timedelta(
        days=config.SARIMAX_TRAIN_WINDOW_DAYS
    )
    qc["series_end_used_for_modelling"] = str(series_end)
    qc["train_period"] = [str(train.index.min()), str(train.index.max())]
    qc["train_hours"] = int(len(train))
    qc["test_period"] = [str(test.index.min()), str(test.index.max())]
    qc["test_hours"] = int(len(test))
    qc["test_gap_filled_hours"] = int(test[config.GAP_FLAG_COL].sum())
    qc["train_gap_filled_hours"] = int(train[config.GAP_FLAG_COL].sum())
    qc["sarimax_window_gap_filled_hours"] = int(
        modelling.loc[sarimax_start:test_start, config.GAP_FLAG_COL].sum()
    )
    qc["train_hours_with_partial_minutes"] = int(
        (valid_minutes_per_hour.loc[train.index] < 60).sum()
    )
    qc["test_hours_with_partial_minutes"] = int(
        (valid_minutes_per_hour.loc[test.index] < 60).sum()
    )

    hourly.to_csv(config.PROCESSED_HOURLY_PATH)
    with open(config.DATA_QUALITY_PATH, "w") as fh:
        json.dump(qc, fh, indent=2)

    return hourly


def load_hourly(full: bool = False) -> pd.DataFrame:
    """Load the processed hourly dataset.

    Parameters
    ----------
    full:
        If True return everything up to the last measured hour (including
        the partial final day, used for the out-of-sample illustration).
        If False return the modelling series truncated at SERIES_END.
    """
    if not config.PROCESSED_HOURLY_PATH.exists():
        prepare_hourly()
    hourly = pd.read_csv(
        config.PROCESSED_HOURLY_PATH, index_col=0, parse_dates=True
    )
    hourly.index = pd.DatetimeIndex(hourly.index, freq="h", name="datetime")
    if full:
        return hourly
    return hourly.loc[: pd.Timestamp(config.SERIES_END)]


def split_train_test(hourly: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Return (train, test) target series using the configured test period."""
    y = hourly[config.TARGET].astype(float)
    series_end = y.index[-1]
    test_start = series_end - pd.Timedelta(hours=config.TEST_STEPS - 1)
    return y.loc[: test_start - pd.Timedelta(hours=1)], y.loc[test_start:]


def rolling_origins(y: pd.Series) -> list[pd.Timestamp]:
    """Daily forecast origins covering the test period without overlap."""
    series_end = y.index[-1]
    test_start = series_end - pd.Timedelta(hours=config.TEST_STEPS - 1)
    first_origin = test_start - pd.Timedelta(hours=1)
    return [
        first_origin + pd.Timedelta(hours=24 * k)
        for k in range(config.TEST_DAYS)
    ]
