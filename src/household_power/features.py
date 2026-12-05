"""Feature engineering: calendar features, lags, rolling windows, covariates.

Lagged and rolling features are built from **past** values only: every
rolling statistic is applied to the target shifted by one hour, so the
feature at time t never contains the value of the target at time t or
later.  Concurrent measured variables are kept in separate feature groups
and are only used in clearly-flagged *conditional* forecast variants.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from household_power import config

# ------------------------------------------------------------------ groups --
TARGET_LAGS = [1, 2, 3, 6, 12, 24, 48, 168]
ROLL_MEAN_WINDOWS = [3, 6, 12, 24, 168]
ROLL_STD_WINDOWS = [24, 168]
# Covariate lags must be >= the 24-step forecast horizon: in recursive
# multi-step forecasting the value of a covariate at lag < h refers to a
# future hour whose measurement is not yet available at the origin.  Lags
# of >= 24 hours (same hour yesterday / two days ago / last week) are
# always known at the origin for horizons up to 24.
EXOG_LAGS = [24, 48]
SUBMETER_LAGS = [24, 168]


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Calendar features derived from the timestamp (known in advance)."""
    out = df.copy()
    idx = out.index
    out["hour"] = idx.hour
    out["dayofweek"] = idx.dayofweek
    out["month"] = idx.month
    out["is_weekend"] = (idx.dayofweek >= 5).astype(int)

    out["hour_sin"] = np.sin(2 * np.pi * out["hour"] / 24)
    out["hour_cos"] = np.cos(2 * np.pi * out["hour"] / 24)
    out["dow_sin"] = np.sin(2 * np.pi * out["dayofweek"] / 7)
    out["dow_cos"] = np.cos(2 * np.pi * out["dayofweek"] / 7)
    out["month_sin"] = np.sin(2 * np.pi * out["month"] / 12)
    out["month_cos"] = np.cos(2 * np.pi * out["month"] / 12)
    return out


TIME_FEATURES = [
    "hour",
    "dayofweek",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "month_sin",
    "month_cos",
]


def build_feature_table(data: pd.DataFrame) -> pd.DataFrame:
    """Build the full supervised-learning table from the hourly data.

    The input must contain the target, the measured electrical variables and
    the sub-metering variables.  Returned columns include, in addition:

    * target lags           (group ``lag``)
    * shifted rolling stats (group ``rolling``)
    * lagged covariates     (group ``measured_lag``)
    * concurrent covariates (group ``measured``)      -- conditional only
    * sub-metering values   (group ``submeter``)      -- conditional only
    * lagged sub-metering   (group ``submeter_lag``)  -- genuinely available

    The table is NOT dropped of NaNs here; callers decide how much burn-in
    to discard.
    """
    out = data.copy()
    out = add_time_features(out)

    for lag in TARGET_LAGS:
        out[f"lag_{lag}"] = out[config.TARGET].shift(lag)

    shifted = out[config.TARGET].shift(1)
    for window in ROLL_MEAN_WINDOWS:
        out[f"roll_mean_{window}"] = shifted.rolling(window).mean()
    for window in ROLL_STD_WINDOWS:
        out[f"roll_std_{window}"] = shifted.rolling(window).std()

    for col in config.EXOG_COLS:
        for lag in EXOG_LAGS:
            out[f"{col}_lag_{lag}"] = out[col].shift(lag)

    for col in config.SUBMETER_COLS:
        for lag in SUBMETER_LAGS:
            out[f"{col}_lag_{lag}"] = out[col].shift(lag)

    return out


def feature_groups() -> dict[str, list[str]]:
    """Mapping from feature-group name to the list of columns it contains."""
    lag_cols = [f"lag_{l}" for l in TARGET_LAGS]
    rolling_cols = (
        [f"roll_mean_{w}" for w in ROLL_MEAN_WINDOWS]
        + [f"roll_std_{w}" for w in ROLL_STD_WINDOWS]
    )
    measured_lag_cols = [
        f"{c}_lag_{l}" for c in config.EXOG_COLS for l in EXOG_LAGS
    ]
    measured_cols = list(config.EXOG_COLS)
    submeter_cols = list(config.SUBMETER_COLS)
    submeter_lag_cols = [
        f"{c}_lag_{l}" for c in config.SUBMETER_COLS for l in SUBMETER_LAGS
    ]
    return {
        "time": TIME_FEATURES,
        "lag": lag_cols,
        "rolling": rolling_cols,
        "measured_lag": measured_lag_cols,
        "measured": measured_cols,
        "submeter": submeter_cols,
        "submeter_lag": submeter_lag_cols,
    }


# Feature sets used in the experiments.
VARIANT_TRUE = ["time", "lag", "rolling", "measured_lag"]                # genuine forecast
VARIANT_CONDITIONAL = VARIANT_TRUE + ["measured"]                        # future measured vars
VARIANT_SUBMETER = VARIANT_CONDITIONAL + ["submeter"]                    # + sub-metering


def variant_columns(variant: list[str]) -> list[str]:
    groups = feature_groups()
    cols: list[str] = []
    for group in variant:
        cols.extend(groups[group])
    return cols


def feature_row_at(
    history: pd.DataFrame, timestamp: pd.Timestamp
) -> pd.DataFrame:
    """Compute the feature row for a single future timestamp.

    ``history`` must contain all measured columns up to (and including) the
    last observed hour; the target value at ``timestamp`` (if present) is
    ignored because lags and rolling statistics only use strictly past
    values.  A placeholder row is appended at ``timestamp`` and the standard
    builder is applied, guaranteeing train/serve consistency.
    """
    burn_in = max(max(TARGET_LAGS), max(ROLL_MEAN_WINDOWS)) + 5
    tail = history.tail(burn_in + 40).copy()
    if timestamp not in tail.index:
        row = pd.DataFrame(index=[timestamp], columns=history.columns, dtype=float)
        tail = pd.concat([tail, row])
    else:  # timestamp already exists (recursion appends predictions)
        tail = tail.loc[:timestamp]
    table = build_feature_table(tail)
    return table.loc[[timestamp]]
