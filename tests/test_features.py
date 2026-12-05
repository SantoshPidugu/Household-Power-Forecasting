"""Tests that the feature builder cannot leak future target values."""
import numpy as np
import pandas as pd

from household_power import config, features


def _data(n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(7)
    idx = pd.date_range("2020-01-01", periods=n, freq="h")
    return pd.DataFrame(
        {
            config.TARGET: rng.normal(1.0, 0.3, n),
            "Global_reactive_power": rng.normal(0.1, 0.02, n),
            "Voltage": rng.normal(240, 1, n),
            "Global_intensity": rng.normal(4.0, 1.0, n),
            "Sub_metering_1": rng.normal(1, 0.5, n),
            "Sub_metering_2": rng.normal(2, 0.5, n),
            "Sub_metering_3": rng.normal(10, 3, n),
        },
        index=idx,
    )


def test_lag_features_use_only_past_values():
    table = features.build_feature_table(_data())
    for lag in features.TARGET_LAGS:
        col = f"lag_{lag}"
        assert np.allclose(
            table[col].to_numpy()[lag:],
            table[config.TARGET].to_numpy()[:-lag],
        )


def test_rolling_features_are_shifted():
    table = features.build_feature_table(_data())
    shifted = table[config.TARGET].shift(1)
    for w in features.ROLL_MEAN_WINDOWS:
        assert np.allclose(
            table[f"roll_mean_{w}"].to_numpy()[w:],
            shifted.rolling(w).mean().to_numpy()[w:],
        )


def test_covariate_lags_are_at_least_the_horizon():
    # Recursive multi-step forecasting cannot supply covariate lags shorter
    # than the horizon, so the builder must not create them.
    assert min(features.EXOG_LAGS) >= 24
    assert min(features.SUBMETER_LAGS) >= 24


def test_variant_columns_are_known_groups():
    for variant in (features.VARIANT_TRUE, features.VARIANT_CONDITIONAL, features.VARIANT_SUBMETER):
        cols = features.variant_columns(variant)
        assert len(cols) == len(set(cols))
        assert all(c not in features.feature_groups()["measured"] for c in cols) or (
            "measured" in variant
        )


def test_feature_row_at_matches_table_row():
    """Train/serve consistency: the single-row serving path computes exactly
    the same features as the batch builder."""
    data = _data(400)
    table = features.build_feature_table(data)
    t = data.index[350]
    row = features.feature_row_at(data.loc[:t], t)
    common = [c for c in row.columns if c in table.columns]
    left = row.loc[t, common].astype(float)
    right = table.loc[t, common].astype(float)
    mask = left.notna() & right.notna()
    assert np.allclose(left[mask], right[mask])


def test_future_placeholder_row_has_no_future_target():
    """Building features for a future hour must not read the target at or
    after that hour (the history holds NaN there)."""
    data = _data(400)
    t = data.index[-1] + pd.Timedelta(hours=1)
    row = features.feature_row_at(data, t)
    assert row.loc[t, "lag_1"] == data[config.TARGET].iloc[-1]
