"""Tests for the evaluation metrics and the Diebold-Mariano test."""
import numpy as np
import pandas as pd

from household_power import config, evaluation


def test_mase_is_zero_for_perfect_forecast():
    y = pd.Series(np.random.default_rng(0).normal(1, 0.5, 500))
    scale = evaluation.mase_scale(y)
    assert evaluation.mase(y, y, scale) == 0.0


def test_mae_rmse_bias_on_known_values():
    y = np.array([1.0, 2.0, 3.0])
    f = np.array([2.0, 2.0, 4.0])
    assert evaluation.mae(y, f) == np.mean([1, 0, 1])
    assert evaluation.rmse(y, f) == np.sqrt(np.mean([1, 0, 1]))
    assert evaluation.bias(y, f) == np.mean([1, 0, 1])


def test_mase_scale_uses_daily_seasonal_differences():
    # y increases by exactly 2 every 2 steps: |y_t - y_{t-2}| = 2 for all t.
    y = pd.Series(np.repeat(2 * np.arange(100, dtype=float), 2) + 1)
    scale = evaluation.mase_scale(y, seasonality=2)
    assert abs(scale - 2.0) < 1e-12


def test_mase_denominator_in_sample_naive_error():
    y = np.arange(48, dtype=float)
    f = y + 2.0
    assert evaluation.mase(y, f, scale=2.0) == 1.0


def test_dm_identical_errors_are_not_significant():
    rng = np.random.default_rng(1)
    e = rng.normal(0, 0.5, 672)
    res = evaluation.diebold_mariano(e, e.copy(), loss="squared", h=24)
    assert abs(res["dm_statistic"]) < 1e-8
    assert res["p_value"] > 0.9


def test_dm_constant_shift_is_significant():
    rng = np.random.default_rng(2)
    e1 = rng.normal(0, 0.5, 672)
    e2 = e1 + 0.3  # uniformly larger squared loss
    res = evaluation.diebold_mariano(e1, e2, loss="squared", h=24)
    assert res["dm_statistic"] < 0  # e1 has smaller loss
    assert res["p_value"] < 0.05


def test_horizon_metrics_shape_and_values():
    n_origins, h = 5, config.HORIZON
    df = pd.DataFrame(
        {
            "horizon": np.tile(np.arange(1, h + 1), n_origins),
            "forecast": np.ones(n_origins * h),
            "actual": np.zeros(n_origins * h),
        }
    )
    out = evaluation.horizon_metrics(df)
    assert len(out) == h
    assert (out["horizon"] == np.arange(1, h + 1)).all()
    assert np.allclose(out["MAE"], 1.0)
    assert np.allclose(out["RMSE"], 1.0)
