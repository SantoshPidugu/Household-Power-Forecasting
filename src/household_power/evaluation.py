"""Forecast evaluation: accuracy metrics and the Diebold-Mariano test.

All models are evaluated on the same 672 hourly test points produced by 28
non-overlapping daily 24-hour-ahead forecast blocks, so the metrics below
are directly comparable across models.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from household_power import config


# --------------------------------------------------------------------------- #
# Point accuracy metrics                                                       #
# --------------------------------------------------------------------------- #
def mae(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def rmse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    diff = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.sqrt(np.mean(diff**2)))


def bias(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Mean signed error (forecast minus actual), in kilowatts."""
    return float(np.mean(np.asarray(y_pred) - np.asarray(y_true)))


def smape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask = denom > 0
    return float(100 * np.mean(np.abs(y_true - y_pred)[mask] / denom[mask]))


def mase_scale(y_train: pd.Series, seasonality: int = config.DAILY_PERIOD) -> float:
    """In-sample mean absolute seasonal-naive error (the MASE denominator)."""
    y = pd.Series(y_train).astype(float)
    scale = float(np.mean(np.abs(y.iloc[seasonality:].values - y.iloc[:-seasonality].values)))
    return scale


def mase(y_true, y_pred, scale: float) -> float:
    if scale == 0:
        return float("nan")
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))) / scale)


def evaluate(name: str, y_true, y_pred, scale: float, kind: str = "benchmark") -> dict:
    return {
        "model": name,
        "kind": kind,
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MASE": mase(y_true, y_pred, scale),
        "Bias": bias(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
    }


# --------------------------------------------------------------------------- #
# Diebold-Mariano test with HAC variance and the Harvey small-sample correction #
# --------------------------------------------------------------------------- #
def diebold_mariano(
    errors_1: np.ndarray,
    errors_2: np.ndarray,
    loss: str = "squared",
    h: int = config.HORIZON,
) -> dict:
    """Compare predictive accuracy of two forecasters.

    Null hypothesis: equal expected loss.  The loss differential is scaled by
    a Newey-West (Bartlett) HAC estimator with truncation lag ``h - 1``
    because the daily forecast blocks are 24 hours long.  The Harvey (1997)
    small-sample correction is applied to the statistic, which is then
    referred to a standard normal.

    Parameters
    ----------
    errors_1, errors_2 : aligned forecast errors (forecast - actual).
    loss : "squared" or "absolute".
    h   : forecast horizon (blocks of h consecutive errors share one origin).

    Returns
    -------
    dict with statistic, p-value and mean loss differential.
    """
    e1 = np.asarray(errors_1, dtype=float)
    e2 = np.asarray(errors_2, dtype=float)
    if e1.shape != e2.shape:
        raise ValueError("error arrays must be aligned")
    n = len(e1)
    if n < 3 * h:
        # Too few observations for a meaningful HAC estimate.
        pass

    l1 = e1**2 if loss == "squared" else np.abs(e1)
    l2 = e2**2 if loss == "squared" else np.abs(e2)
    d = l1 - l2
    dbar = float(np.mean(d))
    dc = d - dbar

    lag = max(h - 1, 1)
    gamma = [float(np.mean(dc**2))]
    for k in range(1, min(lag, n - 1) + 1):
        gamma.append(float(np.mean(dc[:-k] * dc[k:])))

    var_dbar = gamma[0] / n
    for k in range(1, len(gamma)):
        w = 1.0 - k / (lag + 1.0)  # Bartlett weight
        var_dbar += 2.0 * w * gamma[k] / n

    if var_dbar <= 0:
        var_dbar = np.finfo(float).eps

    stat = dbar / np.sqrt(var_dbar)
    # Harvey's small-sample correction.
    c = np.sqrt((n + 1.0 - 2.0 * h + (h * (h - 1.0)) / n) / n)
    stat = float(stat * c)
    pvalue = float(2.0 * stats.norm.sf(abs(stat)))

    return {
        "dm_statistic": stat,
        "p_value": pvalue,
        "mean_loss_diff": dbar,
        "n": n,
    }


def horizon_metrics(errors_by_h: pd.DataFrame) -> pd.DataFrame:
    """RMSE and MAE per horizon step (h = 1..24) from a long error table."""
    df = errors_by_h.copy()
    df["abs_err"] = (df["forecast"] - df["actual"]).abs()
    df["sq_err"] = (df["forecast"] - df["actual"]) ** 2
    grouped = df.groupby("horizon").agg(
        RMSE=("sq_err", lambda s: float(np.sqrt(s.mean()))),
        MAE=("abs_err", "mean"),
    )
    return grouped.reset_index()
