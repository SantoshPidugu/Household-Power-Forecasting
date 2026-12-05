"""SARIMAX modelling: order selection, rolling forecasts, diagnostics.

Order selection follows the AIC likelihood method: all candidate
(p, d, q) combinations are fitted in a loop and the model with the lowest
AIC is selected (Box & Jenkins; Hyndman & Athanasopoulos, ch. 8-9).

Two stages are used to keep the search tractable:

1. seasonal stage: a handful of (P, D, Q, 24) candidates with (p,d,q)=(1,0,1);
2. non-seasonal stage: a grid over p, d, q with the best seasonal order.

Estimation uses the most recent year of hourly data with
``concentrate_scale=True`` (the innovation variance is profiled out of the
likelihood), which is applied uniformly so AIC values remain comparable.
"""
from __future__ import annotations

import gc
import itertools
import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAXResults

from household_power import config

SEASONAL_CANDIDATES = [
    (0, 0, 0, 24),
    (1, 0, 0, 24),
    (0, 1, 0, 24),
    (1, 1, 0, 24),
    (0, 1, 1, 24),
    (1, 1, 1, 24),
]

GRID_P = [0, 1, 2, 3]
GRID_D = [0, 1]
GRID_Q = [0, 1, 2, 3]


def grid_combinations(p_values=None, d_values=None, q_values=None):
    """All (p, d, q) combinations, in a deterministic order."""
    p_values = GRID_P if p_values is None else p_values
    d_values = GRID_D if d_values is None else d_values
    q_values = GRID_Q if q_values is None else q_values
    return list(itertools.product(p_values, d_values, q_values))


def estimation_window(y: pd.Series, origin: pd.Timestamp, days: int) -> pd.Series:
    """The ``days``-day slice of ``y`` ending at (and including) the origin."""
    return y.loc[origin - pd.Timedelta(hours=24 * days - 1) : origin]


def fit_sarimax(
    y: pd.Series,
    order: tuple,
    seasonal_order: tuple,
    exog: pd.DataFrame | None = None,
    maxiter: int = 150,
    start_params=None,
):
    """Fit a SARIMAX model with uniform settings across the whole study."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    model = SARIMAX(
        y,
        exog=exog,
        order=order,
        seasonal_order=seasonal_order,
        trend=None,
        enforce_stationarity=False,
        enforce_invertibility=False,
        concentrate_scale=True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if start_params is not None:
            res = model.fit(
                disp=False,
                maxiter=maxiter,
                start_params=start_params,
                low_memory=True,
            )
        else:
            res = model.fit(disp=False, maxiter=maxiter, low_memory=True)
    return res


def aic_of(y: pd.Series, order, seasonal_order, exog=None) -> tuple:
    """Fit and return (aic, bic, converged, seconds)."""
    import time

    t0 = time.time()
    try:
        res = fit_sarimax(y, order, seasonal_order, exog=exog)
        retvals = res.mle_retvals or {}
        return (
            float(res.aic),
            float(res.bic),
            bool(retvals.get("converged", False)),
            time.time() - t0,
        )
    except Exception:  # noqa: BLE001 - record failed fits
        return (np.nan, np.nan, False, time.time() - t0)


def rolling_sarimax_forecasts(
    y: pd.Series,
    origins: list,
    order: tuple,
    seasonal_order: tuple,
    exog_series: pd.DataFrame | None = None,
    exog_future_fn=None,
    window_days: int | None = None,
    alpha: float = 0.05,
    on_frame=None,
) -> list[pd.DataFrame]:
    """Rolling-origin daily-refit forecasts.

    At every origin the SARIMAX model is re-estimated by maximum likelihood
    on the most recent ``window_days`` of data (cold start), and the next
    ``HORIZON`` hours are forecast with 95% prediction intervals.
    Re-estimating from scratch each day is the protocol used throughout the
    study; it is also the most defensible choice operationally because the
    household's consumption level drifts and parameters were found to move
    meaningfully between weeks.

    ``exog_series`` is the exogenous regressor matrix aligned with ``y``
    (using only values available in the corresponding training rows);
    ``exog_future_fn(origin)`` returns the exogenous matrix for the 24
    forecast steps.

    ``on_frame(frame, index, origin)`` is an optional callback invoked after
    every origin (used for incremental saving).
    """
    from household_power.forecast_io import frame_from_forecast

    window_days = window_days or config.SARIMAX_ROLLING_WINDOW_DAYS
    frames = []

    for i, origin in enumerate(origins):
        y_win = estimation_window(y, origin, window_days)
        exog_train = (
            exog_series.reindex(y_win.index) if exog_series is not None else None
        )
        res = fit_sarimax(y_win, order, seasonal_order, exog=exog_train)

        exog_future = exog_future_fn(origin) if exog_future_fn is not None else None
        fc = res.get_forecast(steps=config.HORIZON, exog=exog_future)
        mean = np.asarray(fc.predicted_mean, dtype=float)
        ci = np.asarray(fc.conf_int(alpha=alpha), dtype=float)

        timestamps = pd.date_range(
            origin + pd.Timedelta(hours=1),
            periods=config.HORIZON,
            freq="h",
        )
        actual = y.reindex(timestamps)
        frame = frame_from_forecast(
            origin, mean, actual, lower=ci[:, 0], upper=ci[:, 1]
        )
        frames.append(frame)
        if on_frame is not None:
            on_frame(frame, i, origin)
        # Release the (memory-heavy) state-space results before the next
        # refit: statsmodels results objects retain full filter output.
        del res, fc
        gc.collect()
    return frames


# --------------------------------------------------------------------------- #
# Residual diagnostics                                                         #
# --------------------------------------------------------------------------- #
def residual_diagnostics(res: SARIMAXResults) -> dict:
    """Ljung-Box and normality tests on standardised residuals."""
    resid = np.asarray(res.resid)
    resid = resid[np.isfinite(resid)]
    lb = acorr_ljungbox(resid, lags=[24, 48, 168], return_df=True)
    return {
        "n_residuals": int(len(resid)),
        "resid_mean": float(np.mean(resid)),
        "resid_std": float(np.std(resid)),
        "ljung_box": {
            int(lag): {"stat": float(r["lb_stat"]), "p": float(r["lb_pvalue"])}
            for lag, r in lb.iterrows()
        },
        "jarque_bera_p": float(_jarque_bera_p(resid)),
    }


def _jarque_bera_p(x: np.ndarray) -> float:
    from scipy import stats

    stat, p = stats.jarque_bera(x)
    return p
