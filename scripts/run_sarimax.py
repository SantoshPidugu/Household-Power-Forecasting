"""Rolling-origin SARIMAX forecasts with three exogenous variants.

Variants
--------
sarima          : target only (true forecast)
exog_lag        : lag-24 exogenous variables  -> genuinely known at origin
                  (true forecast)
exog_future     : realised future exogenous variables from the test set
                  (CONDITIONAL forecast, flagged in all outputs)

The script is chunkable:  --start/--end select a range of daily origins.

Usage:
  python scripts/run_sarimax.py --variant sarima
  python scripts/run_sarimax.py --variant exog_lag --start 0 --end 14
  python scripts/run_sarimax.py --variant exog_future
  python scripts/run_sarimax.py --diagnostics     # residual analysis figures
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from household_power import config  # noqa: E402
from household_power.data import load_hourly, rolling_origins, split_train_test  # noqa: E402
from household_power.forecast_io import load_forecasts, save_forecasts  # noqa: E402
from household_power.models import sarimax_model as smx  # noqa: E402

SELECTED_PATH = config.MODEL_SELECTION_DIR / "sarimax_selected.json"
SELECTED_EXOG_PATH = config.MODEL_SELECTION_DIR / "sarimax_exog_selected.json"


def load_selected(variant: str = "sarima") -> tuple:
    """Orders for a variant: the target-only grid for ``sarima`` and the
    exogenous mini-grid for the two SARIMAX variants (orders are re-selected
    when regressors are added; both exog variants share one order so that
    only the covariate information differs between them)."""
    path = SELECTED_PATH if variant == "sarima" else SELECTED_EXOG_PATH
    with open(path) as fh:
        sel = json.load(fh)
    return tuple(sel["order"]), tuple(sel["seasonal_order"])


def make_exog_parts(hourly: pd.DataFrame, variant: str):
    """Return (exog_series, exog_future_fn) for an exogenous variant.

    exog_lag    : lag-24 exogenous regressors.  Their future values are
                  yesterday's measurements, genuinely known at the origin,
                  so this variant produces a true forecast.
    exog_future : realised future values of the measured variables, taken
                  from the test set.  This is a CONDITIONAL forecast and is
                  flagged as such everywhere in the outputs.
    """
    exog = hourly[config.EXOG_COLS].astype(float)
    exog_lag = exog.shift(24)  # yesterday's values, known at the origin

    if variant == "exog_lag":
        series = exog_lag
    elif variant == "exog_future":
        series = exog
    else:
        raise ValueError(variant)

    def future_fn(origin):
        future = pd.date_range(
            origin + pd.Timedelta(hours=1), periods=config.HORIZON, freq="h"
        )
        return series.reindex(future)

    return series, future_fn


def run_variant(variant: str, start: int, end: int) -> None:
    hourly = load_hourly()
    y = hourly[config.TARGET].astype(float)
    y = y.loc[: pd.Timestamp(config.SERIES_END)]
    origins = rolling_origins(y)
    end = end if end is not None else len(origins)
    order, seasonal = load_selected(variant)
    print(f"variant={variant} order={order} seasonal={seasonal}", flush=True)

    if variant == "sarima":
        exog_series, future_fn = None, None
    else:
        exog_series, future_fn = make_exog_parts(hourly, variant)

    name = {
        "sarima": "sarima",
        "exog_lag": "sarimax_exog_lag",
        "exog_future": "sarimax_exog_future",
    }[variant]
    path = config.FORECAST_DIR / f"{name}.csv"

    existing = None
    done_origins = set()
    if path.exists():
        existing = load_forecasts(name)
        done_origins = set(existing["origin"])

    new_frames: list[pd.DataFrame] = []

    def save_partial(frame, idx, origin) -> None:
        new_frames.append(frame)
        all_frames = list(new_frames)
        if existing is not None and len(done_origins) > 0:
            new_origins = {f["origin"].iloc[0] for f in new_frames}
            keep = existing[~existing["origin"].isin(new_origins)]
            if len(keep):
                all_frames = [keep] + all_frames
        df = pd.concat(all_frames, ignore_index=True)
        df.to_csv(path, index=False)
        print(f"  saved origin {start + idx} ({origin}), {len(df)} rows", flush=True)

    smx.rolling_sarimax_forecasts(
        y,
        origins[start:end],
        order,
        seasonal,
        exog_series=exog_series,
        exog_future_fn=future_fn,
        on_frame=save_partial,
    )

    print(f"variant {variant} complete", flush=True)


def diagnostics() -> None:
    """Residual analysis of the selected model fit at the first origin."""
    import matplotlib.pyplot as plt
    from statsmodels.graphics.tsaplots import plot_acf
    from statsmodels.graphics.gofplots import qqplot

    from household_power import plotting

    plotting.set_style()
    hourly = load_hourly()
    y = hourly[config.TARGET].astype(float)
    y = y.loc[: pd.Timestamp(config.SERIES_END)]
    origins = rolling_origins(y)
    order, seasonal = load_selected()

    origin = origins[0]
    y_win = smx.estimation_window(y, origin, config.SARIMAX_ROLLING_WINDOW_DAYS)
    res = smx.fit_sarimax(y_win, order, seasonal)

    diag = smx.residual_diagnostics(res)
    diag["order"] = list(order)
    diag["seasonal_order"] = list(seasonal)
    diag["aic"] = float(res.aic)
    diag["bic"] = float(res.bic)
    with open(config.MODEL_SELECTION_DIR / "sarima_diagnostics.json", "w") as fh:
        json.dump(diag, fh, indent=2)

    resid = pd.Series(np.asarray(res.resid), index=y_win.index)

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.4))
    ax = axes[0, 0]
    ax.plot(resid.index, resid.values, color="#B45309", lw=0.5)
    ax.axhline(0, color="#111111", lw=0.8)
    ax.set_title("SARIMA residuals over the estimation window")
    ax.set_ylabel("kW")

    ax = axes[0, 1]
    plot_acf(resid, lags=72, ax=ax, title="Residual ACF (lags 0-72)", color="#2563EB", vlines_kwargs={"colors": "#2563EB"})
    ax.set_xlabel("Lag (hours)")

    ax = axes[1, 0]
    ax.hist(resid.values, bins=60, color="#2563EB", alpha=0.85, density=True)
    xs = np.linspace(resid.min(), resid.max(), 300)
    ax.plot(
        xs,
        1 / (resid.std() * np.sqrt(2 * np.pi)) * np.exp(-0.5 * ((xs - resid.mean()) / resid.std()) ** 2),
        color="#DC2626",
        lw=1.4,
        label="normal fit",
    )
    ax.set_title("Residual distribution vs normal")
    ax.set_xlabel("kW")
    ax.legend()

    ax = axes[1, 1]
    qqplot(resid, line="s", ax=ax, color="#059669", markersize=1.5)
    ax.set_title("Residual normal Q-Q plot")

    plotting.save(fig, "sarima_residual_diagnostics")
    pd.DataFrame({"resid": resid}).to_csv(
        config.MODEL_SELECTION_DIR / "sarima_residuals.csv"
    )
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["sarima", "exog_lag", "exog_future"])
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--diagnostics", action="store_true")
    args = parser.parse_args()

    if args.diagnostics:
        diagnostics()
    else:
        run_variant(args.variant, args.start, args.end)
