"""Model comparison: metrics, significance tests, diagnostics and figures.

All models are evaluated on the same 672 hourly test points (28 daily
origins x 24 h).  ``kind`` separates genuine forecasts from *conditional*
forecasts that use realised future covariates.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import acf

from household_power import config, evaluation, plotting
from household_power.data import split_train_test
from household_power.forecast_io import available_models, load_forecasts

KIND = {
    "mean": "benchmark",
    "naive": "benchmark",
    "seasonal_naive_daily": "benchmark",
    "seasonal_naive_weekly": "benchmark",
    "drift": "benchmark",
    "sarima": "true forecast",
    "sarimax_exog_lag": "true forecast",
    "sarimax_exog_future": "conditional",
    "xgb": "true forecast",
    "lgbm": "true forecast",
    "rf": "true forecast",
    "xgb_conditional": "conditional",
    "xgb_submeter": "conditional",
    "chronos": "true forecast",
}

MAIN_MODELS = [
    "seasonal_naive_daily",
    "sarima",
    "sarimax_exog_lag",
    "xgb",
    "chronos",
]


def load_all_forecasts() -> dict[str, pd.DataFrame]:
    return {name: load_forecasts(name) for name in available_models()}


def mase_scale() -> float:
    from household_power.data import load_hourly

    hourly = load_hourly()
    train, _ = split_train_test(hourly)
    return evaluation.mase_scale(train)


def metrics_table(forecasts: dict[str, pd.DataFrame], scale: float) -> pd.DataFrame:
    rows = []
    for name, df in forecasts.items():
        if len(df) != config.TEST_STEPS:
            print(f"WARNING: {name} has {len(df)} rows (expected {config.TEST_STEPS})")
        rows.append(
            evaluation.evaluate(
                name, df["actual"], df["forecast"], scale, kind=KIND.get(name, "?")
            )
        )
    table = pd.DataFrame(rows)

    bench = table[table["kind"] == "benchmark"]
    best_bench = bench.sort_values("MAE").iloc[0]["model"]
    table["rmse_skill_vs_best_benchmark"] = 1 - table["RMSE"] / table.loc[
        table["model"] == best_bench, "RMSE"
    ].values[0]
    table["mae_skill_vs_best_benchmark"] = 1 - table["MAE"] / table.loc[
        table["model"] == best_bench, "MAE"
    ].values[0]
    return table.sort_values("MAE").reset_index(drop=True)


def dm_table(forecasts: dict[str, pd.DataFrame], benchmark: str) -> pd.DataFrame:
    """Diebold-Mariano tests (squared loss, HAC lag 23) vs a benchmark."""
    base = forecasts[benchmark].sort_values(["origin", "horizon"])
    e_base = (base["forecast"] - base["actual"]).to_numpy()
    rows = []
    for name, df in forecasts.items():
        if name == benchmark:
            continue
        df = df.sort_values(["origin", "horizon"])
        e_model = (df["forecast"] - df["actual"]).to_numpy()
        res = evaluation.diebold_mariano(e_model, e_base, loss="squared", h=config.HORIZON)
        rows.append(
            {
                "model": name,
                "kind": KIND.get(name, "?"),
                "vs_benchmark": benchmark,
                "dm_statistic": res["dm_statistic"],
                "p_value": res["p_value"],
                "mean_sq_err_diff": res["mean_loss_diff"],
                "significant_5pct": res["p_value"] < 0.05,
            }
        )
    return pd.DataFrame(rows)


def coverage_table(forecasts: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in forecasts.items():
        if df["lower"].isna().all():
            continue
        inside = (df["actual"] >= df["lower"]) & (df["actual"] <= df["upper"])
        nominal = 0.95 if name.startswith("sarima") else 0.80
        rows.append(
            {
                "model": name,
                "interval": f"{nominal:.0%}",
                "nominal_coverage": nominal,
                "empirical_coverage": float(inside.mean()),
                "mean_interval_width_kw": float((df["upper"] - df["lower"]).mean()),
            }
        )
    return pd.DataFrame(rows)


def horizon_curves(forecasts: dict[str, pd.DataFrame], models: list[str]) -> pd.DataFrame:
    """RMSE and MAE per horizon step (h = 1..24) for the given models."""
    frames = []
    for name in models:
        df = forecasts[name].copy()
        df["abs_err"] = (df["forecast"] - df["actual"]).abs()
        df["sq_err"] = (df["forecast"] - df["actual"]) ** 2
        grouped = df.groupby("horizon").agg(
            RMSE=("sq_err", lambda s: float(np.sqrt(s.mean()))),
            MAE=("abs_err", "mean"),
        )
        grouped = grouped.reset_index()
        grouped.insert(0, "model", name)
        frames.append(grouped)
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# Figures                                                                      #
# --------------------------------------------------------------------------- #
def plot_forecast_comparison(forecasts, hourly) -> plt.Figure:
    y = hourly[config.TARGET].loc[: pd.Timestamp(config.SERIES_END)]
    train, test = split_train_test(hourly)

    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2), sharex=False)

    ax = axes[0]
    ax.plot(test.index, test.values, color="black", lw=1.1, label="Actual (test)")
    ax.plot(
        train.tail(14 * 24).index,
        train.tail(14 * 24).values,
        color="#9CA3AF",
        lw=0.7,
        label="Actual (last 14 days of training)",
    )
    for name in ["mean", "seasonal_naive_daily", "sarima", "xgb", "chronos"]:
        df = forecasts[name].sort_values("datetime")
        ax.plot(
            df["datetime"],
            df["forecast"],
            color=plotting.model_color(name),
            lw=0.8,
            alpha=0.85,
            label=plotting.model_label(name),
        )
    ax.set_title("Rolling 24-hour-ahead forecasts over the 28-day test period")
    ax.set_ylabel("kW")
    ax.legend(ncol=2, loc="upper right")

    ax = axes[1]
    zoom_start = test.index[-96]
    ax.plot(
        test.loc[zoom_start:].index,
        test.loc[zoom_start:].values,
        color="black",
        lw=1.6,
        label="Actual",
    )
    for name in MAIN_MODELS + ["seasonal_naive_weekly", "sarimax_exog_lag"]:
        df = forecasts[name].sort_values("datetime")
        df = df.set_index("datetime").loc[zoom_start:]
        ax.plot(
            df.index,
            df["forecast"],
            color=plotting.model_color(name),
            lw=1.0,
            alpha=0.9,
            label=plotting.model_label(name),
        )
    sar = (
        forecasts["sarima"]
        .sort_values("datetime")
        .set_index("datetime")
        .loc[zoom_start:]
    )
    ax.fill_between(
        sar.index,
        sar["lower"],
        sar["upper"],
        color=plotting.model_color("sarima"),
        alpha=0.15,
        label="SARIMA 95% interval",
    )
    ax.set_title("Final four days of the test period (hourly detail)")
    ax.set_ylabel("kW")
    ax.set_xlabel("Date")
    ax.legend(ncol=2, loc="upper right")
    return fig


def plot_horizon_rmse(curves: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    for name, group in curves.groupby("model"):
        ax.plot(
            group["horizon"],
            group["RMSE"],
            marker="o",
            markersize=3,
            lw=1.2,
            color=plotting.model_color(name),
            label=plotting.model_label(name),
        )
    ax.set_title("RMSE by forecast horizon (h = 1 .. 24)")
    ax.set_xlabel("Forecast horizon (hours ahead)")
    ax.set_ylabel("RMSE (kW)")
    ax.set_xticks(range(2, 25, 2))
    ax.legend(ncol=2)
    return fig


def plot_error_diagnostics(forecasts, models: list[str]) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))

    ax = axes[0]
    band = 1.96 / np.sqrt(config.TEST_STEPS)
    for name in models:
        df = forecasts[name].sort_values(["origin", "horizon"])
        errors = (df["forecast"] - df["actual"]).to_numpy()
        vals = acf(errors, nlags=48, fft=True)
        ax.vlines(
            range(len(vals)),
            0,
            vals,
            color=plotting.model_color(name),
            lw=1.4,
            label=plotting.model_label(name),
        )
    ax.axhline(0, color="black", lw=0.8)
    ax.axhspan(-band, band, color="#9CA3AF", alpha=0.25, label="95% white-noise band")
    ax.set_title("Autocorrelation of forecast errors")
    ax.set_xlabel("Lag (hours)")
    ax.set_ylabel("ACF")
    ax.set_ylim(-0.35, 0.7)
    ax.legend()

    ax = axes[1]
    width = 0.25
    hours = np.arange(24)
    for j, name in enumerate(models):
        df = forecasts[name]
        mae_by_hour = (
            (df["forecast"] - df["actual"]).abs().groupby(df["datetime"].dt.hour).mean()
        )
        ax.bar(
            hours + (j - 1) * width,
            mae_by_hour.values,
            width=width,
            color=plotting.model_color(name),
            alpha=0.85,
            label=plotting.model_label(name),
        )
    ax.set_title("MAE by hour of day")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("MAE (kW)")
    ax.legend()
    return fig


def summarise(forecasts, table: pd.DataFrame, dm: pd.DataFrame, coverage: pd.DataFrame) -> dict:
    bench = table[table["kind"] == "benchmark"]
    best = bench.sort_values("MAE").iloc[0]
    out = {
        "n_models": len(table),
        "best_benchmark_by_mae": best["model"],
        "best_benchmark_mae": float(best["MAE"]),
        "best_benchmark_rmse": float(best["RMSE"]),
        "best_benchmark_mase": float(best["MASE"]),
        "best_overall_model_by_mae": table.iloc[0]["model"],
        "best_overall_mae": float(table.iloc[0]["MAE"]),
        "best_true_model_by_mae": table[table["kind"] == "true forecast"]
        .sort_values("MAE")
        .iloc[0]["model"],
        "dm_vs_best_benchmark": {
            r["model"]: {"p": float(r["p_value"]), "sig": bool(r["significant_5pct"])}
            for _, r in dm.iterrows()
        },
        "coverage": coverage.to_dict(orient="records"),
    }
    return out
