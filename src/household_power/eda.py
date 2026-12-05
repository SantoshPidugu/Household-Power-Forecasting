"""Exploratory data analysis: plots, decomposition and stationarity tests."""
from __future__ import annotations

import json
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import acf, adfuller, kpss, pacf

from household_power import config, plotting
from household_power.data import split_train_test


# --------------------------------------------------------------------------- #
# Stationarity                                                                 #
# --------------------------------------------------------------------------- #
def stationarity_tests(y: pd.Series) -> pd.DataFrame:
    """ADF and KPSS tests on the level and several differences.

    ADF null hypothesis: a unit root (non-stationary).
    KPSS null hypothesis: stationarity.  A series is considered stationary
    when ADF rejects and KPSS does not.
    """
    variants = {
        "level (no differencing)": y,
        "first difference (d=1)": y.diff().dropna(),
        "seasonal difference (D=1, m=24)": y.diff(24).dropna(),
        "seasonal + first difference (D=1, d=1)": y.diff(24).diff().dropna(),
    }
    rows = []
    for name, series in variants.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_stat, adf_p, *_ = adfuller(series, autolag="AIC")
            kpss_stat, kpss_p, *_ = kpss(series, regression="c", nlags="auto")
        conclusion = (
            "stationary"
            if (adf_p < 0.05 and kpss_p > 0.05)
            else ("non-stationary" if (adf_p > 0.05 and kpss_p < 0.05) else "ambiguous")
        )
        rows.append(
            {
                "series": name,
                "ADF_statistic": adf_stat,
                "ADF_p_value": adf_p,
                "KPSS_statistic": kpss_stat,
                "KPSS_p_value": kpss_p,
                "verdict": conclusion,
            }
        )
    return pd.DataFrame(rows)


def seasonal_strength(y: pd.Series, period: int, robust: bool = True) -> dict:
    """STL-based strength of seasonality (Hyndman & Athanasopoulos, 2021)."""
    stl = STL(y, period=period, robust=robust).fit()
    resid = stl.resid.to_numpy()
    seasonal = stl.seasonal.to_numpy()
    remainder = seasonal + resid
    var_r = np.nanvar(resid)
    var_sr = np.nanvar(remainder)
    strength = max(0.0, 1.0 - var_r / var_sr) if var_sr > 0 else 0.0
    trend = stl.trend.to_numpy()
    var_tr = np.nanvar(trend + resid)
    trend_strength = max(0.0, 1.0 - var_r / var_tr) if var_tr > 0 else 0.0
    return {
        "period": period,
        "seasonal_strength": float(strength),
        "trend_strength": float(trend_strength),
        "seasonal_amplitude": float(np.nanmax(seasonal) - np.nanmin(seasonal)),
    }


# --------------------------------------------------------------------------- #
# Figures                                                                      #
# --------------------------------------------------------------------------- #
def plot_timeseries_overview(hourly: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.2))

    daily = hourly[config.TARGET].resample("D").mean()
    gap_daily = hourly[config.GAP_FLAG_COL].resample("D").mean()

    ax = axes[0]
    ax.plot(daily.index, daily.values, color="#334155", linewidth=0.7)
    ax.fill_between(
        daily.index,
        daily.min(),
        daily.max(),
        where=gap_daily.values > 0.5,
        color="#F87171",
        alpha=0.25,
        label="days with >50% interpolated hours",
    )
    ax.set_title("Daily mean global active power, Dec 2006 - Nov 2010")
    ax.set_ylabel("kW (daily mean)")
    ax.legend(loc="upper right")

    ax = axes[1]
    zoom = hourly[config.TARGET].loc["2010-10-15":"2010-10-28"]
    ax.plot(zoom.index, zoom.values, color="#111111", linewidth=0.9)
    ax.set_title("Hourly global active power, last two weeks of training data")
    ax.set_ylabel("kW (hourly mean)")
    ax.set_xlabel("Date")

    return fig


def plot_seasonal_profiles(hourly: pd.DataFrame) -> plt.Figure:
    y = hourly[config.TARGET]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6))

    ax = axes[0, 0]
    prof = y.groupby(y.index.hour).agg(["mean", "std"])
    ax.plot(prof.index, prof["mean"], color="#2563EB", marker="o", markersize=3)
    ax.fill_between(prof.index, prof["mean"] - prof["std"], prof["mean"] + prof["std"], color="#2563EB", alpha=0.15)
    ax.set_title("Average daily cycle (mean +/- 1 sd)")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("kW")

    ax = axes[0, 1]
    dow_prof = y.groupby(y.index.dayofweek).mean()
    labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    ax.bar(dow_prof.index, dow_prof.values, color="#059669", alpha=0.85)
    ax.set_xticks(range(7), labels)
    ax.set_title("Average by day of week")
    ax.set_ylabel("kW")

    ax = axes[1, 0]
    pivot = y.groupby([y.index.dayofweek, y.index.hour]).mean().unstack()
    im = ax.imshow(
        pivot.values,
        aspect="auto",
        origin="lower",
        cmap="magma",
        extent=[0, 24, -0.5, 6.5],
    )
    ax.set_yticks(range(7), labels)
    ax.set_title("Mean consumption: hour x day of week")
    ax.set_xlabel("Hour of day")
    fig.colorbar(im, ax=ax, label="kW", shrink=0.85)

    ax = axes[1, 1]
    month_prof = y.groupby(y.index.month).mean()
    ax.bar(month_prof.index, month_prof.values, color="#D97706", alpha=0.85)
    ax.set_xticks(range(1, 13))
    ax.set_title("Average by month of year")
    ax.set_xlabel("Month")
    ax.set_ylabel("kW")

    return fig


def plot_stl(hourly: pd.DataFrame) -> plt.Figure:
    y = hourly[config.TARGET].loc["2010-09-27":"2010-11-25"]
    stl = STL(y, period=24, robust=True).fit()
    fig, axes = plt.subplots(4, 1, figsize=(10.5, 7.0), sharex=True)
    axes[0].plot(y.index, y.values, color="#111111", lw=0.8)
    axes[0].set_title("STL decomposition (period = 24 h) on eight weeks of data")
    axes[0].set_ylabel("Observed\nkW")
    axes[1].plot(y.index, stl.trend, color="#2563EB", lw=1.2)
    axes[1].set_ylabel("Trend\nkW")
    axes[2].plot(y.index, stl.seasonal, color="#059669", lw=0.8)
    axes[2].set_ylabel("Daily\nseasonal")
    axes[3].plot(y.index, stl.resid, color="#B45309", lw=0.6)
    axes[3].axhline(0, color="#9CA3AF", lw=0.7, ls="--")
    axes[3].set_ylabel("Remainder\nkW")
    axes[3].set_xlabel("Date")
    return fig


def plot_acf_pacf(y: pd.Series) -> plt.Figure:
    n = len(y)
    acf_vals = acf(y, nlags=200, fft=True)
    pacf_vals = pacf(y, nlags=48)
    band = 1.96 / np.sqrt(n)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for ax, vals, title, lags in (
        (axes[0], acf_vals, "ACF of hourly series (lags 0-200)", range(len(acf_vals))),
        (axes[1], pacf_vals, "PACF of hourly series (lags 0-48)", range(len(pacf_vals))),
    ):
        ax.vlines(lags, 0, vals, color="#2563EB", lw=1.6)
        ax.axhline(0, color="#111111", lw=0.8)
        ax.axhspan(-band, band, color="#9CA3AF", alpha=0.25, label="95% white-noise band")
        for multiple in (24, 48, 72, 96, 120, 144, 168):
            if multiple <= max(lags):
                ax.axvline(multiple, color="#F59E0B", lw=0.6, alpha=0.6)
        ax.set_title(title)
        ax.set_xlabel("Lag (hours)")
        ax.set_ylim(-1.05, 1.05)
    axes[0].set_ylabel("Autocorrelation")
    axes[1].set_ylabel("Partial autocorrelation")
    axes[0].legend(loc="upper right")
    return fig


def plot_distribution(hourly: pd.DataFrame) -> plt.Figure:
    y = hourly[config.TARGET]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.4))
    ax = axes[0]
    ax.hist(y, bins=80, color="#2563EB", alpha=0.85, density=True)
    ax.axvline(y.mean(), color="#DC2626", lw=1.4, label=f"mean = {y.mean():.2f} kW")
    ax.axvline(y.median(), color="#D97706", lw=1.4, ls="--", label=f"median = {y.median():.2f} kW")
    ax.set_title("Distribution of hourly global active power")
    ax.set_xlabel("kW")
    ax.set_ylabel("Density")
    ax.legend()

    ax = axes[1]
    by_year = [y.loc[str(year)].dropna().values for year in range(2007, 2011)]
    ax.boxplot(by_year, tick_labels=[str(year) for year in range(2007, 2011)], showfliers=False, patch_artist=True)
    ax.set_title("Distribution by year")
    ax.set_ylabel("kW")
    return fig


# --------------------------------------------------------------------------- #
# Orchestrator                                                                 #
# --------------------------------------------------------------------------- #
def run_eda(hourly: pd.DataFrame) -> dict:
    """Produce all EDA figures and the summary statistics file."""
    plotting.set_style()
    train, _ = split_train_test(hourly)

    # Modelled window (two years before the test period) for formal tests.
    y2y = train.iloc[-24 * config.SARIMAX_TRAIN_WINDOW_DAYS :]

    stat_table = stationarity_tests(y2y)
    stat_table.to_csv(config.METRICS_DIR / "stationarity_tests.csv", index=False)

    strengths = {
        "daily": seasonal_strength(train.iloc[-24 * 365 :], period=24),
        "weekly": seasonal_strength(train.iloc[-24 * 91 :], period=168),
    }

    plotting.save(plot_timeseries_overview(hourly), "eda_timeseries_overview")
    plotting.save(plot_seasonal_profiles(hourly), "eda_seasonal_profiles")
    plotting.save(plot_stl(hourly), "eda_stl_decomposition")
    plotting.save(plot_acf_pacf(train), "eda_acf_pacf")
    plotting.save(plot_distribution(hourly), "eda_distribution")

    y = train
    summary = {
        "series_start": str(y.index.min()),
        "series_end": str(y.index.max()),
        "n_hours_train": int(len(y)),
        "mean_kw": float(y.mean()),
        "std_kw": float(y.std()),
        "min_kw": float(y.min()),
        "max_kw": float(y.max()),
        "median_kw": float(y.median()),
        "quantiles_kw": {q: float(v) for q, v in y.quantile([0.01, 0.25, 0.75, 0.99]).items()},
        "pct_hours_below_0.2kw": float((y < 0.2).mean() * 100),
        "weekend_mean_kw": float(y[y.index.dayofweek >= 5].mean()),
        "weekday_mean_kw": float(y[y.index.dayofweek < 5].mean()),
        "night_mean_00_06_kw": float(y[(y.index.hour >= 0) & (y.index.hour < 6)].mean()),
        "evening_mean_18_22_kw": float(y[(y.index.hour >= 18) & (y.index.hour < 22)].mean()),
        "peak_hours_by_mean": y.groupby(y.index.hour).mean().nlargest(3).round(3).to_dict(),
        "quiet_hours_by_mean": y.groupby(y.index.hour).mean().nsmallest(3).round(3).to_dict(),
        "seasonal_strength": strengths,
        "stationarity_tests": stat_table.to_dict(orient="records"),
    }
    with open(config.METRICS_DIR / "eda_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    return summary
