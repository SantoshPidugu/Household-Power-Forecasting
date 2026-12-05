"""Out-of-sample illustration: forecast the day *after* the modelling series.

The modelling series ends on 2010-11-25 23:00.  The raw data continue into
2010-11-26 (until 21:02), so we can issue a genuine forecast for a day that
was never used anywhere in the analysis - not for training, model selection
or evaluation - and compare it with the measurements collected afterwards.

Usage:  python scripts/run_oos_forecast.py [--model-path PATH]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from household_power import config, evaluation, features, plotting  # noqa: E402
from household_power.data import load_hourly  # noqa: E402
from household_power.models import sarimax_model as smx  # noqa: E402
from household_power.models.benchmarks import benchmark_forecast  # noqa: E402

ORIGIN = pd.Timestamp("2010-11-25 23:00:00")


def main(model_path: str | None) -> None:
    plotting.set_style()
    hourly_full = load_hourly(full=True)
    y = hourly_full[config.TARGET].astype(float)
    history = y.loc[:ORIGIN]
    actual = y.loc["2010-11-26"]  # 22 real measurements (00:00 - 21:00)

    forecasts: dict[str, pd.Series] = {}
    intervals: dict[str, pd.DataFrame] = {}

    # --- benchmark ------------------------------------------------------- #
    snaive = benchmark_forecast("seasonal_naive_daily", history, config.HORIZON)
    idx = pd.date_range("2010-11-26", periods=config.HORIZON, freq="h")
    forecasts["seasonal_naive_daily"] = pd.Series(snaive, index=idx)

    # --- SARIMA (refit on the last 365 days ending at the origin) --------- #
    import gc

    order, seasonal = (3, 1, 3), (0, 1, 1, 24)
    y_win = smx.estimation_window(y.loc[:ORIGIN], ORIGIN, config.SARIMAX_ROLLING_WINDOW_DAYS)
    res = smx.fit_sarimax(y_win, order, seasonal)
    fc = res.get_forecast(steps=config.HORIZON)
    forecasts["sarima"] = pd.Series(
        np.asarray(fc.predicted_mean, dtype=float), index=idx
    )
    ci = np.asarray(fc.conf_int(alpha=0.05), dtype=float)
    intervals["sarima"] = pd.DataFrame(
        {"lower": ci[:, 0], "upper": ci[:, 1]}, index=idx
    )
    # Release the (memory-heavy) state-space object before loading torch.
    del res, fc
    gc.collect()

    # --- XGBoost (trained model, recursive) -------------------------------- #
    import xgboost as xgb

    model = xgb.XGBRegressor()
    model.load_model(config.MODEL_OBJECT_DIR / "xgb_model.json")
    cols = features.variant_columns(features.VARIANT_TRUE)
    from household_power.models.feature_models import recursive_forecast

    xgb_pred = recursive_forecast(model, hourly_full.loc[:ORIGIN], ORIGIN, cols)
    forecasts["xgb"] = pd.Series(xgb_pred, index=idx)

    # --- Chronos (zero-shot) ---------------------------------------------- #
    try:
        from household_power.models import foundation

        pipe, source = foundation.load_pipeline(model_path)
        context = history.tail(config.CHRONOS_CONTEXT).to_numpy()
        med, q10, q90, secs = foundation.chronos_forecast(pipe, context)
        forecasts["chronos"] = pd.Series(med, index=idx)
        intervals["chronos"] = pd.DataFrame(
            {"lower": q10, "upper": q90}, index=idx
        )
    except Exception as exc:  # noqa: BLE001
        print("Chronos unavailable for the OOS illustration:", exc)
        source = None

    # --- evaluation on the 22 available hours ----------------------------- #
    n_obs = len(actual)
    rows = []
    for name, fc_series in forecasts.items():
        common = fc_series.loc[actual.index]
        rows.append(
            evaluation.evaluate(
                name, actual.values, common.values, np.nan, kind="oos illustration"
            )
        )
    oos = pd.DataFrame(rows).sort_values("MAE")
    oos["n_hours_evaluated"] = n_obs
    oos.to_csv(config.METRICS_DIR / "oos_nov26.csv", index=False)

    # --- figure ------------------------------------------------------------ #
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    prev_day = y.loc["2010-11-25"]
    ax.plot(prev_day.index, prev_day.values, color="#9CA3AF", lw=1.0,
            label="2010-11-25 (last modelled day)")
    ax.plot(actual.index, actual.values, color="black", lw=1.8, marker="o",
            markersize=2.5, label="2010-11-26 (real measurements)")
    for name, fc_series in forecasts.items():
        ax.plot(fc_series.index, fc_series.values, color=plotting.model_color(name),
                lw=1.2, alpha=0.9, label=plotting.model_label(name))
    for name, band in intervals.items():
        ax.fill_between(band.index, band["lower"], band["upper"],
                        color=plotting.model_color(name), alpha=0.12)
    ax.set_title("True out-of-sample forecast of 2010-11-26 vs measurements taken afterwards")
    ax.set_ylabel("Global active power (kW)")
    ax.set_xlabel("Time (26 Nov 2010)")
    ax.legend(ncol=3, loc="upper left")
    plotting.save(fig, "oos_forecast_nov26")

    summary = {
        "origin": str(ORIGIN),
        "hours_available_after_origin": int(n_obs),
        "metrics": oos.to_dict(orient="records"),
        "chronos_source": str(source),
    }
    with open(config.METRICS_DIR / "oos_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=str)
    print(oos.round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default=None)
    args = parser.parse_args()
    main(args.model_path)
