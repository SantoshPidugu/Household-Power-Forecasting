"""Evaluate all models: metrics table, DM tests, figures, README outputs.

Usage:  python scripts/run_evaluation.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from household_power import comparison, config, plotting  # noqa: E402
from household_power.data import load_hourly, split_train_test  # noqa: E402

if __name__ == "__main__":
    plotting.set_style()
    hourly = load_hourly()
    forecasts = comparison.load_all_forecasts()
    print("models found:", sorted(forecasts), flush=True)

    scale = comparison.mase_scale()
    print(f"MASE scale (in-sample daily snaive MAE): {scale:.4f} kW", flush=True)

    table = comparison.metrics_table(forecasts, scale)
    table.to_csv(config.METRICS_DIR / "model_comparison.csv", index=False)
    print("\n=== model comparison (672 test points, h = 1..24) ===")
    print(table.round(3).to_string(index=False), flush=True)

    # Secondary comparison restricted to the last 14 days (Part 6 of the brief).
    from household_power import evaluation as ev

    rows14 = []
    for name, df in forecasts.items():
        cutoff = df["datetime"].max() - pd.Timedelta(hours=config.ML_TEST_DAYS * 24 - 1)
        sub = df[df["datetime"] >= cutoff]
        rows14.append(
            ev.evaluate(
                name,
                sub["actual"],
                sub["forecast"],
                scale,
                kind=comparison.KIND.get(name, "?"),
            )
        )
    table14 = pd.DataFrame(rows14).sort_values("MAE")
    table14.to_csv(config.METRICS_DIR / "model_comparison_last14.csv", index=False)
    print("\n=== model comparison restricted to the last 14 test days ===")
    print(table14.round(3).to_string(index=False), flush=True)

    # Diebold-Mariano tests vs the strongest benchmark.
    bench = table[table["kind"] == "benchmark"].sort_values("MAE").iloc[0]["model"]
    dm = comparison.dm_table(forecasts, bench)
    dm.to_csv(config.METRICS_DIR / "dm_tests.csv", index=False)
    print(f"\n=== Diebold-Mariano vs {bench} (squared loss, HAC lag 23) ===")
    print(dm.round(4).to_string(index=False), flush=True)

    coverage = comparison.coverage_table(forecasts)
    coverage.to_csv(config.METRICS_DIR / "interval_coverage.csv", index=False)
    print("\n=== prediction-interval coverage ===")
    print(coverage.round(3).to_string(index=False), flush=True)

    # Figures.
    plotting.save(
        comparison.plot_forecast_comparison(forecasts, hourly),
        "forecast_comparison",
    )
    curves = comparison.horizon_curves(
        forecasts,
        ["mean", "seasonal_naive_daily", "drift", "sarima", "xgb", "chronos"],
    )
    curves.to_csv(config.METRICS_DIR / "horizon_rmse.csv", index=False)
    plotting.save(comparison.plot_horizon_rmse(curves), "horizon_rmse")
    plotting.save(
        comparison.plot_error_diagnostics(
            forecasts, ["seasonal_naive_daily", "sarima", "xgb", "chronos"]
        ),
        "error_diagnostics",
    )

    # README-required wide forecast table.
    wide = None
    for name, df in forecasts.items():
        series = df.sort_values("datetime").set_index("datetime")["forecast"].rename(name)
        wide = series.to_frame() if wide is None else wide.join(series)
    actual = (
        forecasts["mean"]
        .sort_values("datetime")
        .set_index("datetime")["actual"]
        .rename("actual")
    )
    wide = actual.to_frame().join(wide)
    wide.round(4).to_csv(config.FORECAST_DIR / "all_forecasts.csv")
    print("\nsaved:", config.FORECAST_DIR / "all_forecasts.csv", flush=True)

    summary = comparison.summarise(forecasts, table, dm, coverage)
    with open(config.METRICS_DIR / "evaluation_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
