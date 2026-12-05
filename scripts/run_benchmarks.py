"""Run all benchmark models over the rolling-origin test design.

Usage:  python scripts/run_benchmarks.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from household_power import config, evaluation  # noqa: E402
from household_power.data import load_hourly, rolling_origins, split_train_test  # noqa: E402
from household_power.forecast_io import frame_from_forecast, save_forecasts  # noqa: E402
from household_power.models import benchmark_forecast  # noqa: E402

if __name__ == "__main__":
    hourly = load_hourly().loc[: pd.Timestamp(config.SERIES_END)]
    y = hourly[config.TARGET].astype(float)
    train, test = split_train_test(hourly)
    origins = rolling_origins(y)
    print(f"{len(origins)} daily origins; horizon = {config.HORIZON} h")
    print(f"test window: {test.index.min()} .. {test.index.max()}")

    frames: dict[str, list[pd.DataFrame]] = {m: [] for m in ["mean", "naive", "seasonal_naive_daily", "seasonal_naive_weekly", "drift"]}

    for origin in origins:
        history = y.loc[:origin]
        actual = test.loc[origin + pd.Timedelta(hours=1) : origin + pd.Timedelta(hours=config.HORIZON)]
        for model in frames:
            fc = benchmark_forecast(model, history, config.HORIZON)
            frames[model].append(frame_from_forecast(origin, fc, actual))

    scale = evaluation.mase_scale(train)
    rows = []
    for model, flist in frames.items():
        save_forecasts(model, flist)
        df = pd.concat(flist, ignore_index=True)
        rows.append(evaluation.evaluate(model, df["actual"], df["forecast"], scale))

    results = pd.DataFrame(rows).sort_values("RMSE")
    print("\nBenchmark comparison (rolling 24 h ahead, 672 test points):")
    print(results.round(3).to_string(index=False))
    results.to_csv(config.METRICS_DIR / "benchmark_metrics.csv", index=False)
