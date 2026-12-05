"""End-to-end reproducible pipeline.

Runs every stage in order and writes all outputs under ``outputs/``.
Individual stages can be selected with ``--stage``; use ``--from-cache`` to
skip the expensive SARIMAX estimation stages when their outputs already
exist (the full grid + rolling refits take roughly 90 minutes on 2 CPU
cores because statsmodels' SARIMAX MLE is slow on 8,760 hourly points).

Usage:
    python scripts/run_pipeline.py                  # full run
    python scripts/run_pipeline.py --from-cache     # reuse saved forecasts
    python scripts/run_pipeline.py --stage eda      # a single stage
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STAGES = [
    ("prepare", ["python", "scripts/prepare_data.py"], "load, clean, hourly aggregate (2 min)"),
    ("eda", ["python", "scripts/run_eda.py"], "EDA figures + stationarity tests (1 min)"),
    ("benchmarks", ["python", "scripts/run_benchmarks.py"], "benchmark rolling forecasts (1 min)"),
    ("grid-seasonal", ["python", "scripts/run_sarimax_grid.py", "--stage", "seasonal"], "seasonal order selection (~1 min)"),
    ("grid-pq", ["python", "scripts/run_sarimax_grid.py", "--stage", "pq"], "compact (p,d,q) grid (~15 min)"),
    ("grid-select", ["python", "scripts/run_sarimax_grid.py", "--select"], "select final orders"),
    ("grid-exog", ["python", "scripts/run_sarimax_grid.py", "--stage", "exog"], "exogenous mini-grid (~6 min)"),
    ("grid-select-exog", ["python", "scripts/run_sarimax_grid.py", "--select-exog"], "select exog orders"),
    ("sarima", ["python", "scripts/run_sarimax.py", "--variant", "sarima"], "SARIMA rolling refits (~45 min)"),
    ("sarimax-exog-lag", ["python", "scripts/run_sarimax.py", "--variant", "exog_lag"], "SARIMAX lag-24 exog (~40 min)"),
    ("sarimax-exog-future", ["python", "scripts/run_sarimax.py", "--variant", "exog_future"], "SARIMAX future exog, conditional (~40 min)"),
    ("sarimax-diagnostics", ["python", "scripts/run_sarimax.py", "--diagnostics"], "residual diagnostics (2 min)"),
    ("ml", ["python", "scripts/run_ml.py"], "feature models + ablation (~10 min)"),
    ("foundation", ["python", "scripts/run_foundation.py"], "Chronos zero-shot (~3 min; needs weights, see scripts/download_chronos.py)"),
    ("evaluation", ["python", "scripts/run_evaluation.py"], "metrics, DM tests, figures (2 min)"),
    ("oos", ["python", "scripts/run_oos_forecast.py"], "out-of-sample 2010-11-26 forecast (3 min)"),
]

SLOW_STAGES = {
    "grid-pq",
    "sarima",
    "sarimax-exog-lag",
    "sarimax-exog-future",
    "grid-exog",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=[s[0] for s in STAGES], default=None)
    parser.add_argument(
        "--from-cache",
        action="store_true",
        help="skip the slow SARIMAX estimation stages if their outputs exist",
    )
    args = parser.parse_args()

    todo = STAGES if args.stage is None else [s for s in STAGES if s[0] == args.stage]
    for name, cmd, note in todo:
        if args.from_cache and name in SLOW_STAGES:
            marker = {
                "grid-pq": ROOT / "outputs/model_selection/sarimax_selected.json",
                "grid-exog": ROOT / "outputs/model_selection/sarimax_exog_selected.json",
                "sarima": ROOT / "outputs/forecasts/sarima.csv",
                "sarimax-exog-lag": ROOT / "outputs/forecasts/sarimax_exog_lag.csv",
                "sarimax-exog-future": ROOT / "outputs/forecasts/sarimax_exog_future.csv",
            }[name]
            if marker.exists():
                print(f"[skip] {name}: {marker.name} already exists")
                continue
        print(f"\n=== {name} - {note} ===", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=ROOT)
        if proc.returncode != 0:
            sys.exit(f"stage '{name}' failed with code {proc.returncode}")
        print(f"--- {name} done in {time.time() - t0:.0f} s", flush=True)

    print("\nPipeline complete. Outputs:")
    print("  outputs/forecasts/all_forecasts.csv")
    print("  outputs/metrics/model_comparison.csv")
    print("  outputs/figures/")


if __name__ == "__main__":
    main()
