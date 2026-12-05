"""SARIMA order selection by the AIC likelihood method (chunkable).

Stage 1 (seasonal): fit (1,0,1) x (P,D,Q,24) for several (P,D,Q) candidates.
Stage 2 (pq):       grid over (p,d,q) with the best seasonal order.
Stage exog:         mini-grid over (p,d,q) with the lag-24 exogenous
                    regressors (orders are re-selected when regressors are
                    added, since they change the residual autocorrelation
                    structure; the same order is then used for both exog
                    variants so that only the covariate information differs).

Results are appended to outputs/model_selection/sarimax_grid_results.csv
after every fit, so the search can be interrupted and resumed with
--start/--end (combination index range, end exclusive).

Usage:
  python scripts/run_sarimax_grid.py --stage seasonal
  python scripts/run_sarimax_grid.py --stage pq --start 0 --end 16
  python scripts/run_sarimax_grid.py --stage pq --start 16
  python scripts/run_sarimax_grid.py --select
  python scripts/run_sarimax_grid.py --stage exog
  python scripts/run_sarimax_grid.py --select-exog
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from household_power import config  # noqa: E402
from household_power.data import load_hourly, split_train_test  # noqa: E402
from household_power.models import sarimax_model as smx  # noqa: E402

RESULTS_PATH = config.MODEL_SELECTION_DIR / "sarimax_grid_results.csv"
SELECTED_PATH = config.MODEL_SELECTION_DIR / "sarimax_selected.json"
SELECTED_EXOG_PATH = config.MODEL_SELECTION_DIR / "sarimax_exog_selected.json"

# Compact candidate set for the exogenous models: informed by the target-only
# grid, where low-order (p,d,q) with (0,1,1,24) dominated.
EXOG_GRID = [(0, 1, 1), (1, 0, 1), (1, 1, 1), (2, 1, 1), (1, 1, 2), (0, 1, 2)]


def get_results() -> pd.DataFrame:
    if RESULTS_PATH.exists():
        return pd.read_csv(RESULTS_PATH)
    return pd.DataFrame(
        columns=["stage", "order", "seasonal_order", "AIC", "BIC", "converged", "seconds"]
    )


def save_results(df: pd.DataFrame) -> None:
    df.to_csv(RESULTS_PATH, index=False)


def best_seasonal_order() -> tuple:
    df = get_results()
    sea = df[(df["stage"] == "seasonal") & df["converged"]].dropna(subset=["AIC"])
    if sea.empty:
        raise SystemExit("seasonal stage incomplete; run --stage seasonal first")
    row = sea.sort_values("AIC").iloc[0]
    return tuple(int(x) for x in str(row["seasonal_order"]).strip("()").split(","))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["seasonal", "pq", "exog"], default="seasonal")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    parser.add_argument("--select", action="store_true", help="select and save the final order")
    parser.add_argument("--select-exog", action="store_true", help="select and save the exogenous model order")
    args = parser.parse_args()

    if args.select or args.select_exog:
        import json

        df = get_results()
        stage = "pq" if args.select else "exog"
        rows = df[(df["stage"] == stage) & df["converged"]].dropna(subset=["AIC"])
        if rows.empty:
            raise SystemExit(f"{stage} stage incomplete")
        row = rows.sort_values("AIC").iloc[0]
        selected = {
            "order": [int(x) for x in str(row["order"]).strip("()").split(",")],
            "seasonal_order": [int(x) for x in str(row["seasonal_order"]).strip("()").split(",")],
            "AIC": float(row["AIC"]),
            "BIC": float(row["BIC"]),
        }
        path = SELECTED_PATH if args.select else SELECTED_EXOG_PATH
        with open(path, "w") as fh:
            json.dump(selected, fh, indent=2)
        print(f"selected ({stage}):", selected)
        return

    hourly = load_hourly()
    train, _ = split_train_test(hourly)
    y = train.astype(float)
    y_win = train.iloc[-24 * config.SARIMAX_TRAIN_WINDOW_DAYS :].astype(float)
    print(f"estimation window: {y_win.index[0]} .. {y_win.index[-1]} ({len(y_win)} hours)", flush=True)

    df = get_results()

    if args.stage == "seasonal":
        candidates = smx.SEASONAL_CANDIDATES
        todo = []
        for seasonal in candidates:
            if not (
                (df["stage"] == "seasonal")
                & (df["seasonal_order"] == str(seasonal))
            ).any():
                todo.append(seasonal)
        for seasonal in todo:
            t0 = time.time()
            aic, bic, conv, secs = smx.aic_of(y_win, (1, 0, 1), seasonal)
            print(f"seasonal {seasonal}: AIC={aic:.1f} conv={conv} {secs:.1f}s", flush=True)
            df = pd.concat(
                [
                    df,
                    pd.DataFrame(
                        [
                            {
                                "stage": "seasonal",
                                "order": str((1, 0, 1)),
                                "seasonal_order": str(seasonal),
                                "AIC": aic,
                                "BIC": bic,
                                "converged": conv,
                                "seconds": secs,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
            save_results(df)
    elif args.stage == "exog":
        exog = hourly[config.EXOG_COLS].astype(float)
        exog_lag = exog.shift(24)
        X_win = exog_lag.reindex(y_win.index)
        seasonal = (0, 1, 1, 24)
        print("exog mini-grid with seasonal order", seasonal, flush=True)
        for combo in EXOG_GRID:
            if (
                (df["stage"] == "exog")
                & (df["order"] == str(combo))
                & (df["seasonal_order"] == str(seasonal))
            ).any():
                print(f"exog {combo}: already done", flush=True)
                continue
            aic, bic, conv, secs = smx.aic_of(y_win, combo, seasonal, exog=X_win)
            print(f"exog {combo} x {seasonal}: AIC={aic:.1f} conv={conv} {secs:.1f}s", flush=True)
            df = pd.concat(
                [
                    df,
                    pd.DataFrame(
                        [
                            {
                                "stage": "exog",
                                "order": str(combo),
                                "seasonal_order": str(seasonal),
                                "AIC": aic,
                                "BIC": bic,
                                "converged": conv,
                                "seconds": secs,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
            save_results(df)
    else:
        seasonal = best_seasonal_order()
        print("using seasonal order:", seasonal, flush=True)
        combos = smx.grid_combinations()
        end = args.end if args.end is not None else len(combos)
        for combo in combos[args.start : end]:
            if (
                (df["stage"] == "pq")
                & (df["order"] == str(combo))
                & (df["seasonal_order"] == str(seasonal))
            ).any():
                print(f"pq {combo}: already done", flush=True)
                continue
            aic, bic, conv, secs = smx.aic_of(y_win, combo, seasonal)
            print(f"pq {combo} x {seasonal}: AIC={aic:.1f} conv={conv} {secs:.1f}s", flush=True)
            df = pd.concat(
                [
                    df,
                    pd.DataFrame(
                        [
                            {
                                "stage": "pq",
                                "order": str(combo),
                                "seasonal_order": str(seasonal),
                                "AIC": aic,
                                "BIC": bic,
                                "converged": conv,
                                "seconds": secs,
                            }
                        ]
                    ),
                ],
                ignore_index=True,
            )
            save_results(df)

    print("grid rows:", len(df), flush=True)


if __name__ == "__main__":
    main()
