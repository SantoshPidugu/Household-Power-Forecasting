"""Train feature-based models and produce rolling 24 h test forecasts.

Stages
------
ablation : train XGBoost on data before the validation block and evaluate
           feature-group variants A-G by rolling 24 h forecasts over the
           14-day validation block (never on the test set).
final    : train the final models on all training data and forecast the
           28-day test period.  Saves forecasts, model objects and the
           feature-importance figure.

Usage:  python scripts/run_ml.py [--stage all|ablation|final]
"""
import argparse
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from household_power import config, evaluation, features, plotting  # noqa: E402
from household_power.data import load_hourly, rolling_origins, split_train_test  # noqa: E402
from household_power.forecast_io import save_forecasts  # noqa: E402
from household_power.models import feature_models as fm  # noqa: E402

FINAL_RUNS = [
    # (output name, model family, feature variant, use_future_measured, kind)
    ("xgb", "xgb", fm.TRUE_VARIANT, False, "true forecast"),
    ("lgbm", "lgbm", fm.TRUE_VARIANT, False, "true forecast"),
    ("rf", "rf", fm.TRUE_VARIANT, False, "true forecast"),
    ("xgb_conditional", "xgb", fm.CONDITIONAL_VARIANT, True, "conditional"),
    ("xgb_submeter", "xgb", fm.SUBMETER_VARIANT, True, "conditional"),
]


def validation_split(hourly: pd.DataFrame):
    y = hourly[config.TARGET]
    series_end = y.index[-1]
    test_start = series_end - pd.Timedelta(hours=config.TEST_STEPS - 1)
    train_end = test_start - pd.Timedelta(hours=1)              # 2010-10-28 23:00
    val_start = train_end - pd.Timedelta(hours=24 * config.VALIDATION_DAYS - 1)
    val_origins = [
        val_start - pd.Timedelta(hours=1) + pd.Timedelta(hours=24 * k)
        for k in range(config.VALIDATION_DAYS)
    ]
    return train_end, val_start, val_origins


def run_ablation(hourly: pd.DataFrame) -> pd.DataFrame:
    train_end, val_start, val_origins = validation_split(hourly)
    es_end = val_start - pd.Timedelta(hours=1)              # early-stopping cut
    es_start = es_end - pd.Timedelta(hours=24 * config.VALIDATION_DAYS - 1)

    data = hourly
    rows = []
    for name, variant in fm.ABLATION_VARIANTS.items():
        table = features.build_feature_table(data)
        cols = features.variant_columns(variant)
        table = table.dropna(subset=cols + [config.TARGET])

        X_es = table.loc[es_start:es_end, cols]
        y_es = table.loc[es_start:es_end, config.TARGET]

        fit_data = table.loc[: es_start - pd.Timedelta(hours=1)]
        X_fit = fit_data[cols]
        y_fit = fit_data[config.TARGET]

        model, secs = fm.train_model(
            "xgb", X_fit, y_fit, X_es, y_es
        )

        frames = fm.rolling_ml_forecasts(
            model,
            data,
            val_origins,
            cols,
            use_future_measured=("cond." in name),
        )
        df = pd.concat(frames, ignore_index=True)
        rows.append(
            {
                "variant": name,
                "n_features": len(cols),
                "val_MAE": evaluation.mae(df["actual"], df["forecast"]),
                "val_RMSE": evaluation.rmse(df["actual"], df["forecast"]),
                "train_seconds": round(secs, 1),
            }
        )
        print(rows[-1], flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(config.MODEL_SELECTION_DIR / "ml_ablation.csv", index=False)
    return out


def run_final(hourly: pd.DataFrame) -> None:
    train, _ = split_train_test(hourly)
    test_origins = rolling_origins(hourly[config.TARGET])
    train_end = train.index[-1]

    # Early-stopping split inside the training period.
    es_end = train_end
    es_start = train_end - pd.Timedelta(hours=24 * config.VALIDATION_DAYS - 1)

    summary = []
    for name, family, variant, use_future, kind in FINAL_RUNS:
        print(f"--- {name} ({family}, {kind}) ---", flush=True)
        table = features.build_feature_table(hourly)
        cols = features.variant_columns(variant)
        table = table.dropna(subset=cols + [config.TARGET])

        t0 = time.time()
        if family in ("xgb", "lgbm"):
            # 1) find the best number of rounds on the early-stopping block
            X_fit = table.loc[: es_start - pd.Timedelta(hours=1), cols]
            y_fit = table.loc[: es_start - pd.Timedelta(hours=1), config.TARGET]
            X_es = table.loc[es_start:es_end, cols]
            y_es = table.loc[es_start:es_end, config.TARGET]
            model, _ = fm.train_model(family, X_fit, y_fit, X_es, y_es)
            best = getattr(model, "best_iteration", None)
            if best is None:
                best = getattr(model, "best_iteration_", None)
            best_rounds = int(best) + 1 if best is not None else 3000
            # 2) retrain on the full training period with the chosen rounds
            model = fm.make_model(family, final=True)
            model.set_params(n_estimators=best_rounds)
            X_all = table.loc[:train_end, cols]
            y_all = table.loc[:train_end, config.TARGET]
            model.fit(X_all, y_all)
        else:
            best_rounds = None
            model, _ = fm.train_model(
                family,
                table.loc[:train_end, cols],
                table.loc[:train_end, config.TARGET],
            )
        train_secs = time.time() - t0

        frames = fm.rolling_ml_forecasts(
            model, hourly, test_origins, cols, use_future_measured=use_future
        )
        save_forecasts(name, frames)

        if name == "xgb":
            model.save_model(config.MODEL_OBJECT_DIR / "xgb_model.json")
            plot_feature_importance(model, cols)

        if name == "lgbm":
            model.booster_.save_model(
                str(config.MODEL_OBJECT_DIR / "lgbm_model.txt")
            )
        if name == "rf":
            with open(config.MODEL_OBJECT_DIR / "rf_model.pkl", "wb") as fh:
                pickle.dump(model, fh)

        summary.append(
            {
                "model": name,
                "family": family,
                "kind": kind,
                "n_features": len(cols),
                "best_rounds": best_rounds,
                "train_seconds": round(train_secs, 1),
            }
        )

    pd.DataFrame(summary).to_csv(
        config.MODEL_SELECTION_DIR / "ml_final_models.csv", index=False
    )
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


def plot_feature_importance(model, cols: list) -> None:
    importances = pd.Series(model.feature_importances_, index=cols)
    top = importances.nlargest(20)[::-1]
    groups = features.feature_groups()
    group_of = {c: g for g, cs in groups.items() for c in cs}
    colors = {
        "time": "#D97706",
        "lag": "#2563EB",
        "rolling": "#059669",
        "measured_lag": "#7C3AED",
        "measured": "#DC2626",
        "submeter": "#E11D48",
        "submeter_lag": "#F59E0B",
    }
    plotting.set_style()
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ax.barh(
        top.index,
        top.values,
        color=[colors.get(group_of.get(c, "other"), "#64748B") for c in top.index],
        alpha=0.9,
    )
    ax.set_title("XGBoost feature importance (gain, top 20)")
    ax.set_xlabel("Normalised gain importance")
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=colors[g])
        for g in ["time", "lag", "rolling", "measured_lag"]
        if any(group_of.get(c) == g for c in top.index)
    ]
    labels = [
        g
        for g in ["time", "lag", "rolling", "measured_lag"]
        if any(group_of.get(c) == g for c in top.index)
    ]
    ax.legend(handles, labels, title="feature group", loc="lower right")
    plotting.save(fig, "ml_feature_importance")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "ablation", "final"], default="all")
    args = parser.parse_args()

    hourly = load_hourly()
    if args.stage in ("all", "ablation"):
        print("=== feature-group ablation on the validation block ===", flush=True)
        run_ablation(hourly)
    if args.stage in ("all", "final"):
        print("=== final models on the 28-day test period ===", flush=True)
        run_final(hourly)
