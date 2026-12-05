"""Feature-based machine-learning models for 24-hour-ahead forecasting.

XGBoost is the primary feature model; LightGBM and Random Forest are fitted
as family comparisons.  Forecasts are produced recursively: at each hourly
step the feature row is rebuilt from the history (actual values up to the
origin, model predictions afterwards), so lag and rolling features never
see future target values.

Feature variants
----------------
true        : calendar + target lags + rolling stats + lagged measured
              electrical variables.  Everything is genuinely known at the
              forecast origin.
conditional : true + *concurrent* measured variables (future
              Global_reactive_power, Voltage, Global_intensity taken from
              the test set).  This is a conditional forecast, not a true
              one, and is clearly flagged in the outputs.
submeter    : conditional + concurrent sub-metering readings.  Sub-metering
              is a *component* of the target, so this variant quantifies
              the upper bound achievable with near-target information.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from household_power import config, features

# Variant used for the main "true forecast" feature model.
TRUE_VARIANT = features.VARIANT_TRUE
CONDITIONAL_VARIANT = features.VARIANT_CONDITIONAL
SUBMETER_VARIANT = features.VARIANT_SUBMETER

ABLATION_VARIANTS = {
    "A: time only": ["time"],
    "B: + target lags": ["time", "lag"],
    "C: + rolling stats": ["time", "lag", "rolling"],
    "D: + lagged measured vars": features.VARIANT_TRUE,
    "E: D + future measured (cond.)": features.VARIANT_CONDITIONAL,
    "F: E + sub-metering (cond.)": features.VARIANT_SUBMETER,
    "G: D + lagged sub-metering": features.VARIANT_TRUE + ["submeter_lag"],
}


# --------------------------------------------------------------------------- #
# Model constructors                                                           #
# --------------------------------------------------------------------------- #
def make_model(model: str = "xgb", seed: int = config.RANDOM_STATE, final: bool = False):
    """Construct a model. ``final=True`` disables early stopping so the
    model can be retrained on the full training period."""
    if model == "xgb":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=3000,
            learning_rate=0.03,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            min_child_weight=5,
            n_jobs=config.N_JOBS,
            random_state=seed,
            tree_method="hist",
            objective="reg:squarederror",
            early_stopping_rounds=None if final else 60,
        )
    if model == "lgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(
            n_estimators=3000,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            min_child_samples=20,
            n_jobs=config.N_JOBS,
            random_state=seed,
            verbose=-1,
        )
    if model == "rf":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=500,
            max_features=0.5,
            min_samples_leaf=5,
            n_jobs=config.N_JOBS,
            random_state=seed,
        )
    raise ValueError(f"unknown model family: {model}")


def train_model(
    model_kind: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
):
    """Train a model; uses early stopping on a time-ordered validation split
    when the family supports it (XGBoost, LightGBM)."""
    model = make_model(model_kind, final=X_val is None)
    t0 = time.time()
    if X_val is not None and model_kind in ("xgb", "lgbm"):
        fit_kwargs = {"eval_set": [(X_val, y_val)]}
        if model_kind == "xgb":
            fit_kwargs["verbose"] = False
        if model_kind == "lgbm":
            import lightgbm as lgb

            fit_kwargs["callbacks"] = [lgb.early_stopping(60, verbose=False)]
        model.fit(X_train, y_train, **fit_kwargs)
    else:
        model.fit(X_train, y_train)
    return model, time.time() - t0


# --------------------------------------------------------------------------- #
# Recursive multi-step forecasting                                            #
# --------------------------------------------------------------------------- #
def recursive_forecast(
    model,
    history: pd.DataFrame,
    origin: pd.Timestamp,
    feature_cols: list[str],
    use_future_measured: bool = False,
    future_measured: pd.DataFrame | None = None,
) -> np.ndarray:
    """Forecast the next 24 hours recursively from ``origin``.

    ``history`` contains every measured column up to and including the
    origin.  At each step the feature row for the future hour is rebuilt
    with the same feature builder used in training (train/serve
    consistency); the target column of future rows holds the model's own
    predictions, so lags and rolling windows extend naturally.

    If ``use_future_measured`` is True the concurrent measured variables
    (and sub-metering) for the future hours are taken from
    ``future_measured`` (realised test values) - a *conditional* forecast
    used only in the leakage ablation.
    """
    target = config.TARGET
    extended = history.copy()
    predictions = []
    measured_cols = config.EXOG_COLS + config.SUBMETER_COLS
    for step in range(1, config.HORIZON + 1):
        t = origin + pd.Timedelta(hours=step)
        if t not in extended.index:
            row = pd.DataFrame(index=[t], columns=extended.columns, dtype=float)
            extended = pd.concat([extended, row])
        if use_future_measured and future_measured is not None:
            for col in measured_cols:
                if col in future_measured.columns:
                    extended.loc[t, col] = future_measured.at[t, col]
        feat_row = features.feature_row_at(extended, t)
        x = feat_row[feature_cols]
        if x.isna().any().any():
            missing = x.columns[x.isna().any()].tolist()
            raise ValueError(f"missing features at {t}: {missing}")
        pred = float(model.predict(x)[0])
        extended.loc[t, target] = pred
        predictions.append(pred)
    return np.asarray(predictions)


def rolling_ml_forecasts(
    model,
    data: pd.DataFrame,
    origins: list,
    feature_cols: list[str],
    use_future_measured: bool = False,
) -> list[pd.DataFrame]:
    """Recursive rolling forecasts over the given daily origins."""
    from household_power.forecast_io import frame_from_forecast

    target = data[config.TARGET].astype(float)
    future_measured = (
        data[config.EXOG_COLS + config.SUBMETER_COLS]
        if use_future_measured
        else None
    )

    frames = []
    for origin in origins:
        history = data.loc[:origin]
        forecast = recursive_forecast(
            model,
            history,
            origin,
            feature_cols,
            use_future_measured=use_future_measured,
            future_measured=future_measured,
        )
        timestamps = pd.date_range(
            origin + pd.Timedelta(hours=1), periods=config.HORIZON, freq="h"
        )
        actual = target.reindex(timestamps)
        frames.append(frame_from_forecast(origin, forecast, actual))
    return frames


# --------------------------------------------------------------------------- #
# Training table helpers                                                       #
# --------------------------------------------------------------------------- #
def training_table(data: pd.DataFrame, variant: list[str]) -> tuple:
    """Return (X, y, feature_cols) over the whole data index."""
    table = features.build_feature_table(data)
    feature_cols = features.variant_columns(variant)
    table = table.dropna(subset=feature_cols + [config.TARGET])
    X = table[feature_cols]
    y = table[config.TARGET].astype(float)
    return X, y, feature_cols
