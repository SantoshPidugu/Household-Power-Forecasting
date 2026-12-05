"""Shared matplotlib style and figure helpers for the project."""
from __future__ import annotations

import matplotlib as mpl
import matplotlib.pyplot as plt

from household_power import config

# Restrained, colour-blind-friendly palette used across all figures.
MODEL_COLORS = {
    "actual": "#111111",
    "train": "#9CA3AF",
    "mean": "#9333EA",
    "naive": "#D97706",
    "seasonal_naive_daily": "#059669",
    "seasonal_naive_weekly": "#0D9488",
    "drift": "#64748B",
    "sarima": "#2563EB",
    "sarimax_exog_lag": "#3B82F6",
    "sarimax_exog_future": "#93C5FD",
    "xgb": "#DC2626",
    "xgb_conditional": "#FCA5A5",
    "xgb_submeter": "#FECACA",
    "lgbm": "#EA580C",
    "rf": "#E11D48",
    "chronos": "#7C3AED",
    "chronos_finetuned": "#A78BFA",
}

MODEL_LABELS = {
    "mean": "Mean",
    "naive": "Naive",
    "seasonal_naive_daily": "Seasonal naive (daily)",
    "seasonal_naive_weekly": "Seasonal naive (weekly)",
    "drift": "Drift",
    "sarima": "SARIMA",
    "sarimax_exog_lag": "SARIMAX + lagged exog",
    "sarimax_exog_future": "SARIMAX + future exog (cond.)",
    "xgb": "XGBoost (true covariates)",
    "xgb_conditional": "XGBoost + future measured (cond.)",
    "xgb_submeter": "XGBoost + sub-metering (cond.)",
    "lgbm": "LightGBM",
    "rf": "Random Forest",
    "chronos": "Chronos-T5 (small, zero-shot)",
}


def set_style() -> None:
    """Apply the project-wide matplotlib style."""
    mpl.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 250,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.30,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.constrained_layout.use": True,
            "savefig.bbox": "tight",
        }
    )


def model_color(name: str) -> str:
    return MODEL_COLORS.get(name, "#475569")


def model_label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def save(fig: plt.Figure, name: str) -> None:
    """Save a figure into outputs/figures and close it."""
    path = config.FIGURE_DIR / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print("saved figure:", path)
