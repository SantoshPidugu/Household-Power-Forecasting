"""Zero-shot forecasting with the Chronos time-series foundation model.

We use Chronos-T5 (small) exactly as released by Ansari et al. (2024):
no training or fine-tuning on this household's data - the model consumes
the most recent 512 hours of the target series as context and produces
sample paths from which the median forecast and prediction intervals are
derived.  The model is target-only: Chronos-T5 does not consume covariates.

Model weights are loaded from the Hugging Face Hub by model id, or from a
local directory when ``CHRONOS_MODEL_DIR`` is set (useful in restricted
networks; ``scripts/download_chronos.py`` can fetch the weights).
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from household_power import config

MODEL_DIR_ENV = "CHRONOS_MODEL_DIR"


def load_pipeline(model_source: str | None = None):
    """Load the Chronos pipeline (CPU, float32)."""
    import torch
    from chronos import ChronosPipeline

    source = model_source or os.environ.get(
        MODEL_DIR_ENV, config.CHRONOS_MODEL_ID
    )
    pipe = ChronosPipeline.from_pretrained(source, dtype=torch.float32)
    return pipe, source


def chronos_forecast(
    pipe,
    context: np.ndarray,
    horizon: int = config.HORIZON,
    num_samples: int = 40,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Return (median, q10, q90, seconds) for a single series forecast.

    Sampling is seeded so that repeated runs reproduce the exact sample
    paths (Chronos draws its forecasts stochastically by default).
    """
    import torch

    torch.manual_seed(config.RANDOM_STATE)
    ctx = torch.tensor(np.asarray(context, dtype=np.float32))
    t0 = time.time()
    samples = pipe.predict(
        inputs=ctx, prediction_length=horizon, num_samples=num_samples
    )  # shape (1, num_samples, horizon)
    seconds = time.time() - t0

    median = samples.quantile(0.5, dim=1).numpy().ravel()
    q10 = samples.quantile(0.1, dim=1).numpy().ravel()
    q90 = samples.quantile(0.9, dim=1).numpy().ravel()
    return median, q10, q90, seconds


def rolling_chronos_forecasts(
    pipe,
    y: pd.Series,
    origins: list,
    context_length: int = config.CHRONOS_CONTEXT,
) -> tuple[list[pd.DataFrame], dict]:
    """Zero-shot rolling forecasts with 80% prediction intervals."""
    from household_power.forecast_io import frame_from_forecast

    frames = []
    timings = []
    for origin in origins:
        history = y.loc[:origin]
        context = history.tail(context_length).to_numpy()
        median, q10, q90, secs = chronos_forecast(pipe, context)
        timings.append(secs)

        timestamps = pd.date_range(
            origin + pd.Timedelta(hours=1), periods=config.HORIZON, freq="h"
        )
        actual = y.reindex(timestamps)
        frames.append(frame_from_forecast(origin, median, actual, lower=q10, upper=q90))

    info = {
        "seconds_per_forecast_mean": float(np.mean(timings)),
        "seconds_per_forecast_max": float(np.max(timings)),
        "context_length": int(context_length),
        "num_samples": 40,
        "interval": "80% (q10-q90) from sample paths",
    }
    return frames, info
