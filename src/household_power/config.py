"""Central configuration for the household power forecasting project.

All paths, model constants and forecasting-problem definitions live here so
that every script and notebook shares one source of truth.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ------------------------------------------------------------------ paths --
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "figures"
FORECAST_DIR = OUTPUT_DIR / "forecasts"
METRICS_DIR = OUTPUT_DIR / "metrics"
MODEL_OBJECT_DIR = OUTPUT_DIR / "model_objects"
MODEL_SELECTION_DIR = OUTPUT_DIR / "model_selection"

for _d in (
    RAW_DIR,
    INTERIM_DIR,
    PROCESSED_DIR,
    FIGURE_DIR,
    FORECAST_DIR,
    METRICS_DIR,
    MODEL_OBJECT_DIR,
    MODEL_SELECTION_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

DATA_URL = (
    "https://archive.ics.uci.edu/static/public/235/"
    "individual+household+electric+power+consumption.zip"
)
RAW_ZIP_PATH = RAW_DIR / "household_power_consumption.zip"
RAW_TXT_PATH = RAW_DIR / "household_power_consumption.txt"
PROCESSED_HOURLY_PATH = PROCESSED_DIR / "household_power_hourly.csv"
DATA_QUALITY_PATH = METRICS_DIR / "data_quality.json"

# ---------------------------------------------------------------- columns --
TARGET = "Global_active_power"  # kilowatts, hourly mean
EXOG_COLS = ["Global_reactive_power", "Voltage", "Global_intensity"]
SUBMETER_COLS = ["Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
VALUE_COLS = [TARGET] + EXOG_COLS + SUBMETER_COLS
GAP_FLAG_COL = "gap_filled"

# ------------------------------------------------------------ time periods --
DAILY_PERIOD = 24      # hours in a day   -> daily seasonality
WEEKLY_PERIOD = 168    # hours in a week  -> weekly seasonality

# -------------------------------------------------- forecasting problem ------
HORIZON = 24                       # forecast horizon in hours
TEST_DAYS = 28                     # rolling daily origins in the test period
TEST_STEPS = TEST_DAYS * HORIZON   # 672 hourly evaluation points
ML_TEST_DAYS = 14                  # secondary 14-day window (Part 6 of brief)
VALIDATION_DAYS = 14               # validation block inside training data

# The raw file ends at 2010-11-26 21:02, so the final calendar day is
# incomplete.  We truncate the modelling series to the last complete day so
# every daily block in the test period is 24 hours of measured data.  The
# real measurements from the partial final day are kept aside and used only
# for the out-of-sample illustration forecast.
SERIES_END = "2010-11-25 23:00:00"

# Window length used for SARIMAX estimation and order selection.
# NOTE: order selection and estimation use the most recent 365 days of
# hourly data (8,760 observations, 365 daily seasonal cycles).  Estimation
# on a 730-day window failed to converge within practical time limits with
# statsmodels on the available CPU, and the one-year window both converges
# reliably and tracks the most recent consumption regime (see report).
SARIMAX_TRAIN_WINDOW_DAYS = 365    # 1 year of hourly data
SARIMAX_ROLLING_WINDOW_DAYS = 365  # refit window at each daily origin

# ------------------------------------------------------------- misc ---------
RANDOM_STATE = 42
N_JOBS = 2

# Chronos foundation model: the original Chronos-T5 (small, 46M parameters)
# from Ansari et al. (2024), used zero-shot.  Chronos-T5 accepts up to 512
# context points and does not consume covariates.  Set CHRONOS_MODEL_DIR to
# a local weights directory when the Hugging Face Hub is unreachable
# (scripts/download_chronos.py can fetch the weights).
CHRONOS_MODEL_ID = "amazon/chronos-t5-small"
CHRONOS_CONTEXT = 512
