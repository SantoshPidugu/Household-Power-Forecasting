# Household Power Consumption Forecasting

A reproducible time-series forecasting case study on the **UCI Individual
Household Electric Power Consumption** dataset: 2,075,259 one-minute
measurements of a single household near Paris (December 2006 - November
2010), aggregated to 34,589 hourly means.

The study compares simple benchmarks, a SARIMA/SARIMAX model, feature-based
machine-learning models (XGBoost, LightGBM, Random Forest) and a time-series
foundation model (Chronos-T5, zero-shot) on a common rolling-origin
24-hour-ahead forecasting task, and asks whether the added complexity of the
more sophisticated models is justified.

## Headline results

All models are evaluated on the same 672 hourly test points (28 consecutive
daily forecast origins, each forecasting the next 24 hours; 2010-10-29 to
2010-11-25, no interpolated data in the window). MASE is scaled by the
in-sample daily seasonal-naive MAE (0.639 kW).

| Model | Type | MAE | RMSE | MASE | Bias |
|---|---|---|---|---|---|
| SARIMAX + lag-24 exog | true forecast | **0.499** | 0.694 | 0.780 | -0.004 |
| Random Forest | true forecast | 0.500 | 0.695 | 0.782 | +0.048 |
| SARIMA(3,1,3)x(0,1,1,24) | true forecast | 0.504 | **0.697** | 0.788 | -0.010 |
| XGBoost | true forecast | 0.515 | 0.721 | 0.806 | +0.091 |
| LightGBM | true forecast | 0.525 | 0.729 | 0.821 | +0.119 |
| Chronos-T5 (small, zero-shot) | true forecast | 0.556 | 0.840 | 0.869 | -0.298 |
| **Seasonal naive (daily)** | **benchmark** | 0.620 | 0.927 | 0.970 | +0.001 |
| Mean | benchmark | 0.675 | 0.842 | 1.056 | -0.098 |
| Seasonal naive (weekly) | benchmark | 0.715 | 1.003 | 1.119 | -0.008 |
| Naive | benchmark | 0.883 | 1.159 | 1.381 | -0.332 |
| Drift | benchmark | 0.884 | 1.160 | 1.382 | -0.333 |

*Conditional* variants that use realised future measured variables (not
available in a real forecast) reach MAE ~0.017 kW - see the data-leakage
section below.

Key findings:

1. **Daily seasonal naive is the strongest benchmark** (MAE 0.62 kW, MASE
   0.97): household consumption is dominated by a repeating daily routine.
2. **SARIMA cuts the benchmark error by ~19%** (MAE 0.50 vs 0.62; Diebold-
   Mariano p < 0.001) and provides calibrated 95% intervals (93.3% empirical
   coverage). Lag-24 exogenous regressors add essentially nothing (AIC
   13196 vs 13194; MAE 0.499 vs 0.504).
3. **Feature-based models match but do not beat SARIMA** (best ML: MAE 0.500).
   Calendar features carry almost all the signal; target lags and rolling
   windows add nothing on validation; XGBoost shows a positive test bias.
4. **Chronos zero-shot beats the benchmarks** (MAE 0.56, 10% skill) **but is
   the weakest of the true-forecast models** on this window, is biased low
   (-0.30 kW) and its improvement over seasonal naive is *not* statistically
   significant (DM p = 0.18). It does win the single truly out-of-sample day
   (2010-11-26, MAE 0.24 vs 0.34 for SARIMA and 0.45 for seasonal naive).
5. Using future `Global_reactive_power` / `Voltage` / `Global_intensity`
   from the test set is a **conditional forecast, not a true forecast**
   (global intensity is nearly a linear function of the target).

Full discussion, figures and references: see the project report.

## Dataset

Source: <https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption>
(Hebrail & Bercket, 2012; Dua & Karra Taniskidou, 2019).

Variables (one-minute resolution, `?` marks missing values):

```text
Date, Time
Global_active_power      kW   <- forecasting target (hourly mean)
Global_reactive_power    kvar
Voltage                  V
Global_intensity         A
Sub_metering_1..3        Wh   (kitchen, laundry, water-heater/AC)
```

Data handling (see `src/household_power/data.py`):

- timestamps parsed from `Date` + `Time` (day-first format);
- 25,979 missing target minutes (1.25%) and 421 fully missing hours (1.22%,
  eight gaps, longest 119 h in Aug 2010) are bridged by linear time
  interpolation **inside the series only** (`limit_area="inside"`);
- every interpolated hour is flagged (`gap_filled`);
- the series is truncated to the last complete day (2010-11-25 23:00); the
  partial final day (2010-11-26, 22 measured hours) is reserved for a true
  out-of-sample illustration;
- the 28-day test window contains **zero** interpolated hours.

## Forecasting task

```text
target   : hourly mean Global_active_power (kW)
horizon  : 24 hours ahead
design   : 28 consecutive daily origins (non-overlapping 24 h blocks)
           covering 2010-10-29 00:00 .. 2010-11-25 23:00 -> 672 points
metrics  : MAE, RMSE, MASE, Bias (+ sMAPE), Diebold-Mariano tests
           vs the strongest benchmark
```

Why rolling origins rather than a single 24-hour forecast: 28 blocks give
672 evaluation points at horizons 1..24, which makes model comparisons
statistically meaningful (and DM tests possible). A single-day forecast
would be dominated by noise.

## Models

### Benchmarks (`models/benchmarks.py`)
Mean, naive, daily seasonal naive (lag 24), weekly seasonal naive (lag 168)
and drift, recomputed from the full history at every origin.

### SARIMA / SARIMAX (`models/sarimax_model.py`)
Orders selected by the **AIC likelihood method** on the most recent 365 days
of training data (8,760 hourly points, 365 seasonal cycles; a 730-day window
failed to converge within practical compute limits):

1. seasonal stage: (1,0,1) x (P,D,Q,24), six candidates -> best **(0,1,1,24)**;
2. (p,d,q) grid: p,q in {0,1,2,3}, d in {0,1} (32 fits) -> best **(3,1,3)**
   (BIC would prefer the more parsimonious (1,1,1), which is within ~10 AIC);
3. exogenous mini-grid with lag-24 regressors -> best **(1,1,1) x (0,1,1,24)**.

All fits use `concentrate_scale=True` and identical settings so AIC values
are comparable. At each daily origin the selected model is re-estimated on
the last 365 days and issues a 24-step forecast with 95% intervals. Three
variants: `sarima` (target only), `sarimax_exog_lag` (lag-24 exogenous
regressors - genuinely known, true forecast) and `sarimax_exog_future`
(realised future exogenous values - **conditional**, kept for the leakage
discussion).

### Feature-based models (`models/feature_models.py`)
XGBoost (primary), LightGBM and Random Forest on ~33,700 training rows with:

```text
time      : hour, day-of-week, month, weekend flag, sin/cos encodings
lag       : target lags 1, 2, 3, 6, 12, 24, 48, 168
rolling   : shifted (mean 3/6/12/24/168, std 24/168)
measured  : lag-24/48 Global_reactive_power, Voltage, Global_intensity
submeter  : lag-24/168 sub-metering (ablation only)
```

Lags and rolling windows are built from **shifted** values only. Covariate
lags are restricted to >= 24 h so they remain computable during recursive
multi-step forecasting (a covariate at lag < h refers to an unmeasured future
hour). Forecasts are produced **recursively** with a single feature builder
shared by training and serving (train/serve consistency). Hyperparameters
are chosen by early stopping on a 14-day validation block inside the
training data; feature-group usefulness is measured on that validation block
(never on the test set).

### Foundation model (`models/foundation.py`)
Chronos-T5 (small, 46M parameters; Ansari et al., 2024), used **zero-shot**:
no training or fine-tuning on this household. Context = the most recent 512
hours; 40 sample paths; median as point forecast, 10th/90th percentiles as
an 80% interval. Target-only (Chronos-T5 does not accept covariates).
Weights: Hugging Face Hub, or `scripts/download_chronos.py` (ModelScope
fallback for restricted networks).

## Repository structure

```text
household-power-forecasting/
├── README.md
├── requirements.txt / environment.yml / pyproject.toml / .gitignore
├── data/
│   ├── raw/                  (gitignored; 127 MB, recreated by the pipeline)
│   └── processed/household_power_hourly.csv   (~3.5 MB, committed)
├── notebooks/                (7 executed notebooks: EDA .. comparison)
├── src/household_power/
│   ├── config.py             paths + forecasting-problem constants
│   ├── data.py               loading, cleaning, hourly aggregation
│   ├── features.py           calendar/lag/rolling/covariate features
│   ├── evaluation.py         MAE/RMSE/MASE/Bias + Diebold-Mariano
│   ├── comparison.py         metrics tables, tests, comparison figures
│   ├── eda.py                EDA figures + stationarity tests
│   ├── plotting.py           shared matplotlib style
│   ├── forecast_io.py        long-format forecast tables
│   └── models/
│       ├── benchmarks.py     mean/naive/snaive/drift
│       ├── sarimax_model.py  fitting, AIC grid, rolling forecasts
│       ├── feature_models.py XGBoost/LightGBM/RF + recursive forecaster
│       └── foundation.py     Chronos wrapper
├── scripts/
│   ├── prepare_data.py       download + clean + aggregate
│   ├── run_eda.py            EDA figures and tests
│   ├── run_benchmarks.py     benchmark rolling forecasts
│   ├── run_sarimax_grid.py   AIC order selection (chunkable, resumable)
│   ├── run_sarimax.py        rolling SARIMAX forecasts + diagnostics
│   ├── run_ml.py             feature models, ablation, forecasts
│   ├── run_foundation.py     Chronos zero-shot forecasts
│   ├── run_evaluation.py     final comparison (metrics/DM/figures)
│   ├── run_oos_forecast.py   true out-of-sample 2010-11-26 forecast
│   ├── download_chronos.py   model weights (HF or ModelScope mirror)
│   └── run_pipeline.py       end-to-end orchestration
├── outputs/
│   ├── figures/              all report figures (PNG)
│   ├── forecasts/            per-model forecast tables + all_forecasts.csv
│   ├── metrics/              model_comparison.csv, dm_tests.csv, ...
│   ├── model_objects/        fitted XGBoost/LightGBM/RF artifacts
│   └── model_selection/      grid results, selected orders, diagnostics
└── tests/                    pytest suite (22 tests)
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# CPU-only torch is enough for Chronos-T5:
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

## Running

```bash
python scripts/run_pipeline.py                 # full reproduction
python scripts/run_pipeline.py --from-cache     # reuse saved slow-stage outputs
python scripts/run_pipeline.py --stage eda      # any single stage
pytest                                          # 22 tests
```

Approximate stage runtimes (2 CPU cores): data preparation 2 min; EDA 1 min;
benchmarks 1 min; AIC grids ~20 min; the three SARIMAX rolling variants
~40 min each (statsmodels' MLE on 8,760 hourly points with m = 24 takes
roughly a minute per fit); ML models 10 min; Chronos 3 min; evaluation 2 min.
The grid and rolling stages save progress after every fit and can be
interrupted/resumed.

## Outputs

| File | Contents |
|---|---|
| `outputs/forecasts/all_forecasts.csv` | actual + one column per model (wide) |
| `outputs/forecasts/<model>.csv` | long format: origin, horizon, datetime, forecast, actual, lower, upper |
| `outputs/metrics/model_comparison.csv` | MAE, RMSE, MASE, Bias, sMAPE, skill vs best benchmark |
| `outputs/metrics/model_comparison_last14.csv` | same, restricted to the final 14 days |
| `outputs/metrics/dm_tests.csv` | Diebold-Mariano tests vs seasonal naive (daily) |
| `outputs/metrics/interval_coverage.csv` | empirical interval coverage and width |
| `outputs/figures/` | all figures used in the report |

## Data leakage policy

- Lag and rolling features are built from **shifted** target values; a test
  asserts that no feature can see the current or future target.
- Covariate lags are >= 24 h (computable in recursive forecasting).
- Models are selected on training/validation data, never on the test set.
- Calendar variables are known in advance; realised future electrical
  measurements are not. Variants that use future measured variables are
  labelled `conditional` everywhere and excluded from the true-forecast
  ranking.
- The conditional variants exist to quantify the leakage question: with
  future `Global_intensity` (nearly `Global_active_power x 1000 / Voltage`)
  and sub-metering, MAE collapses to ~0.017 kW - a reminder that such
  "improvements" are not forecasts.

## Limitations

- SARIMA search is restricted to p,q <= 3 and d <= 1 (computationally
  motivated; the CLI accepts larger ranges). Seasonal period 24 only - the
  residual Ljung-Box tests show remaining weekly structure that m = 168
  (or Fourier terms) could address.
- One household only; nothing here transfers to other houses without
  re-estimation (Chronos, being zero-shot, is the exception).
- Chronos is used zero-shot with a 512-hour context; fine-tuning and
  covariate-aware foundation models (TimesFM, TimeGPT) were not evaluated.

## References

- Hebrail, G. & Bercket, A. (2012). Individual Household Electric Power
  Consumption. UCI Machine Learning Repository.
- Hyndman, R. J. & Athanasopoulos, G. (2021). *Forecasting: Principles and
  Practice*, 3rd ed. otexts.com/fpp3.
- Hyndman, R. J. & Koehler, A. B. (2006). Another look at measures of
  forecast accuracy. *IJF* 22(4).
- Box, G. E. P. & Jenkins, G. M. (1976). *Time Series Analysis*. Holden-Day.
- Diebold, F. X. & Mariano, R. S. (1995). Comparing predictive accuracy.
  *JBES* 13(3).
- Chen, T. & Guestrin, C. (2016). XGBoost. *KDD '16*.
- Ansari, A. F. et al. (2024). Chronos: Learning the Language of Time
  Series. arXiv:2403.07815.
- Seabold, S. & Perktold, J. (2010). statsmodels. *SciPy Conference*.
