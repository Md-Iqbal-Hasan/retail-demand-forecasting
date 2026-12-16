# Project report: retail demand forecasting

This report describes the whole project in the order it was built: the data, what
it shows, how the forecast problem is set up, the models that were compared, why
the best ones work, where they fail, and how to produce a forecast. The short
version with the commands is in the [README](../README.md).

## 1. Summary

The task is to forecast the daily units sold for every product in every store of
a small retail chain, 28 days ahead. The data is generated: 5 stores in
Bangladeshi cities, 20 products in 5 categories, 3 years of daily sales
(109,600 rows after cleaning), with weekly and yearly patterns, growth, public
holidays, Eid shopping peaks, promotions and temperature effects, and with some
deliberate data problems.

Models were compared on 12 back-to-back 28-day test windows covering 2025, always
trained only on what was known before each window.

| Model | WAPE |
|-------|-----:|
| Best baseline (average of the last four same weekdays) | 20.1% |
| Best statistical model without extra inputs (SARIMA) | 19.7% |
| SARIMAX with promotion and Eid regressors | 12.4% |
| Tuned LightGBM | 12.0% |
| Ensemble (LightGBM + XGBoost + SARIMAX) | 11.9% |

What matters most is knowing about promotions and Eid in advance, not the choice of
model. Models that know the planned promotions and the Eid dates reach about 12%;
the rest stay near 20%. Because daily sales contain random noise, a forecast that
was exactly right on average would still have a WAPE of about 11% (estimated by
simulation), so the best models are within about one point of the limit on this
data.

## 2. Data

The dataset is generated, so nothing large is stored in the repo.

```bash
python scripts/generate_data.py
```

This writes `sales.csv`, `stores.csv` and `products.csv` to `data/raw/`
(about 110k rows: 5 stores, 20 products, 2023-01-01 to 2025-12-31). Dates,
seed and the data issues can be changed from `configs/config.yaml` or with
command line flags (`--start`, `--end`, `--seed`, `--no-issues`). The columns
are described in [data/README.md](../data/README.md).

```bash
python scripts/clean_data.py
```

This reads `data/raw/`, runs the quality checks, cleans the data and writes
`data/processed/sales_clean.csv`. A before/after summary is saved in
[reports/data_quality_report.md](../reports/data_quality_report.md).

What the cleaning does:

- removes duplicate rows
- fills missing temperature from the other products of the same store and day
- replaces missing and spiked `units_sold` values with the interpolated value
  of the same weekday in the neighbouring weeks (spike = more than 4x the local
  rolling median)

Changed values are marked with the `units_fixed` and `temperature_filled`
columns in the cleaned file.

## 3. What the data shows

The analysis is in [notebooks/01_eda.ipynb](../notebooks/01_eda.ipynb). The charts are
also saved in `reports/figures/` and can be recreated with `python scripts/run_eda.py`.

Main findings:

- Sales grow about 10% a year.
- Friday and Saturday are about 20% above a normal day.
- Demand rises 25-40% in the six days before Eid and falls to about 60% on Eid itself.
- Promotions lift demand by 24% (grocery) to 64% (snacks) at a 30% discount, followed
  by about 5 days of lower sales.
- Beverages follow temperature and the season, the other categories hardly do.
- Last week's and last month's sales on the same weekday are the best predictors.

![Daily total units](../reports/figures/01_daily_total.png)

![Eid effect](../reports/figures/05_eid_effect.png)

## 4. Forecast set-up and features

```bash
python scripts/build_features.py
```

Builds `data/processed/features.csv` with calendar, holiday/Eid, price and
promotion, sales history and static features (the full list is in
[data/README.md](../data/README.md)). The forecast is made for the next 28 days
from one cut-off date, so all sales-history features are lagged by at least 28
days. That keeps a row from ever seeing sales it would not have when the
forecast is made.

## 5. Evaluation and baselines

All models are compared with the same rolling-origin cross-validation: 12 folds,
each one forecasting the next 28 days for all 100 store-product series from
the sales up to a forecast origin. The test windows are back to back and cover
2025-01-30 to 2025-12-31 (including both Eid periods). The main metric is WAPE
(total absolute error divided by total sales), because the series range from
about 15 to 200 units a day. MAPE, MAE, RMSE and bias are reported as well.

```bash
python scripts/run_baselines.py
```

Baseline results (full tables in [reports/baseline_results.md](../reports/baseline_results.md)):

| Baseline | WAPE | MAE | Bias |
|----------|-----:|----:|-----:|
| Weekday average (4 weeks) | 20.1% | 14.8 | -0.4% |
| Moving average (28 days) | 21.0% | 15.4 | -0.4% |
| Seasonal naive (1 week) | 24.6% | 18.1 | +0.3% |
| Seasonal naive (1 year) | 24.6% | 18.1 | -9.3% |
| Naive | 26.4% | 19.4 | -6.1% |

The weekday average is the one to beat. It does well on normal days (17.1%)
but much worse on promotion days (27.7%) and around Eid (32.5%), which is where
the later models should gain.

![Error by type of day](../reports/figures/13_baseline_error_by_segment.png)

## 6. Statistical models

```bash
python scripts/run_statistical_models.py
```

Three models fitted separately for each of the 100 series, on the log of units
sold and the last 365 days before the forecast origin, evaluated on the same
12 folds. Fitting everything takes about 25 minutes on one core. Finished folds
are cached in `data/processed/cache/`, so the script can be interrupted and
started again (`--max-minutes` stops it after a set time).

| Model | WAPE | MAE | Bias |
|-------|-----:|----:|-----:|
| SARIMAX (promotion and Eid regressors) | 12.4% | 9.1 | +0.7% |
| SARIMA (1,1,1)(0,1,1,7) | 19.7% | 14.5 | +1.8% |
| Weekday average (best baseline) | 20.1% | 14.8 | -0.4% |
| ETS (Holt-Winters, damped trend) | 21.2% | 15.6 | +2.1% |

Full tables in [reports/statistical_results.md](../reports/statistical_results.md).

- Plain ETS and SARIMA only roughly match the weekday average. They know the
  weekly pattern but not about promotions or Eid, and an Eid surge at the end
  of the history shifts their level for the whole forecast (see the chart).
- SARIMAX adds the discount, the days after a promotion, the six days before
  Eid, Eid itself and public holidays as regressors. It cuts the error on
  promotion days from about 27% to 12% and in the Eid period from about 32% to
  14%. These inputs are assumed to be known when the forecast is made (the
  promotion plan and the Eid dates), which is also the case for the later models.

![Statistical models around Eid-ul-Fitr](../reports/figures/16_statistical_eid_fold.png)

## 7. Gradient boosting models

```bash
python scripts/run_ml_models.py
```

LightGBM and XGBoost trained as one global model on all 100 series with the
feature table, retrained in every fold (about 10 seconds per fold). Finished
folds are cached like for the statistical models. Four variants with default
settings, tuning follows in section 8:

| Model | WAPE | MAE | Bias |
|-------|-----:|----:|-----:|
| LightGBM, ratio target | 12.05% | 8.85 | -0.5% |
| LightGBM, Poisson objective | 12.13% | 8.91 | -1.4% |
| XGBoost, ratio target | 12.23% | 8.99 | -0.2% |
| LightGBM, raw target | 12.28% | 9.02 | -1.2% |
| SARIMAX (best statistical model) | 12.40% | 9.11 | +0.7% |
| Weekday average (best baseline) | 20.11% | 14.78 | -0.4% |

Full tables in [reports/ml_results.md](../reports/ml_results.md).

- The ratio target divides units sold by the 28-day average that was known
  28 days earlier, predicts the ratio, and multiplies the level back in. It is
  the best variant, but only by 0.1 to 0.2 points.
- All boosting models are about 8 points better than the best baseline and
  0.1 to 0.35 points better than SARIMAX. The difference to SARIMAX is
  small. Most of the gain over the baselines comes from knowing the promotion
  and Eid dates, which both models get.
- Sales have random noise (Poisson counts plus a few percent of day-to-day
  variation). Simulating that noise around the forecast gives a WAPE of about
  11.0% even for a forecast that is exactly right on average, so the models are
  already within about one point of what is possible on this data. Large further
  gains should not be expected from tuning.
- Errors are similar for 1 to 28 days ahead, as expected from the
  design (all history features are at least 28 days old).
- By gain, the most used features are the discount, the weekend flag, the
  promotion flag, the product and the recent trend. Gain importance favours
  features with many split points, so it is checked again with SHAP in
  section 9.

![Most used features](../reports/figures/18_feature_importance.png)

## 8. Tuning and model comparison

```bash
python scripts/tune_models.py --model lightgbm --n-trials 60
python scripts/tune_models.py --model xgboost --n-trials 30
python scripts/run_model_comparison.py
```

LightGBM (60 trials) and XGBoost (30 trials) were tuned with Optuna on four folds
**before** the evaluation period (2024-03-28 to 2025-01-29, including both Eid
periods of 2024), so the 2025 folds used for the comparison played no part in
choosing the settings. The first trial of each search is the default setting.
The best settings are in [configs/tuned_params.yaml](../configs/tuned_params.yaml).

| Model | WAPE | MAE | Bias |
|-------|-----:|----:|-----:|
| Ensemble (mean of tuned LightGBM, tuned XGBoost, SARIMAX) | 11.86% | 8.71 | -0.2% |
| LightGBM, tuned | 11.99% | 8.81 | -0.7% |
| XGBoost, tuned | 12.00% | 8.81 | -0.7% |
| LightGBM, default | 12.05% | 8.85 | -0.5% |
| SARIMAX | 12.40% | 9.11 | +0.7% |
| Weekday average (best baseline) | 20.11% | 14.78 | -0.4% |

Full comparison of all 15 models, per-fold results and the settings in
[reports/model_comparison.md](../reports/model_comparison.md).

- Tuning helps less than the search suggested. On the tuning folds it lowered
  the error by 0.47 (LightGBM) and 0.75 points (XGBoost). On the evaluation
  folds the gain is 0.06 and 0.23 points, which is what to expect when the
  best of many trials is picked on a few folds.
- The best single models are within about one point of the roughly 11.0% that
  random noise in the data allows, so the remaining differences are small.
- Averaging the tuned LightGBM, tuned XGBoost and SARIMAX gives the lowest error
  (-0.13 points against the tuned LightGBM) and is better in all 12 folds. The
  models make somewhat different mistakes, so the average cancels part of them.
- The 95% intervals in the report come from resampling the 100 series. They
  show that the ranking of the top models is stable across series, but not how
  results would change with different random noise, so differences of a tenth
  of a point should not be over-interpreted.

![All models](../reports/figures/20_model_comparison.png)

## 9. Explaining the model

```bash
python scripts/run_explainability.py
```

SHAP values of the tuned LightGBM (ratio target) for all 33,600 forecasts of the
evaluation folds, each fold explained with the model trained before its forecast
origin. The values add up exactly to the predictions. Details in
[reports/explainability.md](../reports/explainability.md).

- Price and promotion features carry 30% of the total effect, calendar 29%,
  sales history 21%, holidays and Eid 10%, store and product 9%, and the
  temperature climatology only 1%.
- By mean |SHAP| the top features are the weekend flag (14%), the discount
  (12%), the weekday (9%), the recent trend (8%) and the promotion flag (6%).
  The discount is first by gain (21%) but second by SHAP, and `days_since_promo`
  is fourth by gain but ninth by SHAP, so gain overstated the promotion
  features a little.
- The model learned the patterns found in the exploratory analysis: the
  promotion effect grows with the discount and is smallest for Grocery and
  largest for Snacks, demand is higher in the six days before Eid and drops on
  Eid day and the day after, and Friday and Saturday are the strong days.
- Predictions follow the actual sales closely by discount level (for example
  Grocery at 30% discount: predicted 1.39 and actual 1.39 times the usual
  level).
- SHAP shows what the model uses, not what causes sales.

![What drives the forecasts](../reports/figures/22_shap_summary.png)

![Learned effects](../reports/figures/24_learned_effects.png)

## 10. Error analysis

```bash
python scripts/run_error_analysis.py
```

Tuned LightGBM, 33,600 forecasts, details in
[reports/error_analysis.md](../reports/error_analysis.md). Daily sales are random, so
part of the error cannot be removed. The report estimates this noise floor by
simulation (Poisson counts and 8% variation, as in the data generator) and
shows the excess over it.

- Overall WAPE is 11.99% against an estimated floor of 10.96%, so about one
  point is left to gain. Bias is -0.65%, and the forecasts are well calibrated
  in every forecast decile.
- Error is mostly a matter of size. The smallest quarter of the series has a
  WAPE of 16.8% (floor 16.3%), the largest quarter 10.5% (floor 9.1%).
  Products, stores and weekdays differ mainly because of their size.
- The excess is largest in the Eid period (2.4 points, bias +2.0%) and for the
  large beverage series (bottled water and cola, about 3 points).
- Beverage errors follow the weather. The model only knows the average
  temperature of the season, and for beverages the error rises from -5.8% in
  weeks that are more than 2 C colder than usual to +6.5% when they are more
  than 2 C warmer (correlation 0.21, against 0.01 for other categories). Weather
  forecasts as an input would be the way to reduce this.
- The two Eid periods of 2025 behave differently: the forecast was 3.5% too low
  around Eid-ul-Fitr and 8.8% too high around Eid-ul-Adha. The model has seen
  only two events of each kind before, so the size of the Eid effect is
  not well established. The largest daily miss of all series together is 3 June
  2025 (+13.9%).
- Added up, the errors shrink a lot: 5.6% for a store and product per week, 3.4%
  for a store per day and 2.3% for all series per day.

![Error by group](../reports/figures/26_error_by_group.png)

## 11. Forecast pipeline

```bash
python scripts/generate_data.py      # raw data
python scripts/clean_data.py         # cleaned sales
python scripts/train.py              # trains LightGBM and XGBoost, saves them to models/
python scripts/forecast.py           # forecast for the 28 days after the last sales day
```

`train.py` builds the features from the cleaned sales and trains the tuned
LightGBM and XGBoost on all data up to the forecast origin (the last day with
sales, 2025-12-31). `forecast.py` builds the features for the next 28 days and
predicts every store and product. The default model is the ensemble (mean of
LightGBM, XGBoost and SARIMAX, the best model in the comparison); with
`--model lightgbm` it takes seconds instead of about two minutes, because the
SARIMAX models are fitted at forecast time.

The result is a CSV in `forecasts/` with the date, store, product, the final
`forecast` and the forecasts of the separate models. The forecast for
2026-01-01 to 2026-01-28 is included as an example
([forecasts/forecast_2026-01-01_to_2026-01-28.csv](../forecasts/forecast_2026-01-01_to_2026-01-28.csv)),
about 7,400 units a day in total.

![Forecast](../reports/figures/29_forecast.png)

**Price and promotion plan.** Promotions change demand a lot, so the forecast
needs the plan for the next 28 days. Give it as a CSV with `date`, `store_id`,
`product_id` and `discount_pct` (optionally `unit_price`); rows that are not in
the file mean no promotion. See [examples/promo_plan.csv](../examples/promo_plan.csv).

```bash
python scripts/forecast.py --promo-plan examples/promo_plan.csv
```

Without a plan, no promotions are assumed and prices stay at the last regular
price (this is what the example forecast does). As a check, a 20% discount on
cola in one store for a week raises that series by 43% for the week and lowers
it by 7% in the days after, and leaves all other series unchanged.

**Checking a past period.** With `--origin 2025-12-03` (after running
`train.py --origin 2025-12-03`) the script forecasts the following 28 days with
the real promotion plan of that period and prints the error against the actual
sales. For that origin the pipeline gives a WAPE of 12.14% with LightGBM, against
12.06% in the evaluation run; the forecasts correlate at 0.9995. The small
difference comes from the temperature climatology, which the pipeline fits on all
history before the origin, and from the Eid change described below.

Things to know:

- The Eid dates of 2026 (Eid-ul-Fitr on 21 March and Eid-ul-Adha on 28 May, as
  celebrated in Bangladesh) were added, so the features know the next Eid for
  January 2026. The dates have to be extended again before forecasting beyond
  2026. Adding them also fixes `next_eid_is_fitr` for the second half of 2025,
  which had no next Eid to look at before. Re-running the LightGBM backtest with
  it gives a WAPE of 11.985% against 11.989% before, so the numbers in
  `reports/` were left as they are.
- Expected accuracy comes from the backtest: about 12% WAPE for a store and
  product per day, 5.6% for a store and product per week and 2.3% for the
  total per day.
- Weather is not used. Beverage forecasts are less accurate in weeks that are
  much warmer or colder than usual.
- The horizon is at most 28 days, because all sales features are lagged by
  28 days.

## 12. Limitations and possible next steps

**Limitations**

- The data is synthetic. Effects such as the promotion uplift and the Eid peak were
  built into it in a regular, multiplicative way, which suits the log-scale
  SARIMAX and the ratio-target boosting models well. On real data the gap between
  models that know the promotion plan and those that do not would probably be
  smaller, and the noise floor cannot be estimated the way it was done here.
- Only two events of each Eid type are in the training data, so the size of the
  Eid effect is not well established (the forecast for Eid-ul-Adha 2025 was 8.8%
  too high, for Eid-ul-Fitr 3.5% too low).
- The forecast needs the price and promotion plan of the next 28 days. Without it
  no promotions are assumed.
- Weather is not used. Beverage forecasts are less accurate in weeks that are much
  warmer or colder than usual.
- The horizon is 28 days at most, and the 28-day lag of all sales features means
  the newest four weeks of sales only enter through the rolling averages.
- The Eid dates are a hand-kept table (2023 to 2026) and must be extended.
- The intervals in the comparison come from resampling the 100 series, not from
  different random noise, so differences of about a tenth of a point should not be
  over-read.
- The reports in `reports/` were produced before the 2026 Eid dates were added to
  the features. Re-running the LightGBM backtest afterwards changes its WAPE from
  11.989% to 11.985%, which is why they were not regenerated.

**Possible next steps**

- Add weather forecasts as an input for beverages (the largest remaining excess
  error in the analysis).
- Prediction intervals from the backtest errors, by series size and type of day.
- Check the approach on real sales data, where the effects are not as regular.
- Add more Eid events (more history) or an explicit Eid effect per category.
- Make the ensemble weights part of the tuning instead of a plain mean.
- Retrain on a schedule and track the error of each forecast against the actual
  sales as they come in.

## 13. How the project was built

| Step | Commit | Date (Bangladesh time) |
|------|--------|------------------------|
| 1. Project setup | `32b21e6` | 2026-12-13 |
| 2. Synthetic data generator | `c5fbe95` | 2026-12-13 |
| 3. Data loading, validation, cleaning | `c1bd0f0` | 2026-12-13 |
| 4. Exploratory analysis | `959590c` | 2026-12-13 |
| 5. Feature engineering | `ea30fb1` | 2026-12-14 |
| 6. Baselines and evaluation | `fd7cac6` | 2026-12-14 |
| 7. Statistical models | `5d30518` | 2026-12-14 |
| 8. LightGBM and XGBoost | `c3820c0` | 2026-12-14 |
| 9. Tuning and model comparison | `472e870` | 2026-12-15 |
| 10. SHAP and error analysis | `f72fc35` | 2026-12-15 |
| 11. Training and forecast pipeline | `bf4b160` | 2026-12-15 |
| 12. Tests and CI | `0522c02` | 2026-12-16 |
| 13. Final documentation | latest commit on `main` | 2026-12-17 |

The first six commits were made with UTC timestamps (shown here as the equivalent
date); from the seventh on they use Bangladesh time (+0600).
