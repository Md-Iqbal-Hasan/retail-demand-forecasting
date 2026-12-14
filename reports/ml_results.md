# Machine learning model results

Same 12 rolling-origin folds (2025-01-30 to 2025-12-31), 28 days ahead, 100 series. One global model per fold is trained on all series with the feature table (sales features lagged by at least 28 days). Settings are the defaults in `ml_models.py`; tuning comes later.

Target variants: raw = units sold; Poisson = units sold with a Poisson objective; ratio = units sold divided by the 28-day average available 28 days earlier, weighted by that average.

## Overall

| model | WAPE | MAPE | MAE | RMSE | Bias |
|---|---|---|---|---|---|
| LightGBM (ratio target) | 12.05 | 14.31 | 8.85 | 12.79 | -0.49 |
| LightGBM (Poisson) | 12.13 | 14.33 | 8.91 | 12.91 | -1.43 |
| XGBoost (ratio target) | 12.23 | 14.53 | 8.99 | 13.02 | -0.22 |
| LightGBM (raw target) | 12.28 | 14.42 | 9.02 | 13.18 | -1.16 |
| SARIMAX (promo + Eid) | 12.40 | 14.81 | 9.11 | 13.19 | 0.67 |
| SARIMA | 19.70 | 21.98 | 14.47 | 24.49 | 1.77 |
| Weekday average (4 weeks) | 20.11 | 22.30 | 14.78 | 23.40 | -0.35 |
| Moving average (28 days) | 20.99 | 23.22 | 15.43 | 24.28 | -0.35 |
| ETS (Holt-Winters) | 21.17 | 23.47 | 15.55 | 26.45 | 2.13 |
| Seasonal naive (1 week) | 24.57 | 27.54 | 18.05 | 29.00 | 0.31 |
| Seasonal naive (1 year) | 24.64 | 25.79 | 18.11 | 28.73 | -9.30 |
| Naive | 26.35 | 28.53 | 19.36 | 30.46 | -6.05 |

## WAPE (%) by type of day

| model | Normal | Promotion | Eid period |
|---|---|---|---|
| LightGBM (ratio target) | 12.1 | 11.4 | 13.3 |
| LightGBM (Poisson) | 12.2 | 11.7 | 12.3 |
| XGBoost (ratio target) | 12.3 | 11.8 | 12.8 |
| LightGBM (raw target) | 12.3 | 11.9 | 13.3 |
| SARIMAX (promo + Eid) | 12.5 | 11.8 | 13.7 |
| SARIMA | 17.4 | 25.4 | 29.8 |
| Weekday average (4 weeks) | 17.1 | 27.7 | 32.5 |
| Moving average (28 days) | 18.2 | 27.8 | 32.3 |
| ETS (Holt-Winters) | 19.2 | 25.1 | 32.4 |
| Seasonal naive (1 week) | 22.5 | 28.7 | 36.9 |
| Seasonal naive (1 year) | 21.1 | 33.8 | 37.3 |
| Naive | 24.2 | 31.5 | 35.8 |

## WAPE (%) by category

| model | Beverages | Grocery | Household | Personal care | Snacks |
|---|---|---|---|---|---|
| LightGBM (ratio target) | 12.6 | 11.7 | 15.3 | 13.2 | 10.6 |
| LightGBM (Poisson) | 12.5 | 11.7 | 15.4 | 13.3 | 10.8 |
| XGBoost (ratio target) | 12.9 | 11.9 | 15.4 | 13.2 | 10.7 |
| LightGBM (raw target) | 12.8 | 11.9 | 15.4 | 13.3 | 11.0 |
| SARIMAX (promo + Eid) | 13.3 | 11.9 | 15.5 | 13.5 | 10.8 |
| SARIMA | 21.1 | 15.0 | 23.1 | 20.8 | 21.0 |
| Weekday average (4 weeks) | 20.8 | 16.4 | 24.2 | 22.1 | 20.7 |
| Moving average (28 days) | 21.8 | 17.7 | 24.3 | 22.6 | 21.5 |
| ETS (Holt-Winters) | 22.1 | 15.6 | 24.8 | 22.9 | 23.3 |
| Seasonal naive (1 week) | 25.0 | 20.3 | 29.9 | 26.9 | 25.4 |
| Seasonal naive (1 year) | 25.3 | 21.0 | 29.3 | 25.9 | 25.4 |
| Naive | 25.9 | 22.7 | 31.1 | 28.5 | 27.7 |

## WAPE (%) by days ahead

| model | day 1 | day 7 | day 14 | day 21 | day 28 |
|---|---|---|---|---|---|
| LightGBM (Poisson) | 11.8 | 12.1 | 12.3 | 12.6 | 11.9 |
| LightGBM (ratio target) | 11.8 | 11.9 | 12.5 | 12.6 | 11.6 |
| LightGBM (raw target) | 11.9 | 12.1 | 12.5 | 12.7 | 12.1 |
| SARIMAX (promo + Eid) | 11.9 | 11.9 | 12.4 | 13.3 | 12.5 |
| XGBoost (ratio target) | 11.8 | 11.9 | 12.3 | 12.8 | 11.9 |

## Most used features (LightGBM ratio, average over folds)

| feature | gain share (%) |
|---|---|
| discount_pct | 23.34 |
| is_weekend | 12.78 |
| promo_flag | 10.25 |
| product_id | 7.09 |
| trend_ratio | 5.38 |
| dayofweek | 5.38 |
| days_since_promo | 4.67 |
| days_since_last_eid | 3.86 |
| in_pre_eid_window | 3.19 |
| roll_std_28 | 3.17 |
| promo_run_day | 2.49 |
| day_of_year | 2.41 |
