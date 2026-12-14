# Model comparison

All models on the same 12 rolling-origin folds (2025-01-30 to 2025-12-31), 28 days ahead, 100 series. WAPE, MAPE and bias in percent.

## Overall

| model | WAPE | MAPE | MAE | RMSE | Bias |
|---|---|---|---|---|---|
| Ensemble (LightGBM + XGBoost + SARIMAX) | 11.86 | 14.20 | 8.71 | 12.48 | -0.24 |
| LightGBM (tuned) | 11.99 | 14.26 | 8.81 | 12.70 | -0.65 |
| XGBoost (tuned) | 12.00 | 14.26 | 8.81 | 12.73 | -0.74 |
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

## Tuning

Settings were searched with Optuna (TPE sampler, median pruning) on four folds before the evaluation period (2024-03-28 to 2025-01-29, including both Eid periods of 2024). The evaluation folds were not used for the search. The first trial of each search is the default setting.

| model | trials | default WAPE on tuning folds | best WAPE on tuning folds |
|---|---|---|---|
| lightgbm | 60 | 12.908 | 12.435 |
| xgboost | 30 | 13.116 | 12.370 |

| model | parameter | tuned value |
|---|---|---|
| lightgbm | num_leaves | 22 |
| lightgbm | learning_rate | 0.07043 |
| lightgbm | n_estimators | 627 |
| lightgbm | min_child_samples | 153 |
| lightgbm | subsample | 0.654873 |
| lightgbm | colsample_bytree | 0.416217 |
| lightgbm | reg_lambda | 0.0033 |
| lightgbm | reg_alpha | 0.819891 |
| xgboost | max_depth | 3 |
| xgboost | learning_rate | 0.062065 |
| xgboost | n_estimators | 699 |
| xgboost | min_child_weight | 14.9926 |
| xgboost | subsample | 0.710443 |
| xgboost | colsample_bytree | 0.401987 |
| xgboost | reg_lambda | 0.020014 |
| xgboost | reg_alpha | 0.028055 |
| xgboost | gamma | 1.7699 |

## Is the difference real?

Differences in WAPE between two models, with a 95% interval from resampling the 100 series 2,000 times (negative means the first model has the lower error), and the number of the 12 folds where the first model is better.

| comparison (first minus second) | WAPE difference (points) | 95% interval | folds won by first |
|---|---|---|---|
| LightGBM (tuned) vs LightGBM (ratio target) | -0.06 | -0.11 to -0.01 | 9 of 12 |
| XGBoost (tuned) vs XGBoost (ratio target) | -0.23 | -0.30 to -0.16 | 10 of 12 |
| LightGBM (tuned) vs SARIMAX (promo + Eid) | -0.41 | -0.52 to -0.31 | 11 of 12 |
| Ensemble (LightGBM + XGBoost + SARIMAX) vs LightGBM (tuned) | -0.13 | -0.18 to -0.08 | 12 of 12 |
| Ensemble (LightGBM + XGBoost + SARIMAX) vs SARIMAX (promo + Eid) | -0.55 | -0.64 to -0.47 | 12 of 12 |

## Best models by type of day (WAPE %)

| model | Normal | Promotion | Eid period |
|---|---|---|---|
| Ensemble (LightGBM + XGBoost + SARIMAX) | 12.0 | 11.2 | 12.2 |
| LightGBM (tuned) | 12.1 | 11.3 | 13.0 |
| XGBoost (tuned) | 12.2 | 11.4 | 11.8 |
| LightGBM (ratio target) | 12.1 | 11.4 | 13.3 |
| LightGBM (Poisson) | 12.2 | 11.7 | 12.3 |
| XGBoost (ratio target) | 12.3 | 11.8 | 12.8 |
| LightGBM (raw target) | 12.3 | 11.9 | 13.3 |
| SARIMAX (promo + Eid) | 12.5 | 11.8 | 13.7 |

## Best models by category (WAPE %)

| model | Beverages | Grocery | Household | Personal care | Snacks |
|---|---|---|---|---|---|
| Ensemble (LightGBM + XGBoost + SARIMAX) | 12.3 | 11.5 | 15.1 | 13.1 | 10.4 |
| LightGBM (tuned) | 12.4 | 11.7 | 15.2 | 13.2 | 10.6 |
| XGBoost (tuned) | 12.7 | 11.6 | 15.1 | 13.1 | 10.5 |
| LightGBM (ratio target) | 12.6 | 11.7 | 15.3 | 13.2 | 10.6 |
| LightGBM (Poisson) | 12.5 | 11.7 | 15.4 | 13.3 | 10.8 |
| XGBoost (ratio target) | 12.9 | 11.9 | 15.4 | 13.2 | 10.7 |
| LightGBM (raw target) | 12.8 | 11.9 | 15.4 | 13.3 | 11.0 |
| SARIMAX (promo + Eid) | 13.3 | 11.9 | 15.5 | 13.5 | 10.8 |

## WAPE (%) per fold

| fold | Weekday average (4 weeks) | SARIMAX (promo + Eid) | LightGBM (tuned) | XGBoost (tuned) | Ensemble (LightGBM + XGBoost + SARIMAX) |
|---|---|---|---|---|---|
| 1.0 | 18.5 | 11.8 | 11.9 | 12.1 | 11.7 |
| 2.0 | 20.2 | 12.2 | 11.8 | 11.7 | 11.5 |
| 3.0 | 24.3 | 12.2 | 11.5 | 11.3 | 11.3 |
| 4.0 | 21.4 | 13.2 | 11.8 | 11.8 | 11.8 |
| 5.0 | 22.0 | 13.3 | 12.5 | 12.0 | 12.3 |
| 6.0 | 20.7 | 12.0 | 11.7 | 11.7 | 11.6 |
| 7.0 | 18.7 | 12.8 | 12.5 | 12.8 | 12.5 |
| 8.0 | 19.7 | 12.2 | 12.0 | 12.2 | 11.8 |
| 9.0 | 19.5 | 12.3 | 12.2 | 12.2 | 12.1 |
| 10.0 | 19.7 | 12.3 | 12.0 | 11.9 | 11.9 |
| 11.0 | 18.3 | 12.3 | 12.1 | 12.1 | 12.0 |
| 12.0 | 18.1 | 12.2 | 12.1 | 12.3 | 12.0 |
