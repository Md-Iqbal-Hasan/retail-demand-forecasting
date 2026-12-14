# Statistical model results

Same 12 rolling-origin folds as the baselines (2025-01-30 to 2025-12-31), 28 days ahead, 100 series. Each model is fitted per series on the last 365 days before the forecast origin, on the log of units sold.

## Overall (statistical models and baselines)

| model | WAPE | MAPE | MAE | RMSE | Bias | fallback rows |
|---|---|---|---|---|---|---|
| SARIMAX (promo + Eid) | 12.40 | 14.81 | 9.11 | 13.19 | 0.67 | 0 |
| SARIMA | 19.70 | 21.98 | 14.47 | 24.49 | 1.77 | 0 |
| Weekday average (4 weeks) | 20.11 | 22.30 | 14.78 | 23.40 | -0.35 | 0 |
| Moving average (28 days) | 20.99 | 23.22 | 15.43 | 24.28 | -0.35 | 0 |
| ETS (Holt-Winters) | 21.17 | 23.47 | 15.55 | 26.45 | 2.13 | 0 |
| Seasonal naive (1 week) | 24.57 | 27.54 | 18.05 | 29.00 | 0.31 | 0 |
| Seasonal naive (1 year) | 24.64 | 25.79 | 18.11 | 28.73 | -9.30 | 0 |
| Naive | 26.35 | 28.53 | 19.36 | 30.46 | -6.05 | 0 |

## WAPE (%) by type of day

| model | Normal | Promotion | Eid period |
|---|---|---|---|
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
| SARIMAX (promo + Eid) | 13.3 | 11.9 | 15.5 | 13.5 | 10.8 |
| SARIMA | 21.1 | 15.0 | 23.1 | 20.8 | 21.0 |
| Weekday average (4 weeks) | 20.8 | 16.4 | 24.2 | 22.1 | 20.7 |
| Moving average (28 days) | 21.8 | 17.7 | 24.3 | 22.6 | 21.5 |
| ETS (Holt-Winters) | 22.1 | 15.6 | 24.8 | 22.9 | 23.3 |
| Seasonal naive (1 week) | 25.0 | 20.3 | 29.9 | 26.9 | 25.4 |
| Seasonal naive (1 year) | 25.3 | 21.0 | 29.3 | 25.9 | 25.4 |
| Naive | 25.9 | 22.7 | 31.1 | 28.5 | 27.7 |
