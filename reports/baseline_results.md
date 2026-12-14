# Baseline results

Rolling-origin cross-validation with 12 folds. Every fold forecasts the next 28 days for all 100 store-product series from sales up to the forecast origin. The test windows are back to back and cover 2025-01-30 to 2025-12-31.

WAPE, MAPE and bias are in percent, MAE and RMSE in units. Positive bias means the forecast is too high.

## Overall

| model | WAPE | MAPE | MAE | RMSE | Bias |
|---|---|---|---|---|---|
| Weekday average (4 weeks) | 20.11 | 22.30 | 14.78 | 23.40 | -0.35 |
| Moving average (28 days) | 20.99 | 23.22 | 15.43 | 24.28 | -0.35 |
| Seasonal naive (1 week) | 24.57 | 27.54 | 18.05 | 29.00 | 0.31 |
| Seasonal naive (1 year) | 24.64 | 25.79 | 18.11 | 28.73 | -9.30 |
| Naive | 26.35 | 28.53 | 19.36 | 30.46 | -6.05 |

## WAPE (%) by type of day

| model | Normal | Promotion | Eid period |
|---|---|---|---|
| Weekday average (4 weeks) | 17.1 | 27.7 | 32.5 |
| Moving average (28 days) | 18.2 | 27.8 | 32.3 |
| Seasonal naive (1 week) | 22.5 | 28.7 | 36.9 |
| Seasonal naive (1 year) | 21.1 | 33.8 | 37.3 |
| Naive | 24.2 | 31.5 | 35.8 |

## WAPE (%) by category

| model | Beverages | Grocery | Household | Personal care | Snacks |
|---|---|---|---|---|---|
| Weekday average (4 weeks) | 20.8 | 16.4 | 24.2 | 22.1 | 20.7 |
| Moving average (28 days) | 21.8 | 17.7 | 24.3 | 22.6 | 21.5 |
| Seasonal naive (1 week) | 25.0 | 20.3 | 29.9 | 26.9 | 25.4 |
| Seasonal naive (1 year) | 25.3 | 21.0 | 29.3 | 25.9 | 25.4 |
| Naive | 25.9 | 22.7 | 31.1 | 28.5 | 27.7 |

## Folds

| fold | forecast origin | test start | test end |
|---|---|---|---|
| 1 | 2025-01-29 | 2025-01-30 | 2025-02-26 |
| 2 | 2025-02-26 | 2025-02-27 | 2025-03-26 |
| 3 | 2025-03-26 | 2025-03-27 | 2025-04-23 |
| 4 | 2025-04-23 | 2025-04-24 | 2025-05-21 |
| 5 | 2025-05-21 | 2025-05-22 | 2025-06-18 |
| 6 | 2025-06-18 | 2025-06-19 | 2025-07-16 |
| 7 | 2025-07-16 | 2025-07-17 | 2025-08-13 |
| 8 | 2025-08-13 | 2025-08-14 | 2025-09-10 |
| 9 | 2025-09-10 | 2025-09-11 | 2025-10-08 |
| 10 | 2025-10-08 | 2025-10-09 | 2025-11-05 |
| 11 | 2025-11-05 | 2025-11-06 | 2025-12-03 |
| 12 | 2025-12-03 | 2025-12-04 | 2025-12-31 |
