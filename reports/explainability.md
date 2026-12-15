# Explaining the forecasts (SHAP)

Tuned LightGBM with the ratio target. For each of the 12 evaluation folds the model is trained on the data before the forecast origin and explained on the 2,800 rows it forecasts (33,600 rows in total).

The model predicts the ratio of units sold to the recent 28-day level, so SHAP values are in ratio units: an effect of +0.20 raises the forecast by 20% of the usual level. SHAP values add up exactly to the prediction (checked), and they describe what the model uses, not what causes sales.

## Features by mean absolute SHAP value

| feature | mean |SHAP| | SHAP share % | gain share % | SHAP rank | gain rank |
|---|---|---|---|---|---|
| is_weekend | 0.062 | 13.900 | 12.000 | 1 | 2 |
| discount_pct | 0.055 | 12.300 | 20.800 | 2 | 1 |
| dayofweek | 0.039 | 8.900 | 6.800 | 3 | 5 |
| trend_ratio | 0.035 | 7.900 | 4.500 | 4 | 8 |
| promo_flag | 0.028 | 6.400 | 8.100 | 5 | 3 |
| roll_std_28 | 0.027 | 6.100 | 3.200 | 6 | 10 |
| promo_run_day | 0.023 | 5.200 | 5.800 | 7 | 6 |
| product_id | 0.021 | 4.600 | 5.400 | 8 | 7 |
| days_since_promo | 0.015 | 3.400 | 7.100 | 9 | 4 |
| in_pre_eid_window | 0.014 | 3.200 | 3.200 | 10 | 9 |
| days_since_last_eid | 0.013 | 2.800 | 2.200 | 11 | 14 |
| day_of_year | 0.012 | 2.800 | 2.300 | 12 | 12 |
| unit_price | 0.007 | 1.500 | 2.500 | 13 | 11 |
| week_of_year | 0.007 | 1.500 | 1.300 | 14 | 16 |
| store_id | 0.006 | 1.400 | 0.200 | 15 | 36 |

## Feature groups

| group | share of total effect (%) |
|---|---|
| Price and promotion | 30.2 |
| Calendar | 28.9 |
| Sales history | 20.5 |
| Holidays and Eid | 10.1 |
| Store and product | 9.2 |
| Climate | 1.1 |

## Learned effects

Sum of the SHAP values of a feature group, averaged over the rows.

Promotion (price and promotion features) by discount and category:

| discount (%) | Beverages | Grocery | Household | Personal care | Snacks |
|---|---|---|---|---|---|
| 0.000 | -0.064 | -0.056 | -0.076 | -0.073 | -0.071 |
| 10.000 | 0.119 | 0.080 | 0.118 | 0.111 | 0.148 |
| 15.000 | 0.229 | 0.156 | 0.212 | 0.206 | 0.257 |
| 20.000 | 0.318 | 0.234 | 0.324 | 0.316 | 0.379 |
| 25.000 | 0.457 | 0.353 | 0.462 | 0.458 | 0.520 |
| 30.000 | 0.605 | 0.471 | 0.642 | 0.634 | 0.724 |

Check against the data: average units sold divided by the recent level (actual) and the model's prediction for the same rows, by discount and category.

| category | discount (%) | actual | predicted |
|---|---|---|---|
| Beverages | 0 | 0.94 | 0.93 |
| Beverages | 15 | 1.25 | 1.25 |
| Beverages | 30 | 1.61 | 1.61 |
| Grocery | 0 | 0.97 | 0.97 |
| Grocery | 15 | 1.14 | 1.12 |
| Grocery | 30 | 1.39 | 1.39 |
| Household | 0 | 0.93 | 0.93 |
| Household | 15 | 1.26 | 1.27 |
| Household | 30 | 1.75 | 1.75 |
| Personal care | 0 | 0.94 | 0.93 |
| Personal care | 15 | 1.24 | 1.23 |
| Personal care | 30 | 1.73 | 1.73 |
| Snacks | 0 | 0.94 | 0.93 |
| Snacks | 15 | 1.31 | 1.30 |
| Snacks | 30 | 1.86 | 1.80 |

Holiday and Eid features by days to Eid:

| days to Eid | effect |
|---|---|
| -14.000 | -0.020 |
| -13.000 | -0.019 |
| -12.000 | -0.020 |
| -11.000 | -0.021 |
| -10.000 | -0.019 |
| -9.000 | -0.019 |
| -8.000 | -0.004 |
| -7.000 | -0.008 |
| -6.000 | 0.257 |
| -5.000 | 0.309 |
| -4.000 | 0.282 |
| -3.000 | 0.294 |
| -2.000 | 0.288 |
| -1.000 | 0.291 |
| -0.000 | -0.394 |
| 1.000 | -0.378 |
| 2.000 | -0.029 |
| 3.000 | -0.029 |
| 4.000 | -0.032 |
| 5.000 | -0.027 |

Calendar features by weekday:

| weekday | effect |
|---|---|
| Mon | -0.072 |
| Tue | -0.099 |
| Wed | -0.095 |
| Thu | -0.027 |
| Fri | 0.184 |
| Sat | 0.149 |
| Sun | -0.048 |
