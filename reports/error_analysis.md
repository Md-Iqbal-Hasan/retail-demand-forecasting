# Error analysis (tuned LightGBM)

Forecasts of the 12 evaluation folds (33,600 rows). WAPE and bias in percent.

The **noise floor** is the WAPE that a forecast equal to the true mean would still have because daily sales are random. It is estimated by simulation around the model's own forecast, with the noise settings of the data generator (Poisson counts and 8% log-normal variation). **Excess** is WAPE minus noise floor, the part that could in principle still be removed. The floor is an approximation, so excess values close to zero (or slightly below) mean 'at the limit'.

## Overall

| avg units | WAPE % | noise floor % | excess % | bias % |
|---|---|---|---|---|
| 73.5 | 12.0 | 11.0 | 1.0 | -0.6 |

## By type of day

| segment | avg units | WAPE % | noise floor % | excess % | bias % |
|---|---|---|---|---|---|
| Eid period | 84.2 | 13.0 | 10.6 | 2.4 | 2.0 |
| Normal | 68.4 | 12.1 | 11.2 | 0.9 | -0.8 |
| Promotion | 95.6 | 11.3 | 10.1 | 1.2 | -0.9 |

## By store

| store_id | avg units | WAPE % | noise floor % | excess % | bias % |
|---|---|---|---|---|---|
| S01 | 103.4 | 11.1 | 9.9 | 1.2 | -0.7 |
| S02 | 88.0 | 11.4 | 10.4 | 1.0 | -0.8 |
| S03 | 73.1 | 12.0 | 11.1 | 1.0 | -0.5 |
| S04 | 55.5 | 13.2 | 12.1 | 1.1 | -0.8 |
| S05 | 47.4 | 13.5 | 12.9 | 0.7 | -0.3 |

## By category

| category | avg units | WAPE % | noise floor % | excess % | bias % |
|---|---|---|---|---|---|
| Beverages | 93.6 | 12.4 | 10.1 | 2.3 | -0.6 |
| Grocery | 71.8 | 11.7 | 11.2 | 0.5 | -0.7 |
| Household | 34.8 | 15.2 | 14.7 | 0.5 | -0.4 |
| Personal care | 49.0 | 13.2 | 12.8 | 0.4 | -0.1 |
| Snacks | 109.0 | 10.6 | 9.8 | 0.7 | -0.9 |

## By product

| product_name | avg units | WAPE % | noise floor % | excess % | bias % |
|---|---|---|---|---|---|
| Rice 1kg | 130.8 | 9.7 | 9.4 | 0.4 | -1.3 |
| Instant noodles | 149.4 | 9.9 | 9.1 | 0.9 | -1.5 |
| Biscuits | 125.6 | 10.1 | 9.5 | 0.5 | -0.6 |
| Potato chips | 102.0 | 10.9 | 10.1 | 0.8 | -0.8 |
| Bath soap | 86.5 | 11.1 | 10.6 | 0.5 | 0.3 |
| Bottled water 1L | 170.2 | 11.4 | 8.8 | 2.6 | -0.4 |
| Cooking oil 1L | 72.4 | 11.9 | 11.2 | 0.7 | -0.5 |
| Cola 500ml | 123.5 | 12.1 | 9.4 | 2.7 | -1.1 |
| Sugar 1kg | 61.4 | 12.5 | 11.9 | 0.6 | -0.4 |
| Lentils 1kg | 53.1 | 12.7 | 12.6 | 0.1 | -0.1 |
| Chocolate bar | 58.9 | 12.7 | 12.0 | 0.7 | -0.5 |
| Toothpaste | 45.8 | 13.7 | 13.3 | 0.3 | -0.2 |
| Laundry detergent 1kg | 40.4 | 14.2 | 13.9 | 0.2 | -0.5 |
| Fruit juice 1L | 50.0 | 14.5 | 12.8 | 1.7 | -0.6 |
| Hand wash | 37.3 | 14.8 | 14.4 | 0.4 | -0.6 |
| Salt 1kg | 41.0 | 14.9 | 13.8 | 1.1 | -0.6 |
| Dishwashing liquid | 35.0 | 15.6 | 14.7 | 0.9 | -0.4 |
| Tea 400g | 30.8 | 16.0 | 15.6 | 0.4 | 0.7 |
| Tissue box | 28.9 | 16.2 | 15.9 | 0.3 | -0.3 |
| Shampoo | 26.4 | 16.9 | 16.5 | 0.3 | -0.7 |

## By size of the series

Series are split into four equal groups by their average daily units in 2025.

| volume_tier | avg units | WAPE % | noise floor % | excess % | bias % |
|---|---|---|---|---|---|
| smallest 25% | 27.6 | 16.8 | 16.3 | 0.4 | -0.2 |
| 25-50% | 45.3 | 13.9 | 13.4 | 0.5 | -0.3 |
| 50-75% | 74.7 | 12.1 | 11.1 | 1.0 | -0.5 |
| largest 25% | 146.4 | 10.5 | 9.1 | 1.4 | -0.9 |

## By weekday

| weekday | avg units | WAPE % | noise floor % | excess % | bias % |
|---|---|---|---|---|---|
| Fri | 88.0 | 11.2 | 10.3 | 0.9 | -1.1 |
| Mon | 67.4 | 12.2 | 11.3 | 0.9 | -0.3 |
| Sat | 83.9 | 11.8 | 10.5 | 1.2 | -0.6 |
| Sun | 69.9 | 12.2 | 11.2 | 1.0 | -0.7 |
| Thu | 72.1 | 12.1 | 11.0 | 1.0 | -0.7 |
| Tue | 66.0 | 12.6 | 11.3 | 1.3 | -0.5 |
| Wed | 67.0 | 12.1 | 11.3 | 0.8 | -0.5 |

## By discount

| discount_pct | avg units | WAPE % | noise floor % | excess % | bias % |
|---|---|---|---|---|---|
| 0.0 | 68.9 | 12.1 | 11.2 | 0.9 | -0.6 |
| 10.0 | 78.4 | 12.2 | 10.9 | 1.3 | 0.2 |
| 15.0 | 92.2 | 11.5 | 10.3 | 1.2 | -0.5 |
| 20.0 | 89.1 | 11.7 | 10.3 | 1.4 | -1.0 |
| 25.0 | 106.5 | 10.9 | 9.7 | 1.2 | -1.7 |
| 30.0 | 114.8 | 11.2 | 9.6 | 1.5 | -0.8 |

## By days ahead

| horizon_week | avg units | WAPE % | noise floor % | excess % | bias % |
|---|---|---|---|---|---|
| days 1-7 | 74.3 | 11.8 | 10.9 | 0.9 | -1.1 |
| days 15-21 | 72.1 | 12.1 | 11.0 | 1.1 | -0.4 |
| days 22-28 | 73.9 | 11.9 | 10.9 | 1.0 | -0.7 |
| days 8-14 | 73.5 | 12.1 | 10.9 | 1.2 | -0.3 |

## By month

| month | avg units | WAPE % | noise floor % | excess % | bias % |
|---|---|---|---|---|---|
| 2025-01 | 83.1 | 11.8 | 10.4 | 1.4 | -4.0 |
| 2025-02 | 76.8 | 11.8 | 10.6 | 1.2 | -2.6 |
| 2025-03 | 81.3 | 11.8 | 10.6 | 1.2 | -1.0 |
| 2025-04 | 74.4 | 11.5 | 10.9 | 0.6 | -0.1 |
| 2025-05 | 74.6 | 11.8 | 10.9 | 0.9 | -0.2 |
| 2025-06 | 71.6 | 12.4 | 11.2 | 1.1 | 2.7 |
| 2025-07 | 68.7 | 12.0 | 11.1 | 0.9 | -1.8 |
| 2025-08 | 69.8 | 12.4 | 11.2 | 1.2 | -0.4 |
| 2025-09 | 69.8 | 12.2 | 11.2 | 1.0 | -1.3 |
| 2025-10 | 70.7 | 12.1 | 11.2 | 0.9 | 0.1 |
| 2025-11 | 73.4 | 12.0 | 11.1 | 0.9 | -0.3 |
| 2025-12 | 76.7 | 12.1 | 10.7 | 1.3 | -1.7 |

## Series with the largest excess over the noise floor

| store_id | product_name | avg units | WAPE % | noise floor % | excess % | bias % |
|---|---|---|---|---|---|---|
| S01 | Bottled water 1L | 240.0 | 11.5 | 8.2 | 3.3 | 0.1 |
| S01 | Cola 500ml | 174.5 | 11.8 | 8.6 | 3.2 | -0.9 |
| S02 | Bottled water 1L | 205.1 | 11.5 | 8.4 | 3.1 | -0.6 |
| S02 | Cola 500ml | 147.5 | 12.0 | 9.1 | 2.9 | -1.7 |
| S03 | Cola 500ml | 122.9 | 12.2 | 9.5 | 2.7 | -0.9 |
| S01 | Fruit juice 1L | 72.4 | 14.0 | 11.3 | 2.7 | -0.1 |
| S04 | Bottled water 1L | 129.9 | 12.0 | 9.5 | 2.5 | -1.4 |
| S04 | Cola 500ml | 94.9 | 12.3 | 10.1 | 2.3 | -1.6 |

## Days where the total over all series is furthest off

| date | actual | forecast | error % | weekday |
|---|---|---|---|---|
| 2025-06-03 | 7758 | 8839.0 | 13.9 | Tue |
| 2025-06-07 | 4779 | 5335.0 | 11.6 | Sat |
| 2025-06-04 | 8101 | 8864.0 | 9.4 | Wed |
| 2025-06-05 | 8538 | 9333.0 | 9.3 | Thu |
| 2025-03-29 | 12461 | 11523.0 | -7.5 | Sat |
| 2025-03-25 | 9802 | 9107.0 | -7.1 | Tue |
| 2025-06-01 | 8679 | 9286.0 | 7.0 | Sun |
| 2025-06-02 | 8365 | 8942.0 | 6.9 | Mon |

## Check 1: beverages and unusual weather

The model knows the season's average temperature but not the real temperature (not known 28 days ahead). If weather surprises drive the errors, the error of the beverage series should move with the difference between real and seasonal temperature, and the other categories should not.

Correlation between the relative forecast error and the temperature difference:

| group | correlation |
|---|---|
| Beverages | 0.213 |
| Other categories | 0.008 |

| temperature vs seasonal average | average error % (actual vs forecast) |
|---|---|
| more than 2 C colder | -5.8 |
| 0.5 to 2 C colder | -2.5 |
| within 0.5 C | 0.4 |
| 0.5 to 2 C warmer | 2.7 |
| more than 2 C warmer | 6.5 |

## Check 2: the two Eid periods of 2025

Six days before to one day after each Eid, all series added up.

| event | actual | forecast | bias % | WAPE % |
|---|---|---|---|---|
| Eid-ul-Fitr 2025-03-31 | 73938 | 71335.0 | -3.5 | 12.0 |
| Eid-ul-Adha 2025-06-07 | 60813 | 66150.0 | 8.8 | 14.2 |

## Forecasts added up

Errors shrink when forecasts are added up over products, stores or days, because the random parts cancel.

| level | WAPE | bias |
|---|---|---|
| store + product + day (as forecast) | 12.0 | -0.6 |
| store + product + week | 5.6 | -0.6 |
| store + day (all products) | 3.4 | -0.6 |
| product + day (all stores) | 6.1 | -0.6 |
| category + day | 3.7 | -0.6 |
| all series, per day | 2.3 | -0.6 |
| all series, per week | 1.6 | -0.6 |

## Calibration

Average forecast and average actual by forecast decile (1 = smallest forecasts).

| decile | forecast | actual |
|---|---|---|
| 1.0 | 20.0 | 20.3 |
| 2.0 | 28.0 | 28.1 |
| 3.0 | 34.7 | 35.0 |
| 4.0 | 42.1 | 42.3 |
| 5.0 | 50.4 | 50.5 |
| 6.0 | 61.2 | 61.4 |
| 7.0 | 75.9 | 76.3 |
| 8.0 | 96.0 | 96.6 |
| 9.0 | 128.1 | 129.4 |
| 10.0 | 193.5 | 194.9 |
