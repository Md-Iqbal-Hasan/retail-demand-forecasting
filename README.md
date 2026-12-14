# Retail Demand Forecasting

Forecasting daily product demand for a small retail chain. The project starts
from a generated store x product sales dataset and goes through cleaning, EDA,
feature engineering, baseline and statistical models, gradient boosting, and a
forecasting script that produces the next 28 days of demand.

It is built in small steps, one commit per step. See the progress table below.

## Project layout

```
retail-demand-forecasting/
  configs/          settings (paths, seed, forecast horizon)
  data/
    raw/            generated data (not tracked by git)
    processed/      cleaned and feature data (not tracked by git)
  models/           trained models (not tracked by git)
  notebooks/        EDA and experiments
  reports/figures/  saved charts
  scripts/          command line scripts
  src/retail_forecast/   project code
  tests/            unit tests
```

## Setup

```bash
git clone https://github.com/Md-Iqbal-Hasan/retail-demand-forecasting.git
cd retail-demand-forecasting

python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Getting the data

The dataset is generated, so nothing large is stored in the repo.

```bash
python scripts/generate_data.py
```

This writes `sales.csv`, `stores.csv` and `products.csv` to `data/raw/`
(about 110k rows: 5 stores, 20 products, 2023-01-01 to 2025-12-31). Dates,
seed and the data issues can be changed from `configs/config.yaml` or with
command line flags (`--start`, `--end`, `--seed`, `--no-issues`). The columns
are described in [data/README.md](data/README.md).

## Cleaning the data

```bash
python scripts/clean_data.py
```

This reads `data/raw/`, runs the quality checks, cleans the data and writes
`data/processed/sales_clean.csv`. A before/after summary is saved in
[reports/data_quality_report.md](reports/data_quality_report.md).

What the cleaning does:

- removes duplicate rows
- fills missing temperature from the other products of the same store and day
- replaces missing and spiked `units_sold` values with the interpolated value
  of the same weekday in the neighbouring weeks (spike = more than 4x the local
  rolling median)

Changed values are marked with the `units_fixed` and `temperature_filled`
columns in the cleaned file.

## Exploratory analysis

The analysis is in [notebooks/01_eda.ipynb](notebooks/01_eda.ipynb). The charts are
also saved in `reports/figures/` and can be recreated with `python scripts/run_eda.py`.

Main findings:

- Sales grow about 10% a year.
- Friday and Saturday are about 20% above a normal day.
- Demand rises 25-40% in the six days before Eid and falls to about 60% on Eid itself.
- Promotions lift demand by 24% (grocery) to 64% (snacks) at a 30% discount, followed
  by about 5 days of lower sales.
- Beverages follow temperature and the season, the other categories hardly do.
- Last week's and last month's sales on the same weekday are the best predictors.

![Daily total units](reports/figures/01_daily_total.png)

![Eid effect](reports/figures/05_eid_effect.png)

## Features

```bash
python scripts/build_features.py
```

Builds `data/processed/features.csv` with calendar, holiday/Eid, price and
promotion, sales history and static features (the full list is in
[data/README.md](data/README.md)). The forecast is made for the next 28 days
from one cut-off date, so all sales-history features are lagged by at least 28
days. That keeps a row from ever seeing sales it would not have when the
forecast is made.

## Evaluation

All models are compared with the same rolling-origin cross-validation: 12 folds,
each one forecasting the next 28 days for all 100 store-product series from
the sales up to a forecast origin. The test windows are back to back and cover
2025-01-30 to 2025-12-31 (including both Eid periods). The main metric is WAPE
(total absolute error divided by total sales), because the series range from
about 15 to 200 units a day. MAPE, MAE, RMSE and bias are reported as well.

```bash
python scripts/run_baselines.py
```

Baseline results (full tables in [reports/baseline_results.md](reports/baseline_results.md)):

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

![Error by type of day](reports/figures/13_baseline_error_by_segment.png)

## Progress

| Step | What | Status |
|------|------|--------|
| 1 | Project setup | done |
| 2 | Data generation | done |
| 3 | Data loading and validation | done |
| 4 | Exploratory data analysis | done |
| 5 | Feature engineering | done |
| 6 | Baselines and evaluation | done |
| 7 | Statistical models | pending |
| 8 | ML models | pending |
| 9 | Tuning and model comparison | pending |
| 10 | Explainability and error analysis | pending |
| 11 | Forecast pipeline | pending |
| 12 | Tests and CI | pending |
| 13 | Final documentation | pending |

## Author

Md Iqbal Hasan - [GitHub](https://github.com/Md-Iqbal-Hasan)

## License

MIT, see [LICENSE](LICENSE).
