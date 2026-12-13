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

## Progress

| Step | What | Status |
|------|------|--------|
| 1 | Project setup | done |
| 2 | Data generation | done |
| 3 | Data loading and validation | done |
| 4 | Exploratory data analysis | pending |
| 5 | Feature engineering | pending |
| 6 | Baselines and evaluation | pending |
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
