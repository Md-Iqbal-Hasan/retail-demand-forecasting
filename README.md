# Retail Demand Forecasting

[![CI](https://github.com/Md-Iqbal-Hasan/retail-demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/Md-Iqbal-Hasan/retail-demand-forecasting/actions/workflows/ci.yml)

Forecasting the daily units sold for every product in every store of a small
retail chain, 28 days ahead. The project covers data generation and cleaning,
exploratory analysis, feature engineering, baselines, statistical and gradient
boosting models, tuning, explanations, error analysis, and a command line
pipeline that produces the next 28 days of demand.

The data is generated (5 stores, 20 products, 2023-01-01 to 2025-12-31), so the
whole project can be reproduced from the scripts without any download. The full
write-up is in [docs/project_report.md](docs/project_report.md).

## Results

All models were tested on the same 12 back-to-back 28-day windows covering 2025,
each time trained only on data from before the window. The main metric is WAPE
(total absolute error divided by total sales).

| Model | WAPE | MAE (units) | Bias |
|-------|-----:|------------:|-----:|
| Ensemble (tuned LightGBM + tuned XGBoost + SARIMAX) | 11.86% | 8.71 | -0.2% |
| LightGBM, tuned | 11.99% | 8.81 | -0.7% |
| XGBoost, tuned | 12.00% | 8.81 | -0.7% |
| SARIMAX (promotion and Eid regressors) | 12.40% | 9.11 | +0.7% |
| SARIMA | 19.70% | 14.47 | +1.8% |
| Weekday average (best baseline) | 20.11% | 14.78 | -0.4% |

![All models](reports/figures/20_model_comparison.png)

- The big gain comes from knowing the promotion plan and the Eid dates in advance
  (about 20% down to about 12% WAPE), not from the choice of model. Models without
  these inputs stay near the baseline.
- Daily sales are random, so even a forecast that is exactly right on average would
  have a WAPE of about 11% (estimated by simulation). The best models are within
  about one point of that.
- Errors shrink when forecasts are added up: 5.6% for a store and product per week,
  2.3% for all series per day.
- Beverage errors follow unusual weather, and the forecasts around the two 2025 Eid
  periods are the least accurate (only two Eid events of each kind are in the training
  data). Details are in the [error analysis](reports/error_analysis.md).

The data is synthetic and its effects are regular, so the size of these gains
should not be expected on real sales data. See the limitations in the
[report](docs/project_report.md#12-limitations-and-possible-next-steps).

## Quick start

```bash
git clone https://github.com/Md-Iqbal-Hasan/retail-demand-forecasting.git
cd retail-demand-forecasting

python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Forecast the next 28 days (about 3 minutes):

```bash
python scripts/generate_data.py      # raw data in data/raw/
python scripts/clean_data.py         # cleaned sales in data/processed/
python scripts/train.py              # trains LightGBM and XGBoost, saves them to models/
python scripts/forecast.py           # forecast for the 28 days after the last sales day
```

The forecast is written to `forecasts/` (the file for 2026-01-01 to 2026-01-28 is
included as an example). The default model is the ensemble; `--model lightgbm` takes
seconds, because the SARIMAX part is fitted at forecast time.

**Promotion plan.** Promotions change demand a lot. Give the plan for the next 28
days as a CSV with `date`, `store_id`, `product_id` and `discount_pct` (see
[examples/promo_plan.csv](examples/promo_plan.csv)):

```bash
python scripts/forecast.py --promo-plan examples/promo_plan.csv
```

Without a plan, no promotions are assumed. With `--origin 2025-12-03` (after
`train.py --origin 2025-12-03`) the script forecasts a past period using its real
plan and prints the error against the actual sales.

![Forecast](reports/figures/29_forecast.png)

## Reproducing all results

The scripts run in this order. Times are for one CPU core. The slow ones store
finished folds or trials, so they can be stopped and started again.

| Script | What it does | Time |
|--------|--------------|------|
| `generate_data.py`, `clean_data.py` | data and cleaning report | seconds |
| `run_eda.py` | charts for the exploratory analysis ([notebook](notebooks/01_eda.ipynb)) | seconds |
| `build_features.py` | feature table | seconds |
| `run_baselines.py` | baselines and the 12-fold backtest | seconds |
| `run_statistical_models.py` | ETS, SARIMA, SARIMAX | about 25 min |
| `run_ml_models.py` | LightGBM and XGBoost variants | about 10 min |
| `tune_models.py --model lightgbm --n-trials 60` | Optuna search | about 12 min |
| `tune_models.py --model xgboost --n-trials 30` | Optuna search | about 8 min |
| `run_model_comparison.py` | tuned models, ensemble, comparison | about 4 min |
| `run_explainability.py` | SHAP analysis | about 2 min |
| `run_error_analysis.py` | error breakdowns | seconds |

`run_model_comparison.py` reads the folds stored by the two model scripts before it,
and `run_error_analysis.py` those of the comparison. The reports end up in
`reports/`, the charts in `reports/figures/`.

## Project layout

| Folder or file | Contents |
|----------------|----------|
| `configs/` | settings (paths, seed, folds, features) and the tuned parameters |
| `data/` | generated data (not tracked); [data/README.md](data/README.md) describes the columns |
| `docs/` | project report |
| `examples/` | example promotion plan |
| `forecasts/` | forecast output |
| `models/` | trained models (not tracked) |
| `notebooks/` | exploratory analysis |
| `reports/` | result tables (markdown, CSV); the charts are in `reports/figures/` |
| `scripts/` | command line scripts (listed above) |
| `src/retail_forecast/` | the code, see the next table |
| `tests/` | pytest tests |
| `.github/workflows/` | CI |
| `requirements.txt`, `pytest.ini`, `ruff.toml` | dependencies and tool settings |

The code in `src/retail_forecast/`:

| Part | Modules |
|------|---------|
| Data | `data_generation`, `data_loading`, `validation`, `cleaning` |
| Features | `features` |
| Models | `baselines`, `statistical_models`, `ml_models`, `tuning` |
| Evaluation | `evaluation`, `metrics` |
| Analysis | `eda`, `explain`, `error_analysis` |
| Reporting | `report_plots`, `reporting` |
| Forecast pipeline | `pipeline` |

## Tests

```bash
pytest -q          # 100 tests, about 15 to 25 seconds
ruff check .
```

The tests use a few months of generated data and need nothing from `data/`.
Among other things they check that features never use sales less than 28 days old,
and that the features built for a forecast window equal the features of the real
data when the real promotion plan is given. GitHub Actions runs the linter and the
tests on Python 3.11 and 3.12 for every push, and runs the data scripts from an
empty `data/` folder.

## More documentation

- [docs/project_report.md](docs/project_report.md): the full report
- [data/README.md](data/README.md): columns, how the demand is built, feature list
- [reports/model_comparison.md](reports/model_comparison.md): all models, tuning, paired comparison
- [reports/explainability.md](reports/explainability.md) and [reports/error_analysis.md](reports/error_analysis.md)

## Author

Md Iqbal Hasan - [GitHub](https://github.com/Md-Iqbal-Hasan)

## License

MIT, see [LICENSE](LICENSE).
