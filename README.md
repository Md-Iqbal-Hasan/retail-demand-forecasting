# Retail Demand Forecasting

An end-to-end machine learning project that forecasts daily product demand for a
retail chain, from data generation and cleaning to statistical and ML models,
explainability, and a reproducible forecasting pipeline.

> **Status:** 🚧 In progress — built step by step, one commit per milestone.

## Goals

- Build a reproducible retail sales dataset (store × product × day)
- Explore trend, seasonality, promotions, and holiday effects
- Engineer time-series features (calendar, lag, rolling, price/promo)
- Compare baselines, statistical models, and gradient-boosted ML models
- Evaluate with time-based cross-validation (MAPE, WAPE, RMSE, bias)
- Explain model behavior (SHAP) and analyze errors
- Ship a clean training / inference pipeline with tests and CI

## Project Structure

```
retail-demand-forecasting/
├── configs/            # YAML configuration
├── data/
│   ├── raw/            # Raw / generated data (git-ignored)
│   └── processed/      # Cleaned & feature-ready data (git-ignored)
├── models/             # Trained model artifacts (git-ignored)
├── notebooks/          # EDA and experiments
├── reports/
│   └── figures/        # Generated charts
├── scripts/            # CLI entry points
├── src/
│   └── retail_forecast/  # Python package
├── tests/              # Unit tests
├── requirements.txt
└── README.md
```

## Getting Started

```bash
git clone https://github.com/Md-Iqbal-Hasan/retail-demand-forecasting.git
cd retail-demand-forecasting

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Roadmap

| # | Milestone | Status |
|---|-----------|--------|
| 1 | Project setup | ✅ |
| 2 | Data generation | ⬜ |
| 3 | Data loading & validation | ⬜ |
| 4 | Exploratory data analysis | ⬜ |
| 5 | Feature engineering | ⬜ |
| 6 | Baselines & evaluation | ⬜ |
| 7 | Statistical models | ⬜ |
| 8 | ML models | ⬜ |
| 9 | Hyperparameter tuning & comparison | ⬜ |
| 10 | Explainability & error analysis | ⬜ |
| 11 | Forecast pipeline | ⬜ |
| 12 | Tests & CI | ⬜ |
| 13 | Final documentation | ⬜ |

## Author

**Md Iqbal Hasan** — Machine Learning Engineer
[GitHub](https://github.com/Md-Iqbal-Hasan)

## License

Released under the [MIT License](LICENSE).
