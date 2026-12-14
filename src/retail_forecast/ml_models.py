"""Gradient boosting models (LightGBM and XGBoost) as global forecasters.

One model is trained on all 100 series together, using the feature table from
features.py, and forecasts the whole 28-day window at once. Every sales-based
feature is lagged by at least 28 days, so the same row layout is available for
training rows and for the rows that are forecast.

Target options:
  raw      units sold, squared error
  poisson  units sold, Poisson objective (log link, suits counts)
  ratio    units sold divided by the 28-day average that was available 28 days
           earlier (roll_mean_28), predicted as a ratio and multiplied back.
           Training rows are weighted by that level, so large series count
           more, like in WAPE. This takes the size of a series and its growth
           out of the problem, which trees cannot extrapolate by themselves.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb

from .features import CATEGORICAL_FEATURES, TARGET, feature_columns

LEVEL = "roll_mean_28"

LGB_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.05,
    num_leaves=63,
    min_child_samples=50,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=42,
    verbose=-1,
)

XGB_PARAMS = dict(
    n_estimators=600,
    learning_rate=0.05,
    max_depth=8,
    min_child_weight=20,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    tree_method="hist",
    enable_categorical=True,
    random_state=42,
)


def prepare_inputs(frames: list[pd.DataFrame], columns: list[str]) -> list[pd.DataFrame]:
    """Select the model columns and give the categorical ones a shared dtype."""
    both = pd.concat([f[CATEGORICAL_FEATURES] for f in frames])
    dtypes = {c: pd.CategoricalDtype(sorted(both[c].unique())) for c in CATEGORICAL_FEATURES}
    out = []
    for f in frames:
        x = f[columns].copy()
        for c, dt in dtypes.items():
            x[c] = x[c].astype(dt)
        out.append(x)
    return out


def _build_model(kind: str, target: str, params: dict | None):
    if kind == "lightgbm":
        p = {**LGB_PARAMS, **(params or {})}
        p["objective"] = "poisson" if target == "poisson" else "regression"
        return lgb.LGBMRegressor(**p)
    if kind == "xgboost":
        p = {**XGB_PARAMS, **(params or {})}
        p["objective"] = "count:poisson" if target == "poisson" else "reg:squarederror"
        return xgb.XGBRegressor(**p)
    raise ValueError(f"unknown model {kind!r}")


def make_forecaster(kind: str = "lightgbm", target: str = "ratio", params: dict | None = None, columns: list[str] | None = None):
    """Return a forecaster f(train, test) for the evaluation module.

    train and test must be rows of the feature table. The fitted model of the
    last call is kept in `forecaster.model` (for feature importance).
    """
    if target not in ("raw", "poisson", "ratio"):
        raise ValueError("target must be raw, poisson or ratio")
    cols = columns or feature_columns()

    def forecaster(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        # the first weeks of every series have no sales history yet
        train = train.dropna(subset=[LEVEL, "roll_mean_56", "trend_ratio"])
        x_train, x_test = prepare_inputs([train, test], cols)
        y = train[TARGET].to_numpy(dtype=float)

        weight = None
        if target == "ratio":
            level_train = train[LEVEL].to_numpy(dtype=float)
            y = y / level_train
            weight = level_train

        model = _build_model(kind, target, params)
        model.fit(x_train, y, sample_weight=weight)
        forecaster.model = model
        forecaster.columns = cols

        pred = model.predict(x_test)
        if target == "ratio":
            pred = pred * test[LEVEL].to_numpy(dtype=float)
        return np.clip(pred, 0, None)

    forecaster.model = None
    forecaster.columns = cols
    return forecaster
