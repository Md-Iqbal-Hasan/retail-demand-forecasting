"""Statistical forecasting models, fitted separately for every store/product series.

All models work on the log of units sold, so the weekly pattern and growth act
as percentages (multiplicative) instead of fixed unit amounts. Forecasts are
brought back to units with exp() and a small correction for the log
transform (exp of half the residual variance), otherwise they would come out
slightly too low.

Only the last `history_days` days before the forecast origin are used, which
keeps the fits fast and focuses on the recent level.

Models:
  ets      Holt-Winters exponential smoothing: damped additive trend and
           additive weekly seasonality (on the log scale).
  sarima   SARIMA(1,1,1)(0,1,1,7).
  sarimax  The same SARIMA with extra regressors that are known in advance:
           discount, the days after a promotion, the six days before Eid,
           Eid itself and public holidays.

These models need the feature table as input (not only sales), because the
sarimax model reads the promotion and Eid columns from it.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

KEY = ["store_id", "product_id"]
SEASON = 7

EXOG_COLUMNS = ["discount", "post_promo", "pre_eid", "eid_period", "holiday"]


def make_exog(df: pd.DataFrame) -> pd.DataFrame:
    """Regressors for sarimax, built from columns of the feature table."""
    out = pd.DataFrame(index=df.index)
    out["discount"] = df["discount_pct"] / 100
    out["post_promo"] = ((df["promo_flag"] == 0) & df["days_since_promo"].between(1, 5)).astype(float)
    out["pre_eid"] = df["in_pre_eid_window"].astype(float)
    out["eid_period"] = df["is_eid_period"].astype(float)
    out["holiday"] = df["is_holiday"].astype(float)
    return out[EXOG_COLUMNS]


def _ets(y: np.ndarray, horizon: int, **_):
    model = ExponentialSmoothing(
        y,
        trend="add",
        damped_trend=True,
        seasonal="add",
        seasonal_periods=SEASON,
        initialization_method="estimated",
    ).fit()
    return model.forecast(horizon), np.var(model.resid)


def _sarima(y: np.ndarray, horizon: int, **_):
    res = SARIMAX(y, order=(1, 1, 1), seasonal_order=(0, 1, 1, SEASON)).fit(disp=False, maxiter=100)
    resid = res.resid[2 * SEASON :]  # skip the start-up values
    return res.forecast(horizon), np.var(resid)


def _sarimax(y: np.ndarray, horizon: int, exog_train=None, exog_future=None):
    # a regressor that never changes in the history cannot be estimated
    keep = exog_train.std(axis=0) > 0
    res = SARIMAX(
        y,
        exog=exog_train[:, keep],
        order=(1, 1, 1),
        seasonal_order=(0, 1, 1, SEASON),
    ).fit(disp=False, maxiter=100)
    resid = res.resid[2 * SEASON :]
    return res.forecast(horizon, exog=exog_future[:, keep]), np.var(resid)


FITTERS = {"ets": _ets, "sarima": _sarima, "sarimax": _sarimax}


def make_forecaster(kind: str, history_days: int = 365):
    """Return a forecaster f(train, test) for the evaluation module.

    The returned function has a `fallbacks` list that collects the series for
    which the model could not be fitted; those get the mean of their last 28
    days instead.
    """
    if kind not in FITTERS:
        raise ValueError(f"unknown model {kind!r}, choose from {list(FITTERS)}")
    fit = FITTERS[kind]

    def forecaster(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
        origin = train["date"].max()
        ahead = (test["date"] - origin).dt.days.to_numpy()
        horizon = int(ahead.max())
        start = origin - pd.Timedelta(days=history_days - 1)
        recent = train[train["date"] >= start]

        exog_all = make_exog(recent) if kind == "sarimax" else None
        exog_future_all = make_exog(test) if kind == "sarimax" else None

        pred = np.full(len(test), np.nan)
        train_groups = recent.groupby(KEY).indices
        test_groups = test.groupby(KEY).indices

        for key, test_pos in test_groups.items():
            hist_pos = train_groups[key]
            hist = recent.iloc[hist_pos].sort_values("date")
            y = np.log(hist["units_sold"].to_numpy(dtype=float))

            kwargs = {}
            if kind == "sarimax":
                kwargs["exog_train"] = exog_all.loc[hist.index].to_numpy()
                future = test.iloc[test_pos].sort_values("date")
                kwargs["exog_future"] = exog_future_all.loc[future.index].to_numpy()

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    log_fc, resid_var = fit(y, horizon, **kwargs)
                fc = np.exp(np.asarray(log_fc) + 0.5 * resid_var)
                if not np.all(np.isfinite(fc)):
                    raise ValueError("non-finite forecast")
            except Exception:
                forecaster.fallbacks.append(key)
                fc = np.full(horizon, hist["units_sold"].tail(28).mean())

            pred[test_pos] = fc[ahead[test_pos] - 1]
        return pred

    forecaster.fallbacks = []
    return forecaster
