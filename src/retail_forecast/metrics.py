"""Forecast accuracy metrics.

All metrics compare a forecast with the actual units sold.

- WAPE: total absolute error divided by total actual sales. Works across
  series of very different size, so it is the main metric of this project.
- MAPE: mean of the absolute percentage errors of single rows. Rows with
  actual = 0 are skipped.
- MAE, RMSE: in units.
- Bias: (total forecast - total actual) / total actual. Positive means the
  forecast is too high.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def wape(actual, forecast) -> float:
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.abs(forecast - actual).sum() / actual.sum())


def mape(actual, forecast) -> float:
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    mask = actual != 0
    return float(np.mean(np.abs(forecast[mask] - actual[mask]) / np.abs(actual[mask])))


def rmse(actual, forecast) -> float:
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.sqrt(np.mean((forecast - actual) ** 2)))


def mae(actual, forecast) -> float:
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float(np.mean(np.abs(forecast - actual)))


def bias(actual, forecast) -> float:
    actual, forecast = np.asarray(actual, float), np.asarray(forecast, float)
    return float((forecast - actual).sum() / actual.sum())


def metrics_table(df: pd.DataFrame, by=None, actual: str = "actual", forecast: str = "forecast") -> pd.DataFrame:
    """Metrics for a long table of actuals and forecasts, optionally per group.

    WAPE, MAPE and bias are returned in percent.
    """
    d = df.copy()
    d["_err"] = d[forecast] - d[actual]
    d["_abs"] = d["_err"].abs()
    d["_sq"] = d["_err"] ** 2
    d["_ape"] = np.where(d[actual] != 0, d["_abs"] / d[actual].abs().replace(0, np.nan), np.nan)

    def summarize(g):
        return pd.Series(
            {
                "rows": len(g),
                "WAPE": g["_abs"].sum() / g[actual].sum() * 100,
                "MAPE": g["_ape"].mean() * 100,
                "MAE": g["_abs"].mean(),
                "RMSE": np.sqrt(g["_sq"].mean()),
                "Bias": g["_err"].sum() / g[actual].sum() * 100,
            }
        )

    if by is None:
        return summarize(d).to_frame().T
    return d.groupby(by).apply(summarize, include_groups=False).reset_index()
