"""Simple forecasting baselines.

Every function follows the forecaster interface used in evaluation.py:
f(train, test) -> forecasts for the rows of `test`. They only look at sales up
to the last date in `train` (the forecast origin).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["store_id", "product_id"]


def _sales_lookup(train: pd.DataFrame) -> pd.Series:
    return train.set_index(["date"] + KEY)["units_sold"]


def _values_on(lookup: pd.Series, dates, test: pd.DataFrame) -> np.ndarray:
    """Sales of each test row's series on the given dates (one date per row)."""
    idx = pd.MultiIndex.from_arrays([pd.DatetimeIndex(dates), test["store_id"].to_numpy(), test["product_id"].to_numpy()])
    return lookup.reindex(idx).to_numpy(dtype=float)


def _days_ahead(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    origin = train["date"].max()
    ahead = (test["date"] - origin).dt.days
    if ahead.min() < 1:
        raise ValueError("test rows must come after the last training date")
    return ahead


def naive(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Repeat the last observed day."""
    _days_ahead(train, test)
    origin = train["date"].max()
    return _values_on(_sales_lookup(train), np.full(len(test), origin), test)


def seasonal_naive(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Repeat the last observed week: each day gets the value of the same weekday."""
    ahead = _days_ahead(train, test)
    weeks_back = np.ceil(ahead.to_numpy() / 7).astype(int)
    src = test["date"] - pd.to_timedelta(7 * weeks_back, unit="D")
    return _values_on(_sales_lookup(train), src, test)


def moving_average(train: pd.DataFrame, test: pd.DataFrame, window: int = 28) -> np.ndarray:
    """Flat forecast: the average of the last `window` days."""
    _days_ahead(train, test)
    origin = train["date"].max()
    recent = train[train["date"] > origin - pd.Timedelta(days=window)]
    mean = recent.groupby(KEY)["units_sold"].mean().rename("mean").reset_index()
    return test[KEY].merge(mean, on=KEY, how="left")["mean"].to_numpy(dtype=float)


def weekday_average(train: pd.DataFrame, test: pd.DataFrame, weeks: int = 4) -> np.ndarray:
    """Average of the last `weeks` observations of the same weekday."""
    ahead = _days_ahead(train, test)
    first = np.ceil(ahead.to_numpy() / 7).astype(int)
    lookup = _sales_lookup(train)
    values = []
    for j in range(weeks):
        src = test["date"] - pd.to_timedelta(7 * (first + j), unit="D")
        values.append(_values_on(lookup, src, test))
    return np.nanmean(np.vstack(values), axis=0)


def seasonal_naive_year(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Same weekday one year ago (364 days back)."""
    _days_ahead(train, test)
    src = test["date"] - pd.Timedelta(days=364)
    return _values_on(_sales_lookup(train), src, test)


BASELINES = {
    "Naive": naive,
    "Seasonal naive (1 week)": seasonal_naive,
    "Moving average (28 days)": moving_average,
    "Weekday average (4 weeks)": weekday_average,
    "Seasonal naive (1 year)": seasonal_naive_year,
}
