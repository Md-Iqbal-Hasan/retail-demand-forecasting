"""Time-based cross-validation (rolling origin, expanding window).

Each fold picks a forecast origin. The model may use everything up to and
including the origin and has to forecast the next `horizon` days. The next
fold moves the origin forward by one horizon, so the test windows follow each
other without overlapping and cover one stretch of time.

A forecaster is any function f(train, test) -> array of forecasts, one per row
of `test` (same order). `train` holds all rows up to the origin, `test` the
rows of the forecast window.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .features import add_holiday_features


@dataclass
class Fold:
    number: int
    origin: pd.Timestamp  # last day the model may use
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def make_folds(last_date, n_folds: int = 12, horizon: int = 28) -> list[Fold]:
    """Folds whose test windows end at last_date and go back in steps of `horizon` days."""
    last_date = pd.Timestamp(last_date)
    folds = []
    for i in range(n_folds):
        test_end = last_date - pd.Timedelta(days=horizon * (n_folds - 1 - i))
        test_start = test_end - pd.Timedelta(days=horizon - 1)
        folds.append(Fold(i + 1, test_start - pd.Timedelta(days=1), test_start, test_end))
    return folds


def run_backtest(
    df: pd.DataFrame,
    forecaster: Callable[[pd.DataFrame, pd.DataFrame], np.ndarray],
    folds: list[Fold],
    model_name: str,
    target: str = "units_sold",
) -> pd.DataFrame:
    """Run one forecaster over all folds and return actual and forecast per row."""
    parts = []
    for fold in folds:
        train = df[df["date"] <= fold.origin]
        test = df[(df["date"] >= fold.test_start) & (df["date"] <= fold.test_end)]
        pred = np.asarray(forecaster(train, test), dtype=float)
        if len(pred) != len(test):
            raise ValueError(f"{model_name}: got {len(pred)} forecasts for {len(test)} rows")

        out = test[["date", "store_id", "product_id"]].copy()
        out["actual"] = test[target].to_numpy()
        out["forecast"] = pred
        out["fold"] = fold.number
        out["horizon_day"] = (test["date"] - fold.origin).dt.days.to_numpy()
        out["model"] = model_name
        parts.append(out)
    return pd.concat(parts, ignore_index=True)


def add_segments(results: pd.DataFrame, sales: pd.DataFrame) -> pd.DataFrame:
    """Label each forecast row as Eid period, Promotion or Normal, plus its category."""
    out = results.merge(
        sales[["date", "store_id", "product_id", "promo_flag"]],
        on=["date", "store_id", "product_id"],
        how="left",
    )
    flags = add_holiday_features(out[["date"]].drop_duplicates())
    eid = (flags["in_pre_eid_window"] == 1) | (flags["is_eid_period"] == 1)
    eid_dates = set(flags.loc[eid, "date"])

    out["segment"] = np.where(
        out["date"].isin(eid_dates),
        "Eid period",
        np.where(out["promo_flag"] == 1, "Promotion", "Normal"),
    )
    return out
