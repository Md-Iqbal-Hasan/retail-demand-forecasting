"""Feature engineering for the 28-day demand forecast.

The forecast is made from a single cut-off date for the next `horizon` days,
so every feature that is built from past sales is shifted by at least
`horizon` days. A row for date d only uses sales up to d - horizon. With a
28-day horizon the shifts of 28, 35, 42 ... days still point to the same
weekday, which is the strongest pattern in the data.

What is assumed to be known in advance:
  - the calendar, public holidays and Eid dates
  - the price and promotion plan (unit_price, discount_pct, promo_flag)
  - store and product details

Temperature is not known 28 days ahead, so the raw temperature column is kept
in the table but is not part of the model features. A climatology (average
temperature for that store and week of the year) is used instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data_generation import EID_UL_ADHA, EID_UL_FITR, FIXED_HOLIDAYS

SERIES = ["store_id", "product_id"]
TARGET = "units_sold"

CALENDAR_FEATURES = [
    "dayofweek",
    "is_weekend",
    "day_of_month",
    "is_month_end",
    "week_of_year",
    "month",
    "quarter",
    "day_of_year",
]

HOLIDAY_FEATURES = [
    "is_holiday",
    "days_to_next_holiday",
    "days_since_last_holiday",
    "days_to_next_eid",
    "days_since_last_eid",
    "next_eid_is_fitr",
    "in_pre_eid_window",
    "is_eid_period",
]

PRICE_PROMO_FEATURES = [
    "unit_price",
    "regular_price",
    "discount_pct",
    "promo_flag",
    "promo_run_day",
    "days_since_promo",
    "discount_pct_lag_h",
]

CLIMATE_FEATURES = ["temp_climatology"]

STATIC_FEATURES = ["store_id", "product_id", "category", "city", "store_size", "base_price"]

CATEGORICAL_FEATURES = ["store_id", "product_id", "category", "city", "store_size"]


def demand_feature_names(horizon: int, lags, windows) -> list[str]:
    names = [f"lag_{lag}" for lag in lags]
    names += [f"roll_mean_{w}" for w in windows]
    names += ["roll_std_28", "same_weekday_mean_4", "trend_ratio"]
    return names


def feature_columns(horizon: int = 28, lags=(28, 35, 42, 49, 56), windows=(7, 14, 28, 56)) -> list[str]:
    """All columns that can be used as model inputs."""
    return (
        CALENDAR_FEATURES
        + HOLIDAY_FEATURES
        + PRICE_PROMO_FEATURES
        + CLIMATE_FEATURES
        + STATIC_FEATURES
        + demand_feature_names(horizon, lags, windows)
    )


# ---------------------------------------------------------------- calendar


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    d = df["date"]
    df["dayofweek"] = d.dt.dayofweek
    df["is_weekend"] = d.dt.dayofweek.isin([4, 5]).astype(int)  # Friday and Saturday
    df["day_of_month"] = d.dt.day
    df["is_month_end"] = d.dt.is_month_end.astype(int)
    df["week_of_year"] = d.dt.isocalendar().week.astype(int)
    df["month"] = d.dt.month
    df["quarter"] = d.dt.quarter
    df["day_of_year"] = d.dt.dayofyear
    return df


# ---------------------------------------------------------------- holidays


def _eid_table() -> pd.DataFrame:
    rows = [(pd.Timestamp(v), 1) for v in EID_UL_FITR.values()]
    rows += [(pd.Timestamp(v), 0) for v in EID_UL_ADHA.values()]
    return pd.DataFrame(rows, columns=["date", "is_fitr"]).sort_values("date").reset_index(drop=True)


def _public_holidays(first_year: int, last_year: int, eid: pd.DataFrame) -> pd.DatetimeIndex:
    days = [pd.Timestamp(y, m, d) for y in range(first_year, last_year + 1) for m, d in FIXED_HOLIDAYS]
    days += list(eid["date"]) + list(eid["date"] + pd.Timedelta(days=1))
    return pd.DatetimeIndex(sorted(set(days)))


def public_holiday_flag(dates: pd.DatetimeIndex) -> np.ndarray:
    """1 on public holidays (fixed holidays, Eid and the day after), for any dates."""
    dates = pd.DatetimeIndex(dates)
    holidays = _public_holidays(dates.year.min() - 1, dates.year.max() + 1, _eid_table())
    return dates.isin(holidays).astype(int)


def _days_to_next(dates: np.ndarray, events: np.ndarray, cap: int) -> np.ndarray:
    """Days from each date to the next event (0 if the event is that day)."""
    idx = np.searchsorted(events, dates, side="left")
    out = np.full(len(dates), cap, dtype=float)
    ok = idx < len(events)
    out[ok] = (events[idx[ok]] - dates[ok]) / np.timedelta64(1, "D")
    return np.minimum(out, cap)


def _days_since_last(dates: np.ndarray, events: np.ndarray, cap: int) -> np.ndarray:
    """Days from the last event to each date (0 if the event is that day)."""
    idx = np.searchsorted(events, dates, side="right") - 1
    out = np.full(len(dates), cap, dtype=float)
    ok = idx >= 0
    out[ok] = (dates[ok] - events[idx[ok]]) / np.timedelta64(1, "D")
    return np.minimum(out, cap)


def add_holiday_features(df: pd.DataFrame, holiday_cap: int = 30, eid_cap: int = 60) -> pd.DataFrame:
    """Distances to the next/last public holiday and Eid.

    Eid dates are known for 2023-2026 (see data_generation). A distance that
    points to an Eid after the last known one is reported as the cap, so the
    table has to be extended before forecasting dates later than 2026.
    """
    df = df.copy()
    eid = _eid_table()
    years = df["date"].dt.year
    holidays = _public_holidays(years.min() - 1, years.max() + 1, eid)

    dates = pd.DatetimeIndex(sorted(df["date"].unique()))
    d = dates.to_numpy()
    h = holidays.to_numpy()
    e = eid["date"].to_numpy()

    cal = pd.DataFrame({"date": dates})
    cal["days_to_next_holiday"] = _days_to_next(d, h, holiday_cap)
    cal["days_since_last_holiday"] = _days_since_last(d, h, holiday_cap)
    cal["days_to_next_eid"] = _days_to_next(d, e, eid_cap)
    cal["days_since_last_eid"] = _days_since_last(d, e, eid_cap)

    # which Eid is coming next (1 = Eid-ul-Fitr, 0 = Eid-ul-Adha); 0 if none is known
    nxt = np.searchsorted(e, d, side="left")
    is_fitr = np.zeros(len(d), dtype=int)
    known = nxt < len(e)
    is_fitr[known] = eid["is_fitr"].to_numpy()[nxt[known]]
    cal["next_eid_is_fitr"] = is_fitr

    # the six days before Eid and Eid day plus the day after
    cal["in_pre_eid_window"] = cal["days_to_next_eid"].between(1, 6).astype(int)
    cal["is_eid_period"] = (cal["days_since_last_eid"] <= 1).astype(int)

    return df.merge(cal, on="date", how="left")


# ----------------------------------------------------------- price / promo


def _run_length(flag: pd.Series) -> pd.Series:
    """Position inside a run of consecutive ones (1, 2, 3 ...), 0 where flag is 0."""
    run_id = (flag != flag.shift()).cumsum()
    return flag.groupby(run_id).cumsum() * flag


def add_price_promo_features(df: pd.DataFrame, horizon: int = 28, promo_cap: int = 30) -> pd.DataFrame:
    df = df.sort_values(SERIES + ["date"]).copy()
    g = df.groupby(SERIES)

    df["regular_price"] = (df["unit_price"] / (1 - df["discount_pct"] / 100)).round(2)
    df["promo_run_day"] = g["promo_flag"].transform(_run_length)

    last_promo = df["date"].where(df["promo_flag"] == 1).groupby([df["store_id"], df["product_id"]]).ffill()
    days = (df["date"] - last_promo).dt.days
    df["days_since_promo"] = days.fillna(promo_cap).clip(upper=promo_cap)

    # discount of the day the demand lags refer to, so the model can see
    # whether the lagged sales came from a promotion
    df["discount_pct_lag_h"] = g["discount_pct"].shift(horizon)
    return df


# ----------------------------------------------------------- demand history


def _check_complete_panel(df: pd.DataFrame) -> None:
    """The shift based features need exactly one row per series and day."""
    counts = df.groupby(SERIES)["date"].agg(["count", "min", "max"])
    expected = (counts["max"] - counts["min"]).dt.days + 1
    if (counts["count"] != expected).any() or df.duplicated(SERIES + ["date"]).any():
        raise ValueError("sales data has gaps or duplicates; run the cleaning step first")


def add_demand_features(df: pd.DataFrame, horizon: int = 28, lags=(28, 35, 42, 49, 56), windows=(7, 14, 28, 56)) -> pd.DataFrame:
    """Lag and rolling features of units_sold, all shifted by at least `horizon` days."""
    if min(lags) < horizon:
        raise ValueError(f"all lags must be at least the horizon ({horizon} days)")

    df = df.sort_values(SERIES + ["date"]).copy()
    _check_complete_panel(df)
    g = df.groupby(SERIES)[TARGET]

    for lag in lags:
        df[f"lag_{lag}"] = g.shift(lag)

    shifted = g.shift(horizon)
    df["_shifted"] = shifted
    gs = df.groupby(SERIES)["_shifted"]
    for w in windows:
        df[f"roll_mean_{w}"] = gs.transform(lambda s, w=w: s.rolling(w, min_periods=w).mean())
    df["roll_std_28"] = gs.transform(lambda s: s.rolling(28, min_periods=28).std())

    same_weekday = [f"lag_{lag}" for lag in lags if lag % 7 == 0][:4]
    df["same_weekday_mean_4"] = df[same_weekday].mean(axis=1, skipna=False)

    # level of the last 28 days against the 28 days before them
    previous = gs.transform(lambda s: s.shift(28).rolling(28, min_periods=28).mean())
    df["trend_ratio"] = df["roll_mean_28"] / previous

    return df.drop(columns="_shifted")


# --------------------------------------------------------------- climate


def add_temperature_climatology(df: pd.DataFrame, fit_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Average temperature per store and week of the year.

    fit_df should be the training period only when the features are used for
    validation, otherwise temperatures from the validation period leak in.
    """
    df = df.copy()
    fit = df if fit_df is None else fit_df
    if "week_of_year" not in fit.columns:
        fit = add_calendar_features(fit)

    clim = fit.groupby(["store_id", "week_of_year"])["temperature_c"].mean().rename("temp_climatology")
    df = df.merge(clim.reset_index(), on=["store_id", "week_of_year"], how="left")

    # weeks that do not appear in the fit period (e.g. week 53)
    store_mean = fit.groupby("store_id")["temperature_c"].mean()
    df["temp_climatology"] = df["temp_climatology"].fillna(df["store_id"].map(store_mean))
    df["temp_climatology"] = df["temp_climatology"].round(2)
    return df


# --------------------------------------------------------------- build


def build_features(
    sales: pd.DataFrame,
    stores: pd.DataFrame,
    products: pd.DataFrame,
    horizon: int = 28,
    lags=(28, 35, 42, 49, 56),
    windows=(7, 14, 28, 56),
    holiday_cap: int = 30,
    eid_cap: int = 60,
    promo_cap: int = 30,
    climatology_fit: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Full feature table: one row per store, product and day.

    The processing flags (units_fixed, temperature_filled) are dropped.
    """
    df = sales.drop(columns=["units_fixed", "temperature_filled"], errors="ignore")
    df = df.merge(stores[["store_id", "city", "store_size"]], on="store_id", how="left")
    df = df.merge(products[["product_id", "category", "base_price"]], on="product_id", how="left")

    df = add_calendar_features(df)
    df = add_holiday_features(df, holiday_cap, eid_cap)
    df = add_price_promo_features(df, horizon, promo_cap)
    df = add_demand_features(df, horizon, lags, windows)
    df = add_temperature_climatology(df, climatology_fit)

    keep = ["date", TARGET, "temperature_c"] + feature_columns(horizon, lags, windows)
    keep = list(dict.fromkeys(keep))
    return df[keep].sort_values(["date"] + SERIES).reset_index(drop=True)
