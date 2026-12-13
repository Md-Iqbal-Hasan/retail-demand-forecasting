"""Cleaning steps for the raw sales table."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .validation import KEY, SERIES, detect_spikes


def clean_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw sales table.

    1. Drop duplicate rows (and repeated date/store/product keys).
    2. Fill missing temperature from other products in the same store and day.
    3. Replace missing and spiked units_sold with the interpolated value of
       the same weekday in the neighbouring weeks, per store/product.

    Two flag columns are added so that changed values can be traced:
    units_fixed and temperature_filled.
    """
    out = df.drop_duplicates().drop_duplicates(KEY, keep="first")
    out = out.sort_values(KEY).reset_index(drop=True)

    out = _fill_temperature(out)
    out = _fix_units(out)

    out["promo_flag"] = (out["discount_pct"] > 0).astype(int)
    return out


def _fill_temperature(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    missing = df["temperature_c"].isna()
    df["temperature_filled"] = missing.astype(int)

    # the temperature is the same for every product in a store on a given day
    same_day = df.groupby(["store_id", "date"])["temperature_c"].transform("first")
    df["temperature_c"] = df["temperature_c"].fillna(same_day)

    # if a whole store-day is missing, interpolate along the dates of that store
    if df["temperature_c"].isna().any():
        daily = df.groupby(["store_id", "date"])["temperature_c"].first()
        daily = daily.groupby(level="store_id").transform(
            lambda s: s.interpolate(limit_direction="both")
        )
        df["temperature_c"] = df["temperature_c"].fillna(
            df.set_index(["store_id", "date"]).index.map(daily)
        )

    df["temperature_c"] = df["temperature_c"].round(1)
    return df


def _fix_units(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    spike = detect_spikes(df)
    bad = df["units_sold"].isna() | spike
    df["units_fixed"] = bad.astype(int)

    units = df["units_sold"].astype(float)
    units[bad] = np.nan

    # interpolate between the same weekday of the previous and next week
    weekday = df["date"].dt.dayofweek
    units = units.groupby([df["store_id"], df["product_id"], weekday]).transform(
        lambda s: s.interpolate(limit_direction="both")
    )

    if units.isna().any():
        raise ValueError("could not fill all missing units_sold values")

    df["units_sold"] = units.round().astype(int)
    return df
