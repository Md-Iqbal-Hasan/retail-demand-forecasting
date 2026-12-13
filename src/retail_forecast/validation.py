"""Data quality checks for the sales table."""

from __future__ import annotations

import numpy as np
import pandas as pd

KEY = ["date", "store_id", "product_id"]
SERIES = ["store_id", "product_id"]
REQUIRED_COLUMNS = [
    "date",
    "store_id",
    "product_id",
    "units_sold",
    "unit_price",
    "promo_flag",
    "discount_pct",
    "is_holiday",
    "temperature_c",
]

# a day is flagged as a spike if it is far above the local median
SPIKE_RATIO = 4.0
SPIKE_MIN_DIFF = 10
SPIKE_WINDOW = 15


def detect_spikes(df: pd.DataFrame) -> pd.Series:
    """Flag implausibly large units_sold values.

    Each value is compared with the centered rolling median of its own
    store/product series. Promotions and Eid peaks lift sales to about 3.3x the
    local median at most (checked on data without injected issues), so
    anything above 4x the median, and at least 10 units above it, is treated
    as a spike. The result is aligned with df's index.
    """
    work = df.drop_duplicates(KEY).sort_values(KEY)
    median = work.groupby(SERIES)["units_sold"].transform(
        lambda s: s.rolling(SPIKE_WINDOW, center=True, min_periods=5).median()
    )
    flag = (work["units_sold"] > SPIKE_RATIO * median) & (
        work["units_sold"] - median > SPIKE_MIN_DIFF
    )
    return flag.reindex(df.index, fill_value=False)


def validate_sales(
    df: pd.DataFrame,
    stores: pd.DataFrame | None = None,
    products: pd.DataFrame | None = None,
) -> dict:
    """Run the checks and return a flat dict of results."""
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"sales data is missing columns: {missing_cols}")

    r = {}
    r["rows"] = len(df)
    r["date_min"] = str(df["date"].min().date())
    r["date_max"] = str(df["date"].max().date())

    # duplicates
    r["duplicate_rows"] = int(df.duplicated().sum())
    r["duplicate_keys_with_different_values"] = int(
        df.duplicated(KEY).sum() - df.duplicated().sum()
    )

    # missing values
    for col in ["units_sold", "unit_price", "temperature_c"]:
        r[f"missing_{col}"] = int(df[col].isna().sum())

    # impossible values
    r["negative_units"] = int((df["units_sold"] < 0).sum())
    r["nonpositive_price"] = int((df["unit_price"] <= 0).sum())
    r["discount_out_of_range"] = int(((df["discount_pct"] < 0) | (df["discount_pct"] > 100)).sum())
    r["promo_flag_mismatch"] = int(((df["discount_pct"] > 0) != (df["promo_flag"] == 1)).sum())
    r["temperature_out_of_range"] = int(((df["temperature_c"] < 0) | (df["temperature_c"] > 50)).sum())

    # ids that do not exist in the lookup tables
    if stores is not None:
        r["unknown_store_ids"] = int((~df["store_id"].isin(stores["store_id"])).sum())
    if products is not None:
        r["unknown_product_ids"] = int((~df["product_id"].isin(products["product_id"])).sum())

    # gaps: every store/product should have a row for every date
    n_dates = df["date"].nunique()
    n_series = df[SERIES].drop_duplicates().shape[0]
    r["missing_store_product_days"] = int(n_dates * n_series - df.drop_duplicates(KEY).shape[0])

    r["units_spikes"] = int(detect_spikes(df).sum())
    return r


def quality_report_markdown(before: dict, after: dict) -> str:
    """Before/after table for the cleaning step."""
    labels = {
        "rows": "Rows",
        "duplicate_rows": "Duplicate rows",
        "duplicate_keys_with_different_values": "Same date/store/product, different values",
        "missing_units_sold": "Missing units_sold",
        "missing_unit_price": "Missing unit_price",
        "missing_temperature_c": "Missing temperature_c",
        "units_spikes": "units_sold spikes",
        "negative_units": "Negative units_sold",
        "nonpositive_price": "Price <= 0",
        "discount_out_of_range": "Discount outside 0-100",
        "promo_flag_mismatch": "promo_flag does not match discount",
        "temperature_out_of_range": "Temperature outside 0-50 C",
        "unknown_store_ids": "Unknown store ids",
        "unknown_product_ids": "Unknown product ids",
        "missing_store_product_days": "Missing store/product/day rows",
    }
    lines = [
        "# Data quality report",
        "",
        f"Period: {before['date_min']} to {before['date_max']}",
        "",
        "| Check | Before cleaning | After cleaning |",
        "|-------|----------------:|---------------:|",
    ]
    for key, label in labels.items():
        if key in before:
            lines.append(f"| {label} | {before[key]:,} | {after.get(key, 0):,} |")
    lines.append("")
    return "\n".join(lines)
