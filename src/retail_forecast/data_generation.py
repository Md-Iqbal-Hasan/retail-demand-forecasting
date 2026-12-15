"""Synthetic retail sales generator.

Builds a daily store x product panel. Demand is driven by a growth trend,
weekly and yearly seasonality, public holidays and Eid shopping peaks,
promotions (with a small dip after they end), and temperature for some
categories. Actual sales are Poisson draws around the expected demand.

Prices are in BDT.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STORES = [
    # store_id, city, size, size factor, temperature offset (deg C)
    ("S01", "Dhaka", "large", 1.40, 0.0),
    ("S02", "Dhaka", "medium", 1.20, 0.0),
    ("S03", "Chattogram", "medium", 1.00, -0.5),
    ("S04", "Khulna", "small", 0.75, 0.5),
    ("S05", "Sylhet", "small", 0.65, -1.5),
]

PRODUCTS = [
    # product_id, name, category, base price, base daily demand,
    # price elasticity, temperature sensitivity
    ("P001", "Rice 1kg", "Grocery", 70, 95, 0.6, 0.00),
    ("P002", "Lentils 1kg", "Grocery", 140, 38, 1.0, 0.00),
    ("P003", "Cooking oil 1L", "Grocery", 180, 52, 1.1, 0.00),
    ("P004", "Sugar 1kg", "Grocery", 125, 44, 0.9, 0.00),
    ("P005", "Salt 1kg", "Grocery", 45, 30, 0.5, 0.00),
    ("P006", "Cola 500ml", "Beverages", 40, 85, 1.8, 0.30),
    ("P007", "Bottled water 1L", "Beverages", 20, 120, 1.2, 0.35),
    ("P008", "Tea 400g", "Beverages", 220, 22, 1.3, -0.10),
    ("P009", "Fruit juice 1L", "Beverages", 120, 34, 1.9, 0.25),
    ("P010", "Potato chips", "Snacks", 30, 70, 2.0, 0.05),
    ("P011", "Biscuits", "Snacks", 25, 88, 1.7, 0.00),
    ("P012", "Instant noodles", "Snacks", 15, 105, 1.6, -0.05),
    ("P013", "Chocolate bar", "Snacks", 50, 40, 2.2, -0.05),
    ("P014", "Bath soap", "Personal care", 45, 60, 1.4, 0.05),
    ("P015", "Shampoo", "Personal care", 180, 18, 1.8, 0.00),
    ("P016", "Toothpaste", "Personal care", 120, 32, 1.3, 0.00),
    ("P017", "Hand wash", "Personal care", 90, 26, 1.7, 0.00),
    ("P018", "Laundry detergent 1kg", "Household", 160, 28, 1.5, 0.00),
    ("P019", "Dishwashing liquid", "Household", 130, 24, 1.6, 0.00),
    ("P020", "Tissue box", "Household", 60, 20, 1.9, 0.00),
]

# amplitude of the yearly seasonal swing by category
YEARLY_AMPLITUDE = {
    "Grocery": 0.04,
    "Beverages": 0.10,
    "Snacks": 0.06,
    "Personal care": 0.05,
    "Household": 0.04,
}

# Monday = 0 ... Sunday = 6. Friday and Saturday are the busy days.
DAY_OF_WEEK_EFFECT = np.array([0.95, 0.92, 0.93, 1.00, 1.22, 1.18, 0.98])

FIXED_HOLIDAYS = [(2, 21), (3, 26), (4, 14), (5, 1), (12, 16), (12, 25)]

# Bangladesh dates. 2026 is not used by the generator (the data ends in 2025);
# it is there so that the forecast features know the next Eid dates.
EID_UL_FITR = {2023: "2023-04-22", 2024: "2024-04-11", 2025: "2025-03-31", 2026: "2026-03-21"}
EID_UL_ADHA = {2023: "2023-06-29", 2024: "2024-06-17", 2025: "2025-06-07", 2026: "2026-05-28"}


def get_stores() -> pd.DataFrame:
    return pd.DataFrame(
        [(s[0], s[1], s[2]) for s in STORES],
        columns=["store_id", "city", "store_size"],
    )


def get_products() -> pd.DataFrame:
    return pd.DataFrame(
        [(p[0], p[1], p[2], p[3]) for p in PRODUCTS],
        columns=["product_id", "product_name", "category", "base_price"],
    )


def build_calendar(start: str, end: str) -> pd.DataFrame:
    """Daily calendar with holiday flags and the holiday demand multiplier."""
    dates = pd.date_range(start, end, freq="D")
    cal = pd.DataFrame({"date": dates})
    cal["is_holiday"] = 0
    cal["holiday_effect"] = 1.0

    for year in range(dates.min().year, dates.max().year + 1):
        for month, day in FIXED_HOLIDAYS:
            mask = cal["date"] == pd.Timestamp(year, month, day)
            cal.loc[mask, "is_holiday"] = 1
            cal.loc[mask, "holiday_effect"] = 1.10

        # Eid: shopping peak in the days before, low demand on the days themselves
        for table, peak in ((EID_UL_FITR, 1.40), (EID_UL_ADHA, 1.25)):
            if year not in table:
                continue
            eid = pd.Timestamp(table[year])
            pre = (cal["date"] >= eid - pd.Timedelta(days=6)) & (cal["date"] < eid)
            during = (cal["date"] >= eid) & (cal["date"] <= eid + pd.Timedelta(days=1))
            cal.loc[pre, "holiday_effect"] = peak
            cal.loc[during, "holiday_effect"] = 0.60
            cal.loc[during, "is_holiday"] = 1

    return cal


def _make_temperature(dates: pd.DatetimeIndex, rng: np.random.Generator) -> np.ndarray:
    """Daily temperature (deg C) shared by all stores, peaking around late April."""
    doy = dates.dayofyear.to_numpy()
    seasonal = 26.5 + 7.0 * np.sin(2 * np.pi * (doy - 30) / 365.25)
    noise = np.zeros(len(dates))
    for i in range(1, len(dates)):
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 1.0)
    return seasonal + noise


def _make_promotions(n_days: int, rng: np.random.Generator):
    """Promo discount (0 to 0.30) per day plus a flag for the days right after a promo."""
    discount = np.zeros(n_days)
    post_dip = np.zeros(n_days)
    day = int(rng.integers(10, 60))
    while day < n_days:
        length = int(rng.integers(7, 15))
        end = min(day + length, n_days)
        discount[day:end] = rng.choice([0.10, 0.15, 0.20, 0.25, 0.30])
        post_dip[end : min(end + 5, n_days)] = 1
        day = end + int(rng.integers(25, 80))
    return discount, post_dip


def generate_sales(
    start: str = "2023-01-01",
    end: str = "2025-12-31",
    seed: int = 42,
    add_data_issues: bool = True,
) -> pd.DataFrame:
    """Generate the daily sales table.

    With add_data_issues=True a few missing values, duplicate rows and extreme
    spikes are added so the cleaning step has something real to deal with.
    """
    rng = np.random.default_rng(seed)
    cal = build_calendar(start, end)
    dates = pd.DatetimeIndex(cal["date"])
    n_days = len(dates)
    t_years = np.arange(n_days) / 365.25

    dow = DAY_OF_WEEK_EFFECT[dates.dayofweek.to_numpy()]
    doy = dates.dayofyear.to_numpy()
    holiday_effect = cal["holiday_effect"].to_numpy()
    is_holiday = cal["is_holiday"].to_numpy()
    base_temp = _make_temperature(dates, rng)

    frames = []
    for store_id, _city, _size, size_factor, temp_offset in STORES:
        store_temp = base_temp + temp_offset + rng.normal(0, 0.6, n_days)

        for product_id, _name, category, price, base_demand, elasticity, temp_sens in PRODUCTS:
            discount, post_dip = _make_promotions(n_days, rng)

            trend = 1 + 0.12 * t_years
            yearly = 1 + YEARLY_AMPLITUDE[category] * np.sin(2 * np.pi * doy / 365.25 + 1.2)
            temp_effect = np.clip(1 + temp_sens * (store_temp - 26) / 10, 0.5, None)
            promo_effect = (1 - discount) ** (-elasticity)
            dip_effect = np.where(post_dip == 1, 0.90, 1.0)
            noise = rng.lognormal(0, 0.08, n_days)

            expected = (
                base_demand
                * size_factor
                * trend
                * yearly
                * dow
                * holiday_effect
                * temp_effect
                * promo_effect
                * dip_effect
                * noise
            )
            units = rng.poisson(expected)

            # regular price drifts up about 6% a year, promos come off that
            regular_price = price * (1 + 0.06 * t_years)
            unit_price = np.round(regular_price * (1 - discount), 2)

            frames.append(
                pd.DataFrame(
                    {
                        "date": dates,
                        "store_id": store_id,
                        "product_id": product_id,
                        "units_sold": units,
                        "unit_price": unit_price,
                        "promo_flag": (discount > 0).astype(int),
                        "discount_pct": np.round(discount * 100).astype(int),
                        "is_holiday": is_holiday,
                        "temperature_c": np.round(store_temp, 1),
                    }
                )
            )

    sales = pd.concat(frames, ignore_index=True)
    sales["units_sold"] = sales["units_sold"].astype("Int64")

    if add_data_issues:
        sales = _add_data_issues(sales, rng)

    return sales.sort_values(["date", "store_id", "product_id"], kind="stable").reset_index(
        drop=True
    )


def _add_data_issues(sales: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n = len(sales)

    # missing temperature readings
    idx = rng.choice(n, size=int(n * 0.005), replace=False)
    sales.loc[idx, "temperature_c"] = np.nan

    # a few missing sales counts
    idx = rng.choice(n, size=int(n * 0.001), replace=False)
    sales.loc[idx, "units_sold"] = pd.NA

    # extreme spikes (data entry or scanner errors)
    idx = rng.choice(n, size=int(n * 0.001), replace=False)
    sales.loc[idx, "units_sold"] = (sales.loc[idx, "units_sold"] * 8).astype("Int64")

    # duplicated rows
    dup = sales.sample(n=int(n * 0.002), random_state=int(rng.integers(0, 10_000)))
    return pd.concat([sales, dup], ignore_index=True)
