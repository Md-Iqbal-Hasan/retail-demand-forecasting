"""Helpers for the exploratory analysis: data prep and plotting."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

from .data_generation import EID_UL_ADHA, EID_UL_FITR

SERIES = ["store_id", "product_id"]
DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titleweight"] = "bold"


def load_eda_data(processed_dir, raw_dir) -> pd.DataFrame:
    """Cleaned sales joined with store and product details."""
    sales = pd.read_csv(Path(processed_dir) / "sales_clean.csv", parse_dates=["date"])
    stores = pd.read_csv(Path(raw_dir) / "stores.csv")
    products = pd.read_csv(Path(raw_dir) / "products.csv")

    df = sales.merge(stores, on="store_id").merge(products, on="product_id")
    df["revenue"] = df["units_sold"] * df["unit_price"]
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["dayofweek"] = df["date"].dt.dayofweek

    # demand relative to the local level of the same series, so series of
    # different sizes can be compared and the slow trend is removed
    local_median = df.groupby(SERIES)["units_sold"].transform(
        lambda s: s.rolling(28, center=True, min_periods=14).median()
    )
    df["relative_demand"] = df["units_sold"] / local_median
    return df


def _finish(fig, save_path):
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_daily_total(df, save_path=None):
    daily = df.groupby("date")["units_sold"].sum()
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(daily.index, daily.values, color="#9db4c8", lw=0.8, label="daily")
    ax.plot(daily.index, daily.rolling(28, center=True).mean(), color="#1f4e79", lw=2, label="28-day average")
    ax.set_title("Total units sold per day (all stores and products)")
    ax.set_ylabel("units")
    ax.legend()
    return _finish(fig, save_path)


def plot_yearly_growth(df, save_path=None):
    yearly = df.groupby("year")["units_sold"].sum() / 1000
    fig, ax = plt.subplots(figsize=(5.5, 4))
    ax.bar(yearly.index.astype(str), yearly.values, color="#1f4e79")
    for i, v in enumerate(yearly.values):
        ax.text(i, v, f"{v:,.0f}k", ha="center", va="bottom")
    ax.set_title("Units sold per year")
    ax.set_ylabel("thousand units")
    return _finish(fig, save_path)


def plot_monthly_seasonality(df, save_path=None):
    """Monthly index by category: daily demand divided by its 365-day centered mean."""
    cat_daily = df.groupby(["category", "date"])["units_sold"].sum().reset_index()
    cat_daily["trend"] = cat_daily.groupby("category")["units_sold"].transform(
        lambda s: s.rolling(365, center=True).mean()
    )
    cat_daily["index"] = cat_daily["units_sold"] / cat_daily["trend"]
    cat_daily["month"] = cat_daily["date"].dt.month
    idx = cat_daily.dropna().groupby(["category", "month"])["index"].mean().reset_index()

    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.lineplot(data=idx, x="month", y="index", hue="category", marker="o", ax=ax)
    ax.axhline(1, color="grey", lw=0.8, ls="--")
    ax.set_xticks(range(1, 13))
    ax.set_title("Monthly seasonality by category (1.0 = yearly average)")
    ax.set_ylabel("seasonal index")
    ax.legend(title="", fontsize=9)
    return _finish(fig, save_path)


def weekday_index(df) -> pd.Series:
    out = df.groupby("dayofweek")["relative_demand"].mean()
    out.index = DAY_NAMES
    return out


def plot_weekday(df, save_path=None):
    idx = weekday_index(df)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    colors = ["#1f4e79" if v > 1.05 else "#9db4c8" for v in idx.values]
    ax.bar(idx.index, idx.values, color=colors)
    ax.axhline(1, color="grey", lw=0.8, ls="--")
    ax.set_ylim(0.8, idx.max() * 1.05)
    ax.set_title("Demand by day of week (relative to local level)")
    ax.set_ylabel("relative demand")
    return _finish(fig, save_path)


def eid_profile(df, eid_dates: dict, window=(-14, 5)) -> pd.Series:
    """Average relative demand by days to Eid, across years."""
    rows = []
    for d in eid_dates.values():
        eid = pd.Timestamp(d)
        sub = df[(df["date"] >= eid + pd.Timedelta(days=window[0]))
                 & (df["date"] <= eid + pd.Timedelta(days=window[1]))]
        rows.append(
            sub.assign(days_to_eid=(sub["date"] - eid).dt.days)
            .groupby("days_to_eid")["relative_demand"]
            .mean()
        )
    return pd.concat(rows, axis=1).mean(axis=1)


def plot_eid(df, save_path=None):
    fitr = eid_profile(df, EID_UL_FITR)
    adha = eid_profile(df, EID_UL_ADHA)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(fitr.index, fitr.values, marker="o", label="Eid-ul-Fitr", color="#1f4e79")
    ax.plot(adha.index, adha.values, marker="o", label="Eid-ul-Adha", color="#c0504d")
    ax.axhline(1, color="grey", lw=0.8, ls="--")
    ax.axvline(0, color="grey", lw=0.8, ls=":")
    ax.set_xlabel("days to Eid (0 = Eid day)")
    ax.set_ylabel("relative demand")
    ax.set_title("Demand around Eid (average of 2023-2025)")
    ax.legend()
    return _finish(fig, save_path)


def promo_uplift(df) -> pd.DataFrame:
    """Average relative demand by discount level and category."""
    out = df.groupby(["category", "discount_pct"])["relative_demand"].mean().unstack("category")
    return out


def plot_promotions(df, save_path=None):
    data = promo_uplift(df).reset_index().melt(
        id_vars="discount_pct", var_name="category", value_name="relative_demand"
    )
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    sns.lineplot(data=data, x="discount_pct", y="relative_demand", hue="category", marker="o", ax=ax)
    ax.set_xticks([0, 10, 15, 20, 25, 30])
    ax.set_xlabel("discount (%)")
    ax.set_ylabel("relative demand")
    ax.set_title("Promotion effect by category")
    ax.legend(title="", fontsize=9)
    return _finish(fig, save_path)


def temperature_effect(df) -> pd.DataFrame:
    """Demand relative to the series' yearly average, by temperature band.

    The 28-day local level used elsewhere would hide the effect, because
    temperature moves slowly with the seasons, so the yearly level is used here.
    """
    d = df.copy()
    year_level = d.groupby(SERIES + ["year"])["units_sold"].transform("mean")
    d["vs_year_level"] = d["units_sold"] / year_level
    d["temp_band"] = pd.cut(d["temperature_c"], bins=[10, 20, 24, 28, 32, 40])
    d["group"] = np.where(d["category"] == "Beverages", "Beverages", "Other categories")
    out = d.groupby(["temp_band", "group"], observed=True)["vs_year_level"].mean().reset_index()
    out["temp_band"] = out["temp_band"].astype(str)
    return out


def plot_temperature(df, save_path=None):
    out = temperature_effect(df)
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    sns.barplot(data=out, x="temp_band", y="vs_year_level", hue="group",
                palette=["#1f4e79", "#c9d3dc"], ax=ax)
    ax.axhline(1, color="grey", lw=0.8, ls="--")
    ax.set_ylim(0.7, None)
    ax.set_xlabel("temperature (deg C)")
    ax.set_ylabel("demand vs yearly average")
    ax.set_title("Temperature and demand")
    ax.legend(title="")
    return _finish(fig, save_path)


def plot_stores(df, save_path=None):
    by_store = (
        df.groupby(["store_id", "city"])["units_sold"].sum().reset_index().sort_values("units_sold", ascending=False)
    )
    by_store["label"] = by_store["store_id"] + "\n" + by_store["city"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(by_store["label"], by_store["units_sold"] / 1000, color="#1f4e79")
    ax.set_ylabel("thousand units (3 years)")
    ax.set_title("Units sold by store")
    return _finish(fig, save_path)


def plot_products(df, save_path=None):
    avg = df.groupby(["product_name", "category"])["units_sold"].mean().reset_index()
    avg = avg.sort_values("units_sold")
    rev = df.groupby("category")["revenue"].sum().sort_values()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), gridspec_kw={"width_ratios": [1.6, 1]})
    palette = dict(zip(sorted(avg["category"].unique()), sns.color_palette("deep", 5)))
    axes[0].barh(avg["product_name"], avg["units_sold"], color=avg["category"].map(palette))
    axes[0].set_xlabel("average units per store per day")
    axes[0].set_title("Average daily units by product")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in palette.values()]
    axes[0].legend(handles, palette.keys(), fontsize=8, loc="lower right")

    axes[1].barh(rev.index, rev.values / 1e6, color="#1f4e79")
    axes[1].set_xlabel("revenue (million BDT, 3 years)")
    axes[1].set_title("Revenue by category")
    return _finish(fig, save_path)


def plot_autocorrelation(df, save_path=None):
    daily = df.groupby("date")["units_sold"].sum()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    plot_acf(daily, lags=42, ax=axes[0])
    plot_pacf(daily, lags=42, ax=axes[1], method="ywm")
    axes[0].set_title("Autocorrelation of total daily units")
    axes[1].set_title("Partial autocorrelation")
    return _finish(fig, save_path)


def plot_distribution(df, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(df["units_sold"], bins=60, color="#1f4e79")
    axes[0].set_title("Units sold per store, product and day")
    axes[0].set_xlabel("units")
    axes[1].hist(df["relative_demand"].dropna().clip(upper=3), bins=60, color="#1f4e79")
    axes[1].set_title("Demand relative to local level")
    axes[1].set_xlabel("relative demand (clipped at 3)")
    return _finish(fig, save_path)


PLOTS = {
    "01_daily_total": plot_daily_total,
    "02_yearly_growth": plot_yearly_growth,
    "03_monthly_seasonality": plot_monthly_seasonality,
    "04_weekday_pattern": plot_weekday,
    "05_eid_effect": plot_eid,
    "06_promotion_effect": plot_promotions,
    "07_temperature_effect": plot_temperature,
    "08_store_totals": plot_stores,
    "09_products_and_revenue": plot_products,
    "10_autocorrelation": plot_autocorrelation,
    "11_distribution": plot_distribution,
}
