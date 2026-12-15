"""Where does the forecast go wrong?

Works on the backtest rows of one model (columns date, store_id, product_id,
actual, forecast, fold, horizon_day) joined with some descriptive columns.

Part of the error cannot be avoided because daily sales are random (Poisson
counts plus a few percent of day-to-day variation). `add_noise_floor` estimates
that unavoidable part by simulation: it takes the forecast as the true mean
and draws sales around it. The simulation uses the noise settings of the data
generator (Poisson, 8% log-normal), so it is only a rough guide on this
synthetic data. The excess over the floor is the part a better model could
still remove.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .data_generation import EID_UL_ADHA, EID_UL_FITR
from .metrics import metrics_table

NOISE_SIGMA = 0.08
N_SIM = 30


def prepare(results: pd.DataFrame, features: pd.DataFrame, stores: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """Join the covariates and add the noise floor."""
    cols = ["date", "store_id", "product_id", "promo_flag", "discount_pct", "in_pre_eid_window", "is_eid_period",
            "temperature_c", "temp_climatology"]
    d = results.merge(features[cols], on=["date", "store_id", "product_id"], how="left")
    d = d.merge(stores[["store_id", "city"]], on="store_id", how="left")
    d = d.merge(products[["product_id", "product_name", "category"]], on="product_id", how="left")

    eid = (d["in_pre_eid_window"] == 1) | (d["is_eid_period"] == 1)
    d["segment"] = np.where(eid, "Eid period", np.where(d["promo_flag"] == 1, "Promotion", "Normal"))
    d["weekday"] = d["date"].dt.day_name().str[:3]
    d["month"] = d["date"].dt.to_period("M").astype(str)
    d["horizon_week"] = ((d["horizon_day"] - 1) // 7 + 1).map(lambda w: f"days {7 * w - 6}-{7 * w}")

    series_mean = d.groupby(["store_id", "product_id"])["actual"].transform("mean")
    d["volume_tier"] = pd.qcut(series_mean.rank(method="first"), 4, labels=["smallest 25%", "25-50%", "50-75%", "largest 25%"])
    return add_noise_floor(d)


def add_noise_floor(d: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    """Expected absolute error of a forecast that equals the true mean."""
    rng = np.random.default_rng(seed)
    mu = d["forecast"].to_numpy()
    floor = np.zeros(len(mu))
    for _ in range(N_SIM):
        sim = rng.poisson(mu * rng.lognormal(0, NOISE_SIGMA, len(mu)))
        floor += np.abs(sim - mu)
    out = d.copy()
    out["floor_abs"] = floor / N_SIM
    return out


def breakdown(d: pd.DataFrame, by) -> pd.DataFrame:
    """WAPE, bias, noise floor and excess for each group."""
    rows = []
    for key, g in d.groupby(by, observed=True):
        m = metrics_table(g).iloc[0]
        floor = g["floor_abs"].sum() / g["actual"].sum() * 100
        rows.append(
            {
                **(dict(zip(by, key if isinstance(key, tuple) else (key,))) if isinstance(by, list) else {by: key}),
                "rows": int(m["rows"]),
                "avg units": g["actual"].mean(),
                "WAPE": m["WAPE"],
                "noise floor": floor,
                "excess": m["WAPE"] - floor,
                "Bias": m["Bias"],
            }
        )
    return pd.DataFrame(rows)


def aggregation_levels(d: pd.DataFrame) -> pd.DataFrame:
    """WAPE when the forecasts are added up over products, stores, days or weeks."""
    def wape_of(g):
        return float((g["forecast"] - g["actual"]).abs().sum() / g["actual"].sum() * 100)

    week = d["date"].dt.to_period("W").astype(str)
    levels = {
        "store + product + day (as forecast)": ["date", "store_id", "product_id"],
        "store + product + week": [week, "store_id", "product_id"],
        "store + day (all products)": ["date", "store_id"],
        "product + day (all stores)": ["date", "product_id"],
        "category + day": ["date", "category"],
        "all series, per day": ["date"],
        "all series, per week": [week],
    }
    rows = []
    for name, keys in levels.items():
        agg = d.groupby(keys)[["actual", "forecast"]].sum().reset_index()
        rows.append({"level": name, "WAPE": wape_of(agg), "bias": float((agg["forecast"].sum() - agg["actual"].sum()) / agg["actual"].sum() * 100)})
    return pd.DataFrame(rows)


def calibration(d: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """Average forecast and average actual by forecast decile."""
    b = pd.qcut(d["forecast"].rank(method="first"), bins, labels=False) + 1
    return d.groupby(b).agg(forecast=("forecast", "mean"), actual=("actual", "mean")).reset_index(names="decile")


# ---------------------------------------------------------------- plots


def _finish(fig, save_path):
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def _bars_with_floor(ax, table, label_col, title, horizontal=False):
    if horizontal:
        ax.barh(table[label_col], table["WAPE"], color="#1f4e79", label="WAPE")
        ax.scatter(table["noise floor"], table[label_col], color="#e0a458", zorder=3, s=22, label="noise floor")
        ax.set_xlabel("%")
    else:
        ax.bar(table[label_col].astype(str), table["WAPE"], color="#1f4e79", label="WAPE")
        ax.scatter(table[label_col].astype(str), table["noise floor"], color="#e0a458", zorder=3, s=26, label="noise floor")
        ax.set_ylabel("%")
    ax.set_title(title)


def plot_error_by_group(tables: dict, save_path=None):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    _bars_with_floor(axes[0, 0], tables["store"], "store_id", "By store")
    prod = tables["product"].sort_values("WAPE")
    _bars_with_floor(axes[0, 1], prod, "product_name", "By product", horizontal=True)
    _bars_with_floor(axes[1, 0], tables["tier"], "volume_tier", "By size of the series (average units per day)")
    _bars_with_floor(axes[1, 1], tables["segment"], "segment", "By type of day")
    axes[0, 0].legend(fontsize=8)
    for ax in (axes[0, 0], axes[1, 0], axes[1, 1]):
        ax.set_ylim(0, None)
    return _finish(fig, save_path)


def plot_error_over_time(by_month: pd.DataFrame, by_horizon: pd.DataFrame, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.3))
    axes[0].plot(by_month["month"], by_month["WAPE"], marker="o", color="#1f4e79", label="WAPE")
    axes[0].plot(by_month["month"], by_month["noise floor"], marker="o", color="#e0a458", label="noise floor")
    axes[0].set_title("By month")
    axes[0].set_ylabel("%")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend()
    axes[1].plot(by_horizon["horizon_day"], by_horizon["WAPE"], marker="o", ms=3, color="#1f4e79", label="WAPE")
    axes[1].plot(by_horizon["horizon_day"], by_horizon["noise floor"], color="#e0a458", label="noise floor")
    axes[1].set_title("By days ahead")
    axes[1].set_xlabel("days after the forecast origin")
    axes[1].set_ylim(0, None)
    return _finish(fig, save_path)


def plot_calibration_and_aggregation(cal: pd.DataFrame, agg: pd.DataFrame, save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1, 1.4]})
    lim = max(cal["forecast"].max(), cal["actual"].max()) * 1.05
    axes[0].plot([0, lim], [0, lim], color="grey", ls="--", lw=1)
    axes[0].scatter(cal["forecast"], cal["actual"], color="#1f4e79", zorder=3)
    axes[0].set_xlabel("average forecast (by forecast decile)")
    axes[0].set_ylabel("average actual")
    axes[0].set_title("Calibration")

    a = agg.iloc[::-1]
    axes[1].barh(a["level"], a["WAPE"], color="#1f4e79")
    for y, v in enumerate(a["WAPE"]):
        axes[1].text(v + 0.2, y, f"{v:.1f}", va="center", fontsize=8)
    axes[1].set_xlabel("WAPE (%)")
    axes[1].set_title("Error when forecasts are added up")
    return _finish(fig, save_path)


# ------------------------------------------------------ two explanations


def temperature_check(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Are the errors of the beverage series linked to unusual weather?

    The model only knows the average temperature of the season (climatology),
    not the real temperature, which cannot be known 28 days ahead.
    """
    x = d.copy()
    x["relative error"] = (x["actual"] - x["forecast"]) / x["forecast"]
    x["anomaly"] = x["temperature_c"] - x["temp_climatology"]
    x["group"] = np.where(x["category"] == "Beverages", "Beverages", "Other categories")

    corr = x.groupby("group").apply(lambda g: g["relative error"].corr(g["anomaly"]), include_groups=False)
    corr = corr.rename("correlation").reset_index()

    bev = x[x["group"] == "Beverages"].copy()
    bev["temperature vs seasonal average"] = pd.cut(
        bev["anomaly"], [-10, -2, -0.5, 0.5, 2, 10],
        labels=["more than 2 C colder", "0.5 to 2 C colder", "within 0.5 C", "0.5 to 2 C warmer", "more than 2 C warmer"],
    )
    bands = bev.groupby("temperature vs seasonal average", observed=True)["relative error"].mean().mul(100)
    return corr, bands.rename("average error % (actual vs forecast)").reset_index()


def eid_events(d: pd.DataFrame, year: int = 2025) -> pd.DataFrame:
    """Bias in the days around each Eid of the evaluation year (6 days before to 1 day after)."""
    rows = []
    for name, table in (("Eid-ul-Fitr", EID_UL_FITR), ("Eid-ul-Adha", EID_UL_ADHA)):
        eid = pd.Timestamp(table[year])
        g = d[(d["date"] >= eid - pd.Timedelta(days=6)) & (d["date"] <= eid + pd.Timedelta(days=1))]
        rows.append(
            {
                "event": f"{name} {eid.date()}",
                "actual": g["actual"].sum(),
                "forecast": g["forecast"].sum(),
                "bias %": (g["forecast"].sum() / g["actual"].sum() - 1) * 100,
                "WAPE %": (g["forecast"] - g["actual"]).abs().sum() / g["actual"].sum() * 100,
            }
        )
    return pd.DataFrame(rows)
