"""Charts for comparing forecasting models on backtest results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .metrics import metrics_table

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.titleweight"] = "bold"


def _finish(fig, save_path):
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_wape_by_fold(results: pd.DataFrame, folds, save_path=None):
    """WAPE of every model in every fold (x axis: start of the test window)."""
    t = metrics_table(results, by=["model", "fold"])
    starts = {f.number: f.test_start for f in folds}
    t["test_start"] = t["fold"].map(starts)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.lineplot(data=t, x="test_start", y="WAPE", hue="model", marker="o", ax=ax)
    ax.set_xlabel("start of the 28-day test window")
    ax.set_ylabel("WAPE (%)")
    ax.set_title("Baseline error by fold")
    ax.legend(title="", fontsize=8)
    return _finish(fig, save_path)


def plot_segment_wape(results_with_segments: pd.DataFrame, save_path=None):
    """WAPE by model for normal days, promotion days and the Eid period."""
    t = metrics_table(results_with_segments, by=["model", "segment"])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.barplot(data=t, x="segment", y="WAPE", hue="model", order=["Normal", "Promotion", "Eid period"], ax=ax)
    ax.set_xlabel("")
    ax.set_ylabel("WAPE (%)")
    ax.set_title("Error by type of day")
    ax.legend(title="", fontsize=8)
    return _finish(fig, save_path)


def plot_total_forecast(results: pd.DataFrame, fold: int, models: list[str], save_path=None):
    """Total units over one test window: actual against the forecasts of some models."""
    d = results[results["fold"] == fold]
    actual = d[d["model"] == models[0]].groupby("date")["actual"].sum()

    fig, ax = plt.subplots(figsize=(10, 4.3))
    ax.plot(actual.index, actual.values, color="black", lw=2.2, label="actual")
    for model in models:
        f = d[d["model"] == model].groupby("date")["forecast"].sum()
        ax.plot(f.index, f.values, lw=1.6, label=model)
    ax.set_title(f"Total units per day in fold {fold}")
    ax.set_ylabel("units")
    ax.legend(fontsize=8)
    fig.autofmt_xdate()
    return _finish(fig, save_path)


def plot_feature_importance(importance: pd.Series, top: int = 15, save_path=None):
    """Horizontal bars of the share of total gain per feature."""
    top_features = importance.sort_values(ascending=False).head(top).sort_values()
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.barh(top_features.index, top_features.values * 100, color="#1f4e79")
    ax.set_xlabel("share of total gain (%)")
    ax.set_title("Most used features (LightGBM, average of 12 folds)")
    return _finish(fig, save_path)


FAMILY_COLORS = {
    "Baseline": "#b8b8b8",
    "Statistical": "#e0a458",
    "Boosting (default)": "#8fb4d9",
    "Boosting (tuned)": "#1f4e79",
    "Ensemble": "#4f9d69",
}


def plot_model_comparison(overall: pd.DataFrame, family: dict, save_path=None):
    """Horizontal bars of overall WAPE for all models, coloured by model family."""
    d = overall.sort_values("WAPE", ascending=False)
    colors = [FAMILY_COLORS[family[m]] for m in d["model"]]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(d["model"], d["WAPE"], color=colors)
    for y, v in enumerate(d["WAPE"]):
        ax.text(v + 0.2, y, f"{v:.1f}", va="center", fontsize=8)
    ax.set_xlabel("WAPE (%), 12 folds of 2025")
    ax.set_title("All models, 28-day forecast")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in FAMILY_COLORS.values()]
    ax.legend(handles, FAMILY_COLORS.keys(), fontsize=8, loc="upper right")
    return _finish(fig, save_path)


def plot_forecast(history: pd.DataFrame, forecast: pd.DataFrame, products: pd.DataFrame, actual: pd.DataFrame | None = None, save_path=None):
    """Total units: the last 12 weeks of history, the forecast, and by category as 7-day averages."""
    origin = history["date"].max()
    recent = history[history["date"] > origin - pd.Timedelta(days=84)]
    total_hist = recent.groupby("date")["units_sold"].sum()
    total_fc = forecast.groupby("date")["forecast"].sum()

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    ax = axes[0]
    ax.plot(total_hist.index, total_hist.values, color="#1f4e79", label="sales")
    ax.plot(total_fc.index, total_fc.values, color="#c0504d", lw=2, label="forecast")
    if actual is not None:
        total_act = actual.groupby("date")["units_sold"].sum()
        ax.plot(total_act.index, total_act.values, color="black", lw=1.2, ls="--", label="actual")
    ax.axvline(origin, color="grey", ls=":", lw=1)
    ax.set_title("Total units per day (all stores and products)")
    ax.set_ylabel("units")
    ax.legend()
    ax.tick_params(axis="x", rotation=30)

    cat = products[["product_id", "category"]]
    h = recent.merge(cat, on="product_id").groupby(["date", "category"])["units_sold"].sum().unstack()
    f = forecast.merge(cat, on="product_id").groupby(["date", "category"])["forecast"].sum().unstack()
    smooth = pd.concat([h, f]).rolling(7).mean()  # the average runs across the forecast origin
    for i, c in enumerate(smooth.columns):
        color = plt.rcParams["axes.prop_cycle"].by_key()["color"][i % 10]
        axes[1].plot(smooth.index[smooth.index <= origin], smooth.loc[smooth.index <= origin, c], color=color, label=c)
        axes[1].plot(smooth.index[smooth.index >= origin], smooth.loc[smooth.index >= origin, c], color=color, ls="--")
    axes[1].axvline(origin, color="grey", ls=":", lw=1)
    axes[1].set_title("By category, 7-day average (dashed: forecast)")
    axes[1].legend(fontsize=8)
    axes[1].tick_params(axis="x", rotation=30)
    return _finish(fig, save_path)
