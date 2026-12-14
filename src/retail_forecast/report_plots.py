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
