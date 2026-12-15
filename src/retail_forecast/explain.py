"""Explaining the boosting model with SHAP values.

For every evaluation fold the tuned LightGBM (ratio target) is trained on the
data before the forecast origin and SHAP values are computed for the rows of
that fold's test window, so all explanations are for forecasts the model made
without seeing the answers. LightGBM's own exact TreeSHAP (`pred_contrib`) is
used for the values and the shap package for the summary plot.

The model predicts a ratio (units sold divided by the recent 28-day level), so
SHAP values are in ratio units: 0.10 means "ten percent of the usual level".
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .features import (
    CALENDAR_FEATURES,
    CATEGORICAL_FEATURES,
    CLIMATE_FEATURES,
    HOLIDAY_FEATURES,
    PRICE_PROMO_FEATURES,
    STATIC_FEATURES,
    TARGET,
    feature_columns,
)
from .ml_models import LEVEL, _build_model, prepare_inputs

HISTORY_FEATURES = [
    "lag_28", "lag_35", "lag_42", "lag_49", "lag_56",
    "roll_mean_7", "roll_mean_14", "roll_mean_28", "roll_mean_56",
    "roll_std_28", "same_weekday_mean_4", "trend_ratio",
]

GROUPS = {
    "Calendar": CALENDAR_FEATURES,
    "Holidays and Eid": HOLIDAY_FEATURES,
    "Price and promotion": PRICE_PROMO_FEATURES,
    "Sales history": HISTORY_FEATURES,
    "Climate": CLIMATE_FEATURES,
    "Store and product": STATIC_FEATURES,
}

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def explain_fold(df: pd.DataFrame, fold, params: dict, kind: str = "lightgbm") -> pd.DataFrame:
    """Train for one fold and return SHAP values and feature values of its test rows."""
    cols = feature_columns()
    train = df[df["date"] <= fold.origin].dropna(subset=[LEVEL, "roll_mean_56", "trend_ratio"])
    test = df[(df["date"] >= fold.test_start) & (df["date"] <= fold.test_end)]
    x_train, x_test = prepare_inputs([train, test], cols)

    level = train[LEVEL].to_numpy(dtype=float)
    model = _build_model(kind, "ratio", params)
    model.fit(x_train, train[TARGET].to_numpy(dtype=float) / level, sample_weight=level)

    contrib = model.booster_.predict(x_test, pred_contrib=True)
    gain = model.booster_.feature_importance(importance_type="gain")

    out = test[["date", "store_id", "product_id", TARGET, LEVEL]].reset_index(drop=True)
    out["fold"] = fold.number
    out["base_value"] = contrib[:, -1]
    out["pred_ratio"] = model.predict(x_test)
    shap_part = pd.DataFrame(contrib[:, :-1], columns=[f"shap__{c}" for c in cols])
    values = x_test.reset_index(drop=True).copy()
    for c in CATEGORICAL_FEATURES:
        values[c] = values[c].cat.codes
    values.columns = [f"val__{c}" for c in cols]
    out = pd.concat([out, shap_part, values], axis=1)

    gain_row = pd.DataFrame([gain], columns=[f"gain__{c}" for c in cols])
    out = pd.concat([out, pd.concat([gain_row] * len(out), ignore_index=True)], axis=1)
    return out


def split_columns(shap_df: pd.DataFrame):
    cols = feature_columns()
    shap_values = shap_df[[f"shap__{c}" for c in cols]].set_axis(cols, axis=1)
    feature_values = shap_df[[f"val__{c}" for c in cols]].set_axis(cols, axis=1)
    return shap_values, feature_values


def importance_table(shap_df: pd.DataFrame) -> pd.DataFrame:
    """Mean absolute SHAP value and the LightGBM gain share, per feature."""
    cols = feature_columns()
    shap_values, _ = split_columns(shap_df)
    mean_abs = shap_values.abs().mean()
    gain = shap_df.groupby("fold")[[f"gain__{c}" for c in cols]].first()
    gain.columns = cols
    gain_share = gain.div(gain.sum(axis=1), axis=0).mean()
    out = pd.DataFrame({"mean_abs_shap": mean_abs, "gain_share": gain_share})
    out["shap_share"] = out["mean_abs_shap"] / out["mean_abs_shap"].sum()
    out["shap_rank"] = out["shap_share"].rank(ascending=False).astype(int)
    out["gain_rank"] = out["gain_share"].rank(ascending=False).astype(int)
    return out.sort_values("shap_share", ascending=False)


def group_importance(shap_df: pd.DataFrame) -> pd.Series:
    shap_values, _ = split_columns(shap_df)
    totals = {g: shap_values[cols].abs().sum(axis=1).mean() for g, cols in GROUPS.items()}
    s = pd.Series(totals)
    return (s / s.sum()).sort_values(ascending=False)


# ---------------------------------------------------------------- plots


def _finish(fig, save_path):
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_shap_summary(shap_df: pd.DataFrame, save_path=None, max_display: int = 15, sample: int = 8000):
    shap_values, feature_values = split_columns(shap_df)
    idx = shap_df.sample(min(sample, len(shap_df)), random_state=0).index
    plt.figure(figsize=(9, 6.5))
    shap.summary_plot(shap_values.loc[idx].to_numpy(), feature_values.loc[idx], max_display=max_display, show=False)
    fig = plt.gcf()
    fig.axes[0].set_xlabel("SHAP value (effect on the predicted ratio to the usual level)")
    fig.axes[0].set_title("What drives the forecasts", fontweight="bold")
    return _finish(fig, save_path)


def plot_importance_comparison(table: pd.DataFrame, save_path=None, top: int = 12):
    t = table.head(top).iloc[::-1]
    y = np.arange(len(t))
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(y + 0.2, t["shap_share"] * 100, height=0.4, color="#1f4e79", label="mean |SHAP|")
    ax.barh(y - 0.2, t["gain_share"] * 100, height=0.4, color="#c9d3dc", label="LightGBM gain")
    ax.set_yticks(y)
    ax.set_yticklabels(t.index)
    ax.set_xlabel("share of total (%)")
    ax.set_title("Feature importance: SHAP and gain")
    ax.legend()
    return _finish(fig, save_path)


def learned_effects(shap_df: pd.DataFrame, products: pd.DataFrame) -> dict:
    """Total effect of the promotion, Eid and weekday features, as the model learned it."""
    shap_values, feature_values = split_columns(shap_df)
    d = shap_df[["date", "store_id", "product_id"]].copy()
    d = d.merge(products[["product_id", "category"]], on="product_id", how="left")
    d["promo_effect"] = shap_values[PRICE_PROMO_FEATURES].sum(axis=1).to_numpy()
    d["eid_effect"] = shap_values[HOLIDAY_FEATURES].sum(axis=1).to_numpy()
    d["calendar_effect"] = shap_values[CALENDAR_FEATURES].sum(axis=1).to_numpy()
    d["discount_pct"] = feature_values["discount_pct"].to_numpy()
    d["dayofweek"] = feature_values["dayofweek"].to_numpy()
    to_next = feature_values["days_to_next_eid"].to_numpy()
    since = feature_values["days_since_last_eid"].to_numpy()
    d["days_to_eid"] = np.where(to_next <= 14, -to_next, np.where(since <= 5, since, np.nan))

    promo = d.groupby(["category", "discount_pct"])["promo_effect"].mean().unstack("category")
    eid = d.dropna(subset=["days_to_eid"]).groupby("days_to_eid")["eid_effect"].mean()
    weekday = d.groupby("dayofweek")["calendar_effect"].mean()
    weekday.index = DAY_NAMES
    return {"promo": promo, "eid": eid, "weekday": weekday}


def plot_learned_effects(effects: dict, save_path=None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))

    promo = effects["promo"]
    for cat in promo.columns:
        axes[0].plot(promo.index, promo[cat], marker="o", label=cat)
    axes[0].set_xlabel("discount (%)")
    axes[0].set_ylabel("effect on the ratio to the usual level")
    axes[0].set_title("Price and promotion features")
    axes[0].legend(fontsize=8)

    eid = effects["eid"]
    axes[1].bar(eid.index, eid.values, color=["#c0504d" if v < 0 else "#1f4e79" for v in eid.values])
    axes[1].axhline(0, color="grey", lw=0.8)
    axes[1].set_xlabel("days to Eid (0 = Eid day)")
    axes[1].set_title("Holiday and Eid features")

    wd = effects["weekday"]
    axes[2].bar(wd.index, wd.values, color=["#1f4e79" if v > 0.05 else "#9db4c8" for v in wd.values])
    axes[2].axhline(0, color="grey", lw=0.8)
    axes[2].set_title("Calendar features by weekday")
    return _finish(fig, save_path)


def plot_local_explanation(row: pd.Series, raw_values: pd.Series, save_path=None, top: int = 9):
    """Bar chart of the largest SHAP contributions for one forecast."""
    cols = feature_columns()
    contrib = pd.Series({c: row[f"shap__{c}"] for c in cols})
    order = contrib.abs().sort_values(ascending=False).head(top).index
    shown = contrib[order].iloc[::-1]
    labels = []
    for c in shown.index:
        v = raw_values[c]
        labels.append(f"{c} = {v:g}" if isinstance(v, (int, float, np.floating, np.integer)) else f"{c} = {v}")

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.barh(labels, shown.values, color=["#c0504d" if v < 0 else "#1f4e79" for v in shown.values])
    ax.axvline(0, color="grey", lw=0.8)
    others = contrib.drop(order).sum()
    ax.set_xlabel("effect on the predicted ratio to the usual level")
    ax.set_title(
        f"{row['store_id']} / {row['product_id']} on {pd.Timestamp(row['date']).date()}: "
        f"base {row['base_value']:.2f} + effects = {row['pred_ratio']:.2f} (other features {others:+.2f})",
        fontsize=9, fontweight="bold",
    )
    return _finish(fig, save_path)
