"""Training and forecasting pipeline.

The pipeline builds the features from the cleaned sales history, trains the
boosting models on everything up to the forecast origin, and forecasts the next
`horizon` days (28 by default) for every store and product.

What has to be known for the forecast window: the calendar and the price and
promotion plan. If no plan is given, no promotions are assumed and prices stay
at the last regular price. The temperature is not needed (the model uses the
seasonal average).
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .features import CATEGORICAL_FEATURES, TARGET, build_features, feature_columns, public_holiday_flag
from .ml_models import LEVEL, _build_model
from .statistical_models import make_forecaster as make_statistical_forecaster

KEY = ["store_id", "product_id"]
BOOSTING = ("lightgbm", "xgboost")


# ------------------------------------------------------------ future rows


def make_future_frame(history: pd.DataFrame, origin: pd.Timestamp, horizon: int, plan: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rows for the forecast window, with the planned price and promotion.

    plan: optional table with date, store_id, product_id, discount_pct and
    optionally unit_price. Rows that are missing from the plan mean no promotion.
    """
    origin = pd.Timestamp(origin)
    dates = pd.date_range(origin + pd.Timedelta(days=1), periods=horizon, freq="D")

    last = history[history["date"] == origin][KEY + ["unit_price", "discount_pct"]].copy()
    if last.empty:
        raise ValueError(f"no sales on the origin date {origin.date()}")
    last["regular_price"] = last["unit_price"] / (1 - last["discount_pct"] / 100)
    series = last[KEY + ["regular_price"]]

    future = series.merge(pd.DataFrame({"date": dates}), how="cross")
    future["discount_pct"] = 0.0
    future["unit_price"] = np.nan

    if plan is not None:
        cols = [c for c in ["date", "store_id", "product_id", "discount_pct", "unit_price"] if c in plan.columns]
        p = plan[cols].copy()
        p["date"] = pd.to_datetime(p["date"])
        p = p.rename(columns={"discount_pct": "plan_discount", "unit_price": "plan_price"})
        future = future.merge(p, on=["date"] + KEY, how="left")
        future["discount_pct"] = future["plan_discount"].fillna(0.0)
        if "plan_price" in future:
            future["unit_price"] = future["plan_price"]
        future = future.drop(columns=[c for c in ["plan_discount", "plan_price"] if c in future])

    future["unit_price"] = future["unit_price"].fillna((future["regular_price"] * (1 - future["discount_pct"] / 100)).round(2))
    future["unit_price"] = future["unit_price"].round(2)
    future["promo_flag"] = (future["discount_pct"] > 0).astype(int)
    future["is_holiday"] = public_holiday_flag(pd.DatetimeIndex(future["date"]))
    future[TARGET] = np.nan
    future["temperature_c"] = np.nan
    return future.drop(columns="regular_price")


def build_all_features(history, future, stores, products, feature_cfg, horizon):
    """Feature table for the history and the forecast window together."""
    sales = pd.concat([history, future], ignore_index=True) if future is not None else history
    return build_features(
        sales,
        stores,
        products,
        horizon=horizon,
        lags=feature_cfg["lags"],
        windows=feature_cfg["rolling_windows"],
        holiday_cap=feature_cfg["holiday_cap_days"],
        eid_cap=feature_cfg["eid_cap_days"],
        promo_cap=feature_cfg["promo_cap_days"],
        climatology_fit=history,  # all history up to the origin
    )


# --------------------------------------------------------------- training


def _with_categories(x: pd.DataFrame, categories: dict) -> pd.DataFrame:
    x = x.copy()
    for col, cats in categories.items():
        x[col] = pd.Categorical(x[col], categories=cats)
    return x


def train_boosting(history_features: pd.DataFrame, kind: str, params: dict) -> dict:
    """Fit one boosting model (ratio target) on all rows with a complete history."""
    cols = feature_columns()
    train = history_features.dropna(subset=[LEVEL, "roll_mean_56", "trend_ratio"])
    categories = {c: sorted(history_features[c].unique().tolist()) for c in CATEGORICAL_FEATURES}

    level = train[LEVEL].to_numpy(dtype=float)
    model = _build_model(kind, "ratio", params)
    model.fit(_with_categories(train[cols], categories), train[TARGET].to_numpy(dtype=float) / level, sample_weight=level)

    return {
        "kind": kind,
        "model": model,
        "columns": cols,
        "categories": categories,
        "params": params,
        "origin": str(history_features["date"].max().date()),
        "training_rows": int(len(train)),
    }


def save_bundle(bundle: dict, models_dir: Path) -> Path:
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{bundle['kind']}.joblib"
    joblib.dump(bundle, path)
    return path


def load_bundle(kind: str, models_dir: Path) -> dict:
    path = Path(models_dir) / f"{kind}.joblib"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run scripts/train.py first.")
    return joblib.load(path)


def write_metadata(bundles: list[dict], models_dir: Path, horizon: int) -> None:
    meta = {
        "origin": bundles[0]["origin"],
        "horizon_days": horizon,
        "target": "ratio of units sold to roll_mean_28",
        "models": {
            b["kind"]: {"training_rows": b["training_rows"], "params": b["params"]} for b in bundles
        },
        "features": bundles[0]["columns"],
    }
    (Path(models_dir) / "metadata.json").write_text(json.dumps(meta, indent=2))


# --------------------------------------------------------------- forecast


def predict_boosting(bundle: dict, future_features: pd.DataFrame) -> np.ndarray:
    level = future_features[LEVEL].to_numpy(dtype=float)
    if np.isnan(level).any():
        raise ValueError("some forecast rows have no sales history (roll_mean_28 is empty)")
    x = _with_categories(future_features[bundle["columns"]], bundle["categories"])
    return np.clip(bundle["model"].predict(x) * level, 0, None)


def predict_sarimax(history_features: pd.DataFrame, future_features: pd.DataFrame) -> np.ndarray:
    """Fit SARIMAX per series on the last 365 days and forecast the window."""
    forecaster = make_statistical_forecaster("sarimax")
    pred = forecaster(history_features, future_features)
    if forecaster.fallbacks:
        print(f"warning: {len(forecaster.fallbacks)} series could not be fitted by SARIMAX, a flat mean was used")
    return pred
