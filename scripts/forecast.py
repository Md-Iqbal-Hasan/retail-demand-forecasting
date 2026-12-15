"""Forecast the next 28 days for every store and product.

Needs trained models (scripts/train.py) for the same origin. The forecast
origin is the last day with sales; the forecast covers the 28 days after it.

Price and promotion plan:
  --promo-plan FILE   CSV with date, store_id, product_id, discount_pct
                      (and optionally unit_price). Rows that are missing mean
                      no promotion.
  without a plan      no promotions are assumed, prices stay at the last
                      regular price.
  past origin         if --origin is earlier than the last day in the data, the
                      real price and promotion plan of that period is used and
                      the forecast is compared with the actual sales.

Models: ensemble (default: mean of LightGBM, XGBoost and SARIMAX), lightgbm,
xgboost, sarimax.

Usage:
    python scripts/forecast.py
    python scripts/forecast.py --model lightgbm --promo-plan plan.csv
    python scripts/forecast.py --origin 2025-12-03 --model lightgbm
"""

import argparse
import sys
import warnings
from pathlib import Path

import matplotlib
import pandas as pd
import yaml

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_forecast.pipeline import (  # noqa: E402
    BOOSTING,
    build_all_features,
    load_bundle,
    make_future_frame,
    predict_boosting,
    predict_sarimax,
)
from retail_forecast.report_plots import plot_forecast  # noqa: E402

COMPONENTS = {
    "ensemble": ["lightgbm", "xgboost", "sarimax"],
    "lightgbm": ["lightgbm"],
    "xgboost": ["xgboost"],
    "sarimax": ["sarimax"],
}


def main():
    parser = argparse.ArgumentParser(description="Forecast the next 28 days")
    parser.add_argument("--origin", default=None, help="forecast origin (default: last day in the data)")
    parser.add_argument("--model", choices=list(COMPONENTS), default=None)
    parser.add_argument("--promo-plan", default=None)
    parser.add_argument("--models-dir", default=None)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--no-chart", action="store_true")
    args = parser.parse_args()

    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    horizon = cfg["forecast"]["horizon_days"]
    model_name = args.model or cfg["pipeline"]["default_model"]
    models_dir = Path(args.models_dir) if args.models_dir else ROOT / cfg["paths"]["models"]
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / cfg["pipeline"]["forecast_dir"]

    processed = ROOT / cfg["paths"]["processed_data"]
    raw = ROOT / cfg["paths"]["raw_data"]
    sales = pd.read_csv(processed / "sales_clean.csv", parse_dates=["date"])
    stores, products = pd.read_csv(raw / "stores.csv"), pd.read_csv(raw / "products.csv")

    origin = pd.Timestamp(args.origin) if args.origin else sales["date"].max()
    history = sales[sales["date"] <= origin]
    window = sales[(sales["date"] > origin) & (sales["date"] <= origin + pd.Timedelta(days=horizon))]
    backtest = len(window) > 0

    # ---- price and promotion plan
    if args.promo_plan:
        plan = pd.read_csv(args.promo_plan)
        print(f"promotion plan: {args.promo_plan}")
    elif backtest:
        plan = window[["date", "store_id", "product_id", "discount_pct", "unit_price"]]
        print("origin is before the end of the data: using the real price and promotion plan of the window")
    else:
        plan = None
        print("no promotion plan given: assuming no promotions and the last regular prices")

    future = make_future_frame(history, origin, horizon, plan)
    feats = build_all_features(history, future, stores, products, cfg["features"], horizon)
    hist_feats = feats[feats["date"] <= origin]
    fut_feats = feats[feats["date"] > origin].reset_index(drop=True)

    # ---- predictions
    out = fut_feats[["date", "store_id", "product_id"]].copy()
    for name in COMPONENTS[model_name]:
        if name in BOOSTING:
            bundle = load_bundle(name, models_dir)
            if bundle["origin"] != str(origin.date()):
                raise ValueError(
                    f"{name} was trained for origin {bundle['origin']}, not {origin.date()}. "
                    f"Run: python scripts/train.py --origin {origin.date()}"
                )
            out[name] = predict_boosting(bundle, fut_feats)
        else:
            print("fitting SARIMAX for 100 series (about 1.5 minutes) ...")
            out[name] = predict_sarimax(hist_feats, fut_feats)
        print(f"{name} done")

    parts = COMPONENTS[model_name]
    out["forecast"] = out[parts].mean(axis=1)
    out = out[["date", "store_id", "product_id", "forecast"] + (parts if len(parts) > 1 else [])]
    out[[c for c in out.columns if c in ["forecast"] + parts]] = out[[c for c in out.columns if c in ["forecast"] + parts]].round(1)

    out_dir.mkdir(parents=True, exist_ok=True)
    first, last = out["date"].min().date(), out["date"].max().date()
    path = out_dir / f"forecast_{first}_to_{last}.csv"
    out.to_csv(path, index=False)

    print(f"\nforecast {first} to {last}, model: {model_name}, {len(out):,} rows -> {path}")
    print(f"total units: {out['forecast'].sum():,.0f} ({out['forecast'].sum() / horizon:,.0f} per day)")

    if backtest:
        merged = out.merge(window[["date", "store_id", "product_id", "units_sold"]], on=["date", "store_id", "product_id"])
        wape = (merged["forecast"] - merged["units_sold"]).abs().sum() / merged["units_sold"].sum() * 100
        bias = (merged["forecast"].sum() / merged["units_sold"].sum() - 1) * 100
        print(f"compared with the actual sales: WAPE {wape:.2f}%, bias {bias:+.2f}%")

    if not args.no_chart:
        chart = ROOT / cfg["paths"]["figures"] / ("29_forecast.png" if not backtest else "29_forecast_backtest.png")
        plot_forecast(history, out, products, window if backtest else None, chart)
        print(f"chart: {chart}")


if __name__ == "__main__":
    main()
