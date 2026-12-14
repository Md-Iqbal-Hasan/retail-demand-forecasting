"""Build the feature table used for modelling.

Reads data/processed/sales_clean.csv and writes data/processed/features.csv.

Usage:
    python scripts/build_features.py
"""

import sys
import warnings
from pathlib import Path

import pandas as pd
import yaml

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_forecast.features import build_features, feature_columns  # noqa: E402


def main():
    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    fc = cfg["features"]
    horizon = cfg["forecast"]["horizon_days"]

    processed = ROOT / cfg["paths"]["processed_data"]
    raw = ROOT / cfg["paths"]["raw_data"]
    sales = pd.read_csv(processed / "sales_clean.csv", parse_dates=["date"])
    stores = pd.read_csv(raw / "stores.csv")
    products = pd.read_csv(raw / "products.csv")

    fit_part = sales[sales["date"] <= fc["climatology_fit_until"]]

    feats = build_features(
        sales,
        stores,
        products,
        horizon=horizon,
        lags=fc["lags"],
        windows=fc["rolling_windows"],
        holiday_cap=fc["holiday_cap_days"],
        eid_cap=fc["eid_cap_days"],
        promo_cap=fc["promo_cap_days"],
        climatology_fit=fit_part,
    )

    cols = feature_columns(horizon, fc["lags"], fc["rolling_windows"])
    complete = feats.dropna(subset=cols)
    warmup_days = (feats["date"].min(), complete["date"].min())

    feats.round(4).to_csv(processed / "features.csv", index=False)

    print(f"features.csv: {len(feats):,} rows, {len(cols)} model features")
    print(f"rows with all features: {len(complete):,} (first complete date {warmup_days[1].date()})")
    print(f"saved {processed / 'features.csv'}")


if __name__ == "__main__":
    main()
