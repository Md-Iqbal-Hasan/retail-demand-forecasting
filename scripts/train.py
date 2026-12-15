"""Train the boosting models for a forecast origin.

Builds the features from the cleaned sales, trains LightGBM and XGBoost (tuned
settings from configs/tuned_params.yaml) on all data up to the origin and saves
them to models/.

Usage:
    python scripts/train.py
    python scripts/train.py --origin 2025-12-03 --models lightgbm
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import pandas as pd
import yaml

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_forecast.pipeline import build_all_features, save_bundle, train_boosting, write_metadata  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Train the forecasting models")
    parser.add_argument("--origin", default=None, help="last day of data to use (default: last day in the data)")
    parser.add_argument("--models", default="lightgbm,xgboost")
    parser.add_argument("--models-dir", default=None)
    args = parser.parse_args()

    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / "configs" / "tuned_params.yaml") as f:
        tuned = yaml.safe_load(f)

    processed = ROOT / cfg["paths"]["processed_data"]
    raw = ROOT / cfg["paths"]["raw_data"]
    horizon = cfg["forecast"]["horizon_days"]
    models_dir = Path(args.models_dir) if args.models_dir else ROOT / cfg["paths"]["models"]

    sales = pd.read_csv(processed / "sales_clean.csv", parse_dates=["date"])
    origin = pd.Timestamp(args.origin) if args.origin else sales["date"].max()
    history = sales[sales["date"] <= origin]
    stores, products = pd.read_csv(raw / "stores.csv"), pd.read_csv(raw / "products.csv")
    print(f"origin {origin.date()}, {len(history):,} rows of history")

    feats = build_all_features(history, None, stores, products, cfg["features"], horizon)

    bundles = []
    for kind in args.models.split(","):
        t = time.time()
        bundle = train_boosting(feats, kind, tuned[kind]["params"])
        path = save_bundle(bundle, models_dir)
        bundles.append(bundle)
        print(f"{kind}: trained on {bundle['training_rows']:,} rows in {time.time() - t:.0f}s -> {path}")
    write_metadata(bundles, models_dir, horizon)


if __name__ == "__main__":
    main()
