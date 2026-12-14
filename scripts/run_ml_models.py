"""Backtest the gradient boosting models (LightGBM, XGBoost).

Same 12 folds as the baselines and statistical models. Finished folds are
cached in data/processed/cache/, so the script can be stopped and started
again (use --max-minutes to stop after a set time).

Usage:
    python scripts/run_ml_models.py
    python scripts/run_ml_models.py --max-minutes 3
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import matplotlib
import pandas as pd
import yaml

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_forecast.baselines import BASELINES  # noqa: E402
from retail_forecast.evaluation import add_segments, make_folds, run_backtest  # noqa: E402
from retail_forecast.metrics import metrics_table  # noqa: E402
from retail_forecast.ml_models import make_forecaster  # noqa: E402
from retail_forecast.report_plots import plot_feature_importance, plot_segment_wape, plot_total_forecast  # noqa: E402

# key: (library, target, name shown in the reports)
VARIANTS = {
    "lgbm_raw": ("lightgbm", "raw", "LightGBM (raw target)"),
    "lgbm_poisson": ("lightgbm", "poisson", "LightGBM (Poisson)"),
    "lgbm_ratio": ("lightgbm", "ratio", "LightGBM (ratio target)"),
    "xgb_ratio": ("xgboost", "ratio", "XGBoost (ratio target)"),
}
STAT_NAMES = {"ets": "ETS (Holt-Winters)", "sarima": "SARIMA", "sarimax": "SARIMAX (promo + Eid)"}


def to_markdown(df: pd.DataFrame, digits: int = 1) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Backtest LightGBM and XGBoost")
    parser.add_argument("--max-minutes", type=float, default=None, help="stop after this many minutes")
    args = parser.parse_args()

    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    processed = ROOT / cfg["paths"]["processed_data"]
    df = pd.read_csv(processed / "features.csv", parse_dates=["date"])
    folds = make_folds(df["date"].max(), cfg["evaluation"]["n_folds"], cfg["forecast"]["horizon_days"])

    cache = processed / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    started = time.time()

    for key, (lib, target, name) in VARIANTS.items():
        forecaster = make_forecaster(lib, target)
        for fold in folds:
            path = cache / f"{key}_fold{fold.number:02d}.csv"
            if path.exists():
                continue
            if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
                print("time limit reached, run the script again to continue")
                return
            t = time.time()
            res = run_backtest(df, forecaster, [fold], name)
            res.to_csv(path, index=False)

            if key == "lgbm_ratio":
                gain = forecaster.model.booster_.feature_importance(importance_type="gain")
                pd.Series(gain, index=forecaster.columns, name="gain").to_csv(cache / f"importance_{key}_fold{fold.number:02d}.csv")
            print(f"{key} fold {fold.number}/{len(folds)} done in {time.time() - t:.0f}s")

    # everything is cached: assemble
    ml = pd.concat(
        [pd.read_csv(cache / f"{k}_fold{f.number:02d}.csv", parse_dates=["date"]) for k in VARIANTS for f in folds],
        ignore_index=True,
    )
    parts = [pd.concat([run_backtest(df, fn, folds, name) for name, fn in BASELINES.items()], ignore_index=True)]
    for kind, name in STAT_NAMES.items():
        files = [cache / f"{kind}_fold{f.number:02d}.csv" for f in folds]
        if all(p.exists() for p in files):
            parts.append(pd.concat([pd.read_csv(p, parse_dates=["date"]) for p in files], ignore_index=True))
    parts.append(ml)
    results = pd.concat(parts, ignore_index=True).drop(columns="fallback", errors="ignore")

    overall = metrics_table(results, by="model").sort_values("WAPE")
    reports = ROOT / "reports"
    overall.to_csv(reports / "model_metrics_with_ml.csv", index=False)

    seg = add_segments(results, df)
    products = pd.read_csv(ROOT / cfg["paths"]["raw_data"] / "products.csv")[["product_id", "category"]]
    seg = seg.merge(products, on="product_id")
    order = overall["model"].tolist()
    by_segment = metrics_table(seg, by=["model", "segment"]).pivot(index="model", columns="segment", values="WAPE")
    by_segment = by_segment.loc[order, ["Normal", "Promotion", "Eid period"]].reset_index()
    by_category = metrics_table(seg, by=["model", "category"]).pivot(index="model", columns="category", values="WAPE")
    by_category = by_category.loc[order].reset_index()

    ml_names = [v[2] for v in VARIANTS.values()]
    by_horizon = metrics_table(results[results["model"].isin(ml_names + ["SARIMAX (promo + Eid)"])], by=["model", "horizon_day"])
    horizon_table = by_horizon[by_horizon["horizon_day"].isin([1, 7, 14, 21, 28])].pivot(
        index="model", columns="horizon_day", values="WAPE").reset_index()
    horizon_table.columns = ["model"] + [f"day {int(c)}" for c in horizon_table.columns[1:]]

    imp = pd.concat([pd.read_csv(cache / f"importance_lgbm_ratio_fold{f.number:02d}.csv", index_col=0)["gain"] for f in folds], axis=1)
    share = (imp / imp.sum()).mean(axis=1).sort_values(ascending=False)
    imp_table = share.head(12).mul(100).rename("gain share (%)").reset_index().rename(columns={"index": "feature"})

    md = [
        "# Machine learning model results",
        "",
        f"Same {len(folds)} rolling-origin folds ({folds[0].test_start.date()} to {folds[-1].test_end.date()}), "
        "28 days ahead, 100 series. One global model per fold is trained on all series with the feature table "
        "(sales features lagged by at least 28 days). Settings are the defaults in `ml_models.py`; tuning comes later.",
        "",
        "Target variants: raw = units sold; Poisson = units sold with a Poisson objective; "
        "ratio = units sold divided by the 28-day average available 28 days earlier, weighted by that average.",
        "",
        "## Overall",
        "",
        to_markdown(overall.drop(columns="rows"), 2),
        "",
        "## WAPE (%) by type of day",
        "",
        to_markdown(by_segment),
        "",
        "## WAPE (%) by category",
        "",
        to_markdown(by_category),
        "",
        "## WAPE (%) by days ahead",
        "",
        to_markdown(horizon_table),
        "",
        "## Most used features (LightGBM ratio, average over folds)",
        "",
        to_markdown(imp_table, 2),
        "",
    ]
    (reports / "ml_results.md").write_text("\n".join(md))

    fig_dir = ROOT / cfg["paths"]["figures"]
    shown = ["Weekday average (4 weeks)", "SARIMAX (promo + Eid)", "LightGBM (ratio target)", "XGBoost (ratio target)"]
    plot_segment_wape(seg[seg["model"].isin(shown)], fig_dir / "17_ml_error_by_segment.png")
    plot_feature_importance(share, 15, fig_dir / "18_feature_importance.png")
    plot_total_forecast(results, 3, ["SARIMAX (promo + Eid)", "LightGBM (ratio target)", "Weekday average (4 weeks)"],
                        fig_dir / "19_ml_eid_fold.png")

    print(overall.round(2).to_string(index=False))
    print("saved reports/ml_results.md and charts")


if __name__ == "__main__":
    main()
