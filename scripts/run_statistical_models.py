"""Backtest the statistical models (ETS, SARIMA, SARIMAX).

The models are fitted once per series and fold, which takes a while (about 25
minutes for everything on one core). Finished folds are cached in
data/processed/cache/, so the script can be stopped and started again and it
continues where it left off.

Usage:
    python scripts/run_statistical_models.py
    python scripts/run_statistical_models.py --models ets,sarima
    python scripts/run_statistical_models.py --max-minutes 4    # stop after ~4 minutes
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
from retail_forecast.report_plots import plot_segment_wape, plot_total_forecast  # noqa: E402
from retail_forecast.statistical_models import make_forecaster  # noqa: E402

NAMES = {
    "ets": "ETS (Holt-Winters)",
    "sarima": "SARIMA",
    "sarimax": "SARIMAX (promo + Eid)",
}


def to_markdown(df: pd.DataFrame, digits: int = 1) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Backtest ETS, SARIMA and SARIMAX")
    parser.add_argument("--models", default="ets,sarima,sarimax")
    parser.add_argument("--history-days", type=int, default=365)
    parser.add_argument("--max-minutes", type=float, default=None, help="stop after this many minutes")
    args = parser.parse_args()
    kinds = args.models.split(",")

    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    horizon = cfg["forecast"]["horizon_days"]
    processed = ROOT / cfg["paths"]["processed_data"]

    df = pd.read_csv(processed / "features.csv", parse_dates=["date"])
    folds = make_folds(df["date"].max(), cfg["evaluation"]["n_folds"], horizon)

    cache = processed / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    started = time.time()

    for kind in kinds:
        forecaster = make_forecaster(kind, args.history_days)
        for fold in folds:
            path = cache / f"{kind}_fold{fold.number:02d}.csv"
            if path.exists():
                continue
            if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
                print("time limit reached, run the script again to continue")
                return
            t = time.time()
            forecaster.fallbacks.clear()
            res = run_backtest(df, forecaster, [fold], NAMES[kind])
            failed = set(forecaster.fallbacks)
            res["fallback"] = [(s, p) in failed for s, p in zip(res["store_id"], res["product_id"])]
            res.to_csv(path, index=False)
            print(f"{kind} fold {fold.number}/{len(folds)} done in {time.time() - t:.0f}s, fallbacks: {len(failed)}")

    # all folds are cached: assemble the results
    stat = pd.concat(
        [pd.read_csv(cache / f"{k}_fold{f.number:02d}.csv", parse_dates=["date"]) for k in kinds for f in folds],
        ignore_index=True,
    )
    base = pd.concat([run_backtest(df, fn, folds, name) for name, fn in BASELINES.items()], ignore_index=True)
    base["fallback"] = False
    results = pd.concat([base, stat], ignore_index=True)

    overall = metrics_table(results, by="model").sort_values("WAPE")
    fallback_count = results.groupby("model")["fallback"].sum() // 1
    overall["fallback rows"] = overall["model"].map(fallback_count).astype(int)

    reports = ROOT / "reports"
    overall.to_csv(reports / "model_metrics_with_statistical.csv", index=False)

    seg = add_segments(results, df)
    products = pd.read_csv(ROOT / cfg["paths"]["raw_data"] / "products.csv")[["product_id", "category"]]
    seg = seg.merge(products, on="product_id")

    order = overall["model"].tolist()
    by_segment = metrics_table(seg, by=["model", "segment"]).pivot(index="model", columns="segment", values="WAPE")
    by_segment = by_segment.loc[order, ["Normal", "Promotion", "Eid period"]].reset_index()
    by_category = metrics_table(seg, by=["model", "category"]).pivot(index="model", columns="category", values="WAPE")
    by_category = by_category.loc[order].reset_index()

    md = [
        "# Statistical model results",
        "",
        f"Same {len(folds)} rolling-origin folds as the baselines ({folds[0].test_start.date()} to "
        f"{folds[-1].test_end.date()}), 28 days ahead, 100 series. Each model is fitted per series on the last "
        f"{args.history_days} days before the forecast origin, on the log of units sold.",
        "",
        "## Overall (statistical models and baselines)",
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
    ]
    (reports / "statistical_results.md").write_text("\n".join(md))

    fig_dir = ROOT / cfg["paths"]["figures"]
    shown = ["Weekday average (4 weeks)"] + [NAMES[k] for k in kinds]
    plot_segment_wape(seg[seg["model"].isin(shown)], fig_dir / "15_statistical_error_by_segment.png")
    plot_total_forecast(results, 3, [NAMES["sarima"], NAMES["sarimax"], "Weekday average (4 weeks)"],
                        fig_dir / "16_statistical_eid_fold.png")

    print(overall.round(2).to_string(index=False))
    print("saved reports/statistical_results.md and charts")


if __name__ == "__main__":
    main()
