"""Backtest the baseline forecasts.

Runs every baseline over the rolling-origin folds and writes the metrics to
reports/ and the charts to reports/figures/.

Usage:
    python scripts/run_baselines.py
"""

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

from retail_forecast.baselines import BASELINES  # noqa: E402
from retail_forecast.evaluation import add_segments, make_folds, run_backtest  # noqa: E402
from retail_forecast.metrics import metrics_table  # noqa: E402
from retail_forecast.report_plots import plot_segment_wape, plot_total_forecast, plot_wape_by_fold  # noqa: E402


def to_markdown(df: pd.DataFrame, digits: int = 1) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    horizon = cfg["forecast"]["horizon_days"]
    n_folds = cfg["evaluation"]["n_folds"]

    sales = pd.read_csv(ROOT / cfg["paths"]["processed_data"] / "sales_clean.csv", parse_dates=["date"])
    products = pd.read_csv(ROOT / cfg["paths"]["raw_data"] / "products.csv")

    folds = make_folds(sales["date"].max(), n_folds, horizon)
    print(f"{n_folds} folds, test windows {folds[0].test_start.date()} to {folds[-1].test_end.date()}")

    results = pd.concat(
        [run_backtest(sales, fn, folds, name) for name, fn in BASELINES.items()], ignore_index=True
    )

    reports = ROOT / "reports"
    overall = metrics_table(results, by="model").sort_values("WAPE")
    overall.to_csv(reports / "baseline_metrics.csv", index=False)
    metrics_table(results, by=["model", "fold"]).to_csv(reports / "baseline_metrics_by_fold.csv", index=False)

    seg = add_segments(results, sales).merge(products[["product_id", "category"]], on="product_id")
    by_segment = metrics_table(seg, by=["model", "segment"]).pivot(index="model", columns="segment", values="WAPE")
    by_category = metrics_table(seg, by=["model", "category"]).pivot(index="model", columns="category", values="WAPE")
    order = overall["model"].tolist()
    by_segment = by_segment.loc[order, ["Normal", "Promotion", "Eid period"]].reset_index()
    by_category = by_category.loc[order].reset_index()

    fold_rows = [(f.number, f.origin.date(), f.test_start.date(), f.test_end.date()) for f in folds]
    fold_table = pd.DataFrame(fold_rows, columns=["fold", "forecast origin", "test start", "test end"])

    md = [
        "# Baseline results",
        "",
        f"Rolling-origin cross-validation with {n_folds} folds. Every fold forecasts the next "
        f"{horizon} days for all 100 store-product series from sales up to the forecast origin. "
        "The test windows are back to back and cover "
        f"{folds[0].test_start.date()} to {folds[-1].test_end.date()}.",
        "",
        "WAPE, MAPE and bias are in percent, MAE and RMSE in units. Positive bias means the "
        "forecast is too high.",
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
        "## Folds",
        "",
        to_markdown(fold_table),
        "",
    ]
    (reports / "baseline_results.md").write_text("\n".join(md))

    fig_dir = ROOT / cfg["paths"]["figures"]
    plot_wape_by_fold(results, folds, fig_dir / "12_baseline_wape_by_fold.png")
    plot_segment_wape(seg, fig_dir / "13_baseline_error_by_segment.png")
    plot_total_forecast(
        results, 3, ["Weekday average (4 weeks)", "Moving average (28 days)"], fig_dir / "14_baseline_eid_fold.png"
    )

    print(overall.round(2).to_string(index=False))
    print("saved reports/baseline_*.csv, reports/baseline_results.md and 3 charts")


if __name__ == "__main__":
    main()
