"""Error analysis of the tuned LightGBM forecasts.

Uses the cached backtest rows (data/processed/cache/lgbm_tuned_fold*.csv, made
by run_model_comparison.py) and writes reports/error_analysis.md and charts.

Usage:
    python scripts/run_error_analysis.py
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

from retail_forecast import error_analysis as ea  # noqa: E402
from retail_forecast.evaluation import make_folds  # noqa: E402
from retail_forecast.reporting import to_markdown  # noqa: E402


def main():
    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    processed = ROOT / cfg["paths"]["processed_data"]
    raw = ROOT / cfg["paths"]["raw_data"]

    features = pd.read_csv(processed / "features.csv", parse_dates=["date"])
    folds = make_folds(features["date"].max(), cfg["evaluation"]["n_folds"], cfg["forecast"]["horizon_days"])
    results = pd.concat(
        [pd.read_csv(processed / "cache" / f"lgbm_tuned_fold{f.number:02d}.csv", parse_dates=["date"]) for f in folds],
        ignore_index=True,
    )
    d = ea.prepare(results, features, pd.read_csv(raw / "stores.csv"), pd.read_csv(raw / "products.csv"))

    overall = ea.breakdown(d.assign(all="all"), "all").drop(columns="all")
    tables = {
        "store": ea.breakdown(d, "store_id"),
        "product": ea.breakdown(d, "product_name"),
        "category": ea.breakdown(d, "category"),
        "tier": ea.breakdown(d, "volume_tier"),
        "segment": ea.breakdown(d, "segment"),
        "weekday": ea.breakdown(d, "weekday"),
        "horizon_week": ea.breakdown(d, "horizon_week"),
        "discount": ea.breakdown(d, "discount_pct"),
    }
    by_month = ea.breakdown(d, "month")
    by_horizon = ea.breakdown(d, "horizon_day")
    series = ea.breakdown(d, ["store_id", "product_name"])
    worst_series = series.sort_values("excess", ascending=False).head(8)
    agg = ea.aggregation_levels(d)
    cal = ea.calibration(d)

    # days where the total over all series is furthest off
    daily = d.groupby("date")[["actual", "forecast"]].sum()
    daily["error %"] = (daily["forecast"] - daily["actual"]) / daily["actual"] * 100
    worst_days = daily.reindex(daily["error %"].abs().sort_values(ascending=False).index).head(8).reset_index()
    worst_days["weekday"] = worst_days["date"].dt.day_name().str[:3]
    worst_days["date"] = worst_days["date"].dt.date.astype(str)

    temp_corr, temp_bands = ea.temperature_check(d)
    eid_table = ea.eid_events(d)

    fig_dir = ROOT / cfg["paths"]["figures"]
    ea.plot_error_by_group(tables, fig_dir / "26_error_by_group.png")
    ea.plot_error_over_time(by_month, by_horizon, fig_dir / "27_error_over_time.png")
    ea.plot_calibration_and_aggregation(cal, agg, fig_dir / "28_calibration_and_aggregation.png")

    def fmt(t, key):
        t = t.copy()
        t = t.rename(columns={"WAPE": "WAPE %", "noise floor": "noise floor %", "excess": "excess %", "Bias": "bias %", "avg units": "avg units"})
        return to_markdown(t.drop(columns="rows"), 1)

    md = [
        "# Error analysis (tuned LightGBM)",
        "",
        "Forecasts of the 12 evaluation folds (33,600 rows). WAPE and bias in percent.",
        "",
        "The **noise floor** is the WAPE that a forecast equal to the true mean would still have because daily sales "
        "are random. It is estimated by simulation around the model's own forecast, with the noise settings of the data "
        "generator (Poisson counts and 8% log-normal variation). **Excess** is WAPE minus noise floor, the part that "
        "could in principle still be removed. The floor is an approximation, so excess values close to zero (or "
        "slightly below) mean 'at the limit'.",
        "",
        "## Overall",
        "",
        fmt(overall, "all"),
        "",
        "## By type of day",
        "",
        fmt(tables["segment"], "segment"),
        "",
        "## By store",
        "",
        fmt(tables["store"], "store"),
        "",
        "## By category",
        "",
        fmt(tables["category"], "category"),
        "",
        "## By product",
        "",
        fmt(tables["product"].sort_values("WAPE"), "product"),
        "",
        "## By size of the series",
        "",
        "Series are split into four equal groups by their average daily units in 2025.",
        "",
        fmt(tables["tier"], "tier"),
        "",
        "## By weekday",
        "",
        fmt(tables["weekday"], "weekday"),
        "",
        "## By discount",
        "",
        fmt(tables["discount"], "discount"),
        "",
        "## By days ahead",
        "",
        fmt(tables["horizon_week"], "horizon_week"),
        "",
        "## By month",
        "",
        fmt(by_month, "month"),
        "",
        "## Series with the largest excess over the noise floor",
        "",
        fmt(worst_series, "series"),
        "",
        "## Days where the total over all series is furthest off",
        "",
        to_markdown(worst_days.round({"actual": 0, "forecast": 0, "error %": 1}), 1),
        "",
        "## Check 1: beverages and unusual weather",
        "",
        "The model knows the season's average temperature but not the real temperature (not known 28 days ahead). "
        "If weather surprises drive the errors, the error of the beverage series should move with the difference "
        "between real and seasonal temperature, and the other categories should not.",
        "",
        "Correlation between the relative forecast error and the temperature difference:",
        "",
        to_markdown(temp_corr, 3),
        "",
        to_markdown(temp_bands, 1),
        "",
        "## Check 2: the two Eid periods of 2025",
        "",
        "Six days before to one day after each Eid, all series added up.",
        "",
        to_markdown(eid_table.round({"actual": 0, "forecast": 0}), 1),
        "",
        "## Forecasts added up",
        "",
        "Errors shrink when forecasts are added up over products, stores or days, because the random parts cancel.",
        "",
        to_markdown(agg, 1),
        "",
        "## Calibration",
        "",
        "Average forecast and average actual by forecast decile (1 = smallest forecasts).",
        "",
        to_markdown(cal, 1),
        "",
    ]
    (ROOT / "reports" / "error_analysis.md").write_text("\n".join(md))

    print(overall.round(2).to_string(index=False))
    print(tables["segment"].round(2).to_string(index=False))
    print(tables["tier"].round(2).to_string(index=False))
    print(agg.round(2).to_string(index=False))
    print("saved reports/error_analysis.md and charts 26-28")


if __name__ == "__main__":
    main()
