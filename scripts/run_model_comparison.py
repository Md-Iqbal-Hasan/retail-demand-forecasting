"""Evaluate the tuned models and compare every model.

1. Backtests the tuned LightGBM and XGBoost (settings from
   configs/tuned_params.yaml) on the 12 evaluation folds.
2. Adds a simple ensemble (mean of tuned LightGBM, tuned XGBoost, SARIMAX).
3. Writes reports/model_comparison.md and the comparison charts.

It reads the cached folds of the other models from data/processed/cache/
(created by run_statistical_models.py and run_ml_models.py).

Usage:
    python scripts/run_model_comparison.py
    python scripts/run_model_comparison.py --max-minutes 3
"""

import argparse
import sys
import time
import warnings
from pathlib import Path

import matplotlib
import numpy as np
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
from retail_forecast.report_plots import plot_model_comparison, plot_wape_by_fold  # noqa: E402
from retail_forecast.reporting import to_markdown  # noqa: E402

TUNED = {
    "lgbm_tuned": ("lightgbm", "LightGBM (tuned)"),
    "xgb_tuned": ("xgboost", "XGBoost (tuned)"),
}
CACHED = {
    "ets": ("ETS (Holt-Winters)", "Statistical"),
    "sarima": ("SARIMA", "Statistical"),
    "sarimax": ("SARIMAX (promo + Eid)", "Statistical"),
    "lgbm_ratio": ("LightGBM (ratio target)", "Boosting (default)"),
    "lgbm_poisson": ("LightGBM (Poisson)", "Boosting (default)"),
    "lgbm_raw": ("LightGBM (raw target)", "Boosting (default)"),
    "xgb_ratio": ("XGBoost (ratio target)", "Boosting (default)"),
}
ENSEMBLE = "Ensemble (LightGBM + XGBoost + SARIMAX)"
KEYS = ["date", "store_id", "product_id"]


def bootstrap_difference(results, model_a, model_b, n_boot=2000, seed=0):
    """WAPE(a) - WAPE(b) in points, with a 95% interval from resampling the 100 series."""
    def per_series(model):
        d = results[results["model"] == model].copy()
        d["abs"] = (d["forecast"] - d["actual"]).abs()
        return d.groupby(["store_id", "product_id"])[["abs", "actual"]].sum()

    a, b = per_series(model_a), per_series(model_b)
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    wa = a["abs"].to_numpy()[idx].sum(1) / a["actual"].to_numpy()[idx].sum(1)
    wb = b["abs"].to_numpy()[idx].sum(1) / b["actual"].to_numpy()[idx].sum(1)
    diff = (wa - wb) * 100
    point = (a["abs"].sum() / a["actual"].sum() - b["abs"].sum() / b["actual"].sum()) * 100
    return point, np.percentile(diff, 2.5), np.percentile(diff, 97.5)


def main():
    parser = argparse.ArgumentParser(description="Evaluate tuned models and compare all models")
    parser.add_argument("--max-minutes", type=float, default=None)
    args = parser.parse_args()

    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / "configs" / "tuned_params.yaml") as f:
        tuned = yaml.safe_load(f)

    processed = ROOT / cfg["paths"]["processed_data"]
    df = pd.read_csv(processed / "features.csv", parse_dates=["date"])
    folds = make_folds(df["date"].max(), cfg["evaluation"]["n_folds"], cfg["forecast"]["horizon_days"])
    cache = processed / "cache"
    started = time.time()

    for key, (lib, name) in TUNED.items():
        forecaster = make_forecaster(lib, tuned[lib]["target"], tuned[lib]["params"])
        for fold in folds:
            path = cache / f"{key}_fold{fold.number:02d}.csv"
            if path.exists():
                continue
            if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
                print("time limit reached, run the script again to continue")
                return
            t = time.time()
            run_backtest(df, forecaster, [fold], name).to_csv(path, index=False)
            print(f"{key} fold {fold.number}/{len(folds)} done in {time.time() - t:.0f}s")

    # ---- put all results together
    family = {name: "Baseline" for name in BASELINES}
    parts = [pd.concat([run_backtest(df, fn, folds, name) for name, fn in BASELINES.items()], ignore_index=True)]
    for key, (name, fam) in CACHED.items():
        files = [cache / f"{key}_fold{f.number:02d}.csv" for f in folds]
        parts.append(pd.concat([pd.read_csv(p, parse_dates=["date"]) for p in files], ignore_index=True))
        family[name] = fam
    for key, (lib, name) in TUNED.items():
        files = [cache / f"{key}_fold{f.number:02d}.csv" for f in folds]
        parts.append(pd.concat([pd.read_csv(p, parse_dates=["date"]) for p in files], ignore_index=True))
        family[name] = "Boosting (tuned)"
    results = pd.concat(parts, ignore_index=True).drop(columns="fallback", errors="ignore")

    # ---- ensemble: simple mean of three forecasts
    members = ["LightGBM (tuned)", "XGBoost (tuned)", "SARIMAX (promo + Eid)"]
    wide = results[results["model"].isin(members)].pivot_table(
        index=KEYS + ["fold", "horizon_day", "actual"], columns="model", values="forecast").reset_index()
    ens = wide[KEYS + ["fold", "horizon_day", "actual"]].copy()
    ens["forecast"] = wide[members].mean(axis=1)
    ens["model"] = ENSEMBLE
    family[ENSEMBLE] = "Ensemble"
    results = pd.concat([results, ens], ignore_index=True)

    overall = metrics_table(results, by="model").sort_values("WAPE").reset_index(drop=True)
    reports = ROOT / "reports"
    overall.to_csv(reports / "model_comparison.csv", index=False)

    seg = add_segments(results, df)
    products = pd.read_csv(ROOT / cfg["paths"]["raw_data"] / "products.csv")[["product_id", "category"]]
    seg = seg.merge(products, on="product_id")
    top = overall["model"].head(8).tolist()
    by_segment = metrics_table(seg[seg["model"].isin(top)], by=["model", "segment"]).pivot(
        index="model", columns="segment", values="WAPE").loc[top, ["Normal", "Promotion", "Eid period"]].reset_index()
    by_category = metrics_table(seg[seg["model"].isin(top)], by=["model", "category"]).pivot(
        index="model", columns="category", values="WAPE").loc[top].reset_index()

    # ---- tuned against default (same model type)
    fold_wape = metrics_table(results, by=["model", "fold"]).pivot(index="fold", columns="model", values="WAPE")
    pairs = [
        ("LightGBM (tuned)", "LightGBM (ratio target)"),
        ("XGBoost (tuned)", "XGBoost (ratio target)"),
        ("LightGBM (tuned)", "SARIMAX (promo + Eid)"),
        (ENSEMBLE, "LightGBM (tuned)"),
        (ENSEMBLE, "SARIMAX (promo + Eid)"),
    ]
    pair_rows = []
    for a, b in pairs:
        point, lo, hi = bootstrap_difference(results, a, b)
        wins = int((fold_wape[a] < fold_wape[b]).sum())
        pair_rows.append([f"{a} vs {b}", f"{point:+.2f}", f"{lo:+.2f} to {hi:+.2f}", f"{wins} of {len(folds)}"])
    pair_table = pd.DataFrame(pair_rows, columns=["comparison (first minus second)", "WAPE difference (points)", "95% interval", "folds won by first"])

    param_rows = []
    for lib in ("lightgbm", "xgboost"):
        for k, v in tuned[lib]["params"].items():
            param_rows.append([lib, k, f"{v:g}" if isinstance(v, float) else str(v)])
    param_table = pd.DataFrame(param_rows, columns=["model", "parameter", "tuned value"])
    tune_table = pd.DataFrame(
        [[lib, tuned[lib]["trials_finished"], tuned[lib]["default_wape_pct_on_tuning_folds"], tuned[lib]["tuning_wape_pct"]]
         for lib in ("lightgbm", "xgboost")],
        columns=["model", "trials", "default WAPE on tuning folds", "best WAPE on tuning folds"],
    )

    md = [
        "# Model comparison",
        "",
        f"All models on the same {len(folds)} rolling-origin folds ({folds[0].test_start.date()} to "
        f"{folds[-1].test_end.date()}), 28 days ahead, 100 series. WAPE, MAPE and bias in percent.",
        "",
        "## Overall",
        "",
        to_markdown(overall.drop(columns="rows"), 2),
        "",
        "## Tuning",
        "",
        "Settings were searched with Optuna (TPE sampler, median pruning) on four folds before the evaluation period "
        "(2024-03-28 to 2025-01-29, including both Eid periods of 2024). The evaluation folds were not used for the search. "
        "The first trial of each search is the default setting.",
        "",
        to_markdown(tune_table, 3),
        "",
        to_markdown(param_table),
        "",
        "## Is the difference real?",
        "",
        "Differences in WAPE between two models, with a 95% interval from resampling the 100 series 2,000 times "
        "(negative means the first model has the lower error), and the number of the 12 folds where the first model is better.",
        "",
        to_markdown(pair_table),
        "",
        "## Best models by type of day (WAPE %)",
        "",
        to_markdown(by_segment),
        "",
        "## Best models by category (WAPE %)",
        "",
        to_markdown(by_category),
        "",
        "## WAPE (%) per fold",
        "",
        to_markdown(fold_wape[["Weekday average (4 weeks)", "SARIMAX (promo + Eid)", "LightGBM (tuned)", "XGBoost (tuned)", ENSEMBLE]].reset_index()),
        "",
    ]
    (reports / "model_comparison.md").write_text("\n".join(md))

    fig_dir = ROOT / cfg["paths"]["figures"]
    plot_model_comparison(overall, family, fig_dir / "20_model_comparison.png")
    keep = ["Weekday average (4 weeks)", "SARIMAX (promo + Eid)", "LightGBM (tuned)", ENSEMBLE]
    plot_wape_by_fold(results[results["model"].isin(keep)], folds, fig_dir / "21_top_models_by_fold.png")

    print(overall.round(2).to_string(index=False))
    print(pair_table.to_string(index=False))


if __name__ == "__main__":
    main()
