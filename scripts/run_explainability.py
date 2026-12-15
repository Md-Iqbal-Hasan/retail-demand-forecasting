"""SHAP analysis of the tuned LightGBM model.

For each of the 12 evaluation folds the model is trained on the data before
the forecast origin and explained on that fold's test rows. Finished folds are
cached in data/processed/cache/ (shap_fold01.csv, ...).

Usage:
    python scripts/run_explainability.py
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

from retail_forecast.evaluation import make_folds  # noqa: E402
from retail_forecast.explain import (  # noqa: E402
    explain_fold,
    group_importance,
    importance_table,
    learned_effects,
    plot_importance_comparison,
    plot_learned_effects,
    plot_local_explanation,
    plot_shap_summary,
)
from retail_forecast.features import feature_columns  # noqa: E402
from retail_forecast.reporting import to_markdown  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="SHAP analysis of the tuned LightGBM model")
    parser.add_argument("--max-minutes", type=float, default=None)
    args = parser.parse_args()

    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    with open(ROOT / "configs" / "tuned_params.yaml") as f:
        params = yaml.safe_load(f)["lightgbm"]["params"]

    processed = ROOT / cfg["paths"]["processed_data"]
    df = pd.read_csv(processed / "features.csv", parse_dates=["date"])
    folds = make_folds(df["date"].max(), cfg["evaluation"]["n_folds"], cfg["forecast"]["horizon_days"])
    cache = processed / "cache"
    started = time.time()

    for fold in folds:
        path = cache / f"shap_fold{fold.number:02d}.csv"
        if path.exists():
            continue
        if args.max_minutes and (time.time() - started) / 60 > args.max_minutes:
            print("time limit reached, run the script again to continue")
            return
        explain_fold(df, fold, params).to_csv(path, index=False)
        print(f"fold {fold.number}/{len(folds)} explained")

    shap_df = pd.concat(
        [pd.read_csv(cache / f"shap_fold{f.number:02d}.csv", parse_dates=["date"]) for f in folds], ignore_index=True
    )
    products = pd.read_csv(ROOT / cfg["paths"]["raw_data"] / "products.csv")

    table = importance_table(shap_df)
    groups = group_importance(shap_df)
    effects = learned_effects(shap_df, products)

    # ---- charts
    fig_dir = ROOT / cfg["paths"]["figures"]
    plot_shap_summary(shap_df, fig_dir / "22_shap_summary.png")
    plot_importance_comparison(table, fig_dir / "23_shap_vs_gain.png")
    plot_learned_effects(effects, fig_dir / "24_learned_effects.png")

    # one single forecast explained: the largest predicted ratio in the Eid-ul-Fitr fold
    fold3 = shap_df[shap_df["fold"] == 3]
    row = fold3.loc[fold3["pred_ratio"].idxmax()]
    raw = df[(df["date"] == row["date"]) & (df["store_id"] == row["store_id"]) & (df["product_id"] == row["product_id"])].iloc[0]
    plot_local_explanation(row, raw[feature_columns()], fig_dir / "25_local_explanation.png")

    # ---- report
    tbl = table.head(15).reset_index().rename(columns={"index": "feature"})
    tbl = tbl.assign(
        **{"mean |SHAP|": tbl["mean_abs_shap"].round(3), "SHAP share %": (tbl["shap_share"] * 100).round(1),
           "gain share %": (tbl["gain_share"] * 100).round(1)}
    )[["feature", "mean |SHAP|", "SHAP share %", "gain share %", "shap_rank", "gain_rank"]]
    tbl = tbl.rename(columns={"shap_rank": "SHAP rank", "gain_rank": "gain rank"})

    grp = groups.mul(100).rename("share of total effect (%)").reset_index().rename(columns={"index": "group"})
    promo = effects["promo"].round(3).reset_index().rename(columns={"discount_pct": "discount (%)"})
    eid = effects["eid"].round(3).rename("effect").reset_index().rename(columns={"days_to_eid": "days to Eid"})
    wd = effects["weekday"].round(3).rename("effect").reset_index().rename(columns={"index": "weekday"})

    # check: does the model's average prediction follow the actual sales by discount level?
    chk = shap_df.merge(products[["product_id", "category"]], on="product_id")
    chk["discount (%)"] = chk["val__discount_pct"].astype(int)
    chk["actual"] = chk["units_sold"] / chk["roll_mean_28"]
    chk = chk.groupby(["category", "discount (%)"]).agg(actual=("actual", "mean"), predicted=("pred_ratio", "mean")).reset_index()
    chk = chk[chk["discount (%)"].isin([0, 15, 30])].round(2)

    md = [
        "# Explaining the forecasts (SHAP)",
        "",
        "Tuned LightGBM with the ratio target. For each of the 12 evaluation folds the model is trained on the data "
        "before the forecast origin and explained on the 2,800 rows it forecasts (33,600 rows in total).",
        "",
        "The model predicts the ratio of units sold to the recent 28-day level, so SHAP values are in ratio units: "
        "an effect of +0.20 raises the forecast by 20% of the usual level. SHAP values add up exactly to the "
        "prediction (checked), and they describe what the model uses, not what causes sales.",
        "",
        "## Features by mean absolute SHAP value",
        "",
        to_markdown(tbl, 3),
        "",
        "## Feature groups",
        "",
        to_markdown(grp, 1),
        "",
        "## Learned effects",
        "",
        "Sum of the SHAP values of a feature group, averaged over the rows.",
        "",
        "Promotion (price and promotion features) by discount and category:",
        "",
        to_markdown(promo, 3),
        "",
        "Check against the data: average units sold divided by the recent level (actual) and the model's "
        "prediction for the same rows, by discount and category.",
        "",
        to_markdown(chk, 2),
        "",
        "Holiday and Eid features by days to Eid:",
        "",
        to_markdown(eid, 3),
        "",
        "Calendar features by weekday:",
        "",
        to_markdown(wd, 3),
        "",
    ]
    (ROOT / "reports" / "explainability.md").write_text("\n".join(md))

    print(tbl.head(10).to_string(index=False))
    print(grp.round(1).to_string(index=False))
    print("saved reports/explainability.md and charts 22-25")


if __name__ == "__main__":
    main()
