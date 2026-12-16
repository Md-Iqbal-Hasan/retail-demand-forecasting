import numpy as np
import pandas as pd
import pytest

from retail_forecast import error_analysis as ea
from retail_forecast import explain
from retail_forecast import report_plots
from retail_forecast.evaluation import make_folds, run_backtest
from retail_forecast.features import feature_columns
from retail_forecast.ml_models import make_forecaster

SMALL = dict(n_estimators=20, learning_rate=0.2)


# ------------------------------------------------------------ explanations


def test_feature_groups_cover_every_feature_once():
    grouped = [c for cols in explain.GROUPS.values() for c in cols]
    assert sorted(grouped) == sorted(feature_columns())


def test_shap_values_add_up_to_the_prediction(feats):
    fold = make_folds("2023-09-30", n_folds=1, horizon=28)[0]
    out = explain.explain_fold(feats, fold, SMALL)
    assert len(out) == 2800

    shap_values, feature_values = explain.split_columns(out)
    assert list(shap_values.columns) == feature_columns()
    reconstructed = out["base_value"] + shap_values.sum(axis=1)
    assert np.allclose(reconstructed, out["pred_ratio"], atol=1e-8)


def test_importance_tables(feats):
    folds = make_folds("2023-09-30", n_folds=2, horizon=28)
    shap_df = pd.concat([explain.explain_fold(feats, f, SMALL) for f in folds], ignore_index=True)

    table = explain.importance_table(shap_df)
    assert table["shap_share"].sum() == pytest.approx(1.0)
    assert table["gain_share"].sum() == pytest.approx(1.0)
    assert table["shap_share"].is_monotonic_decreasing
    assert table["shap_rank"].min() == 1

    groups = explain.group_importance(shap_df)
    assert groups.sum() == pytest.approx(1.0) and set(groups.index) == set(explain.GROUPS)


# ---------------------------------------------------------- error analysis


def test_noise_floor_grows_with_size_but_shrinks_relatively():
    d = pd.DataFrame({"forecast": [10.0] * 2000 + [100.0] * 2000 + [400.0] * 2000})
    floor = ea.add_noise_floor(d)["floor_abs"].to_numpy()
    relative = [floor[i * 2000:(i + 1) * 2000].mean() / mu for i, mu in enumerate([10, 100, 400])]
    assert 9 < floor[2000:4000].mean() < 12            # about 0.8 * sqrt(100 + 8^2)
    assert relative[0] > relative[1] > relative[2]


def test_breakdown_shows_wape_floor_and_excess():
    d = pd.DataFrame({"actual": [100.0, 100.0, 50.0, 50.0], "forecast": [110.0, 90.0, 50.0, 60.0],
                      "g": ["a", "a", "b", "b"], "floor_abs": [5.0, 5.0, 2.0, 2.0]})
    t = ea.breakdown(d, "g").set_index("g")
    assert t.loc["a", "WAPE"] == pytest.approx(10.0)
    assert t.loc["a", "noise floor"] == pytest.approx(5.0)
    assert t.loc["a", "excess"] == pytest.approx(5.0)
    assert t.loc["b", "Bias"] == pytest.approx(10.0)


def test_errors_shrink_when_forecasts_are_added_up():
    rng = np.random.default_rng(0)
    dates = pd.date_range("2025-03-03", periods=28)
    rows = []
    for store in ["S01", "S02"]:
        for product in ["P001", "P002", "P003"]:
            actual = rng.integers(80, 120, 28).astype(float)
            rows.append(pd.DataFrame({"date": dates, "store_id": store, "product_id": product,
                                      "category": "Grocery", "actual": actual,
                                      "forecast": actual + rng.normal(0, 15, 28)}))
    d = pd.concat(rows, ignore_index=True)
    agg = ea.aggregation_levels(d).set_index("level")["WAPE"]
    assert agg["store + product + day (as forecast)"] > agg["store + day (all products)"] > agg["all series, per day"]
    assert agg["store + product + week"] < agg["store + product + day (as forecast)"]


def test_calibration_of_a_perfect_forecast():
    d = pd.DataFrame({"actual": np.arange(1.0, 101.0), "forecast": np.arange(1.0, 101.0)})
    cal = ea.calibration(d)
    assert len(cal) == 10 and np.allclose(cal["forecast"], cal["actual"])


def test_eid_event_bias():
    dates = pd.date_range("2025-03-25", "2025-04-01").append(pd.date_range("2025-06-01", "2025-06-08"))
    d = pd.DataFrame({"date": dates, "actual": 100.0, "forecast": np.where(dates.month == 6, 110.0, 90.0)})
    t = ea.eid_events(d).set_index("event")
    assert t.loc["Eid-ul-Fitr 2025-03-31", "bias %"] == pytest.approx(-10.0)
    assert t.loc["Eid-ul-Adha 2025-06-07", "bias %"] == pytest.approx(10.0)


def test_temperature_check_links_errors_to_weather():
    rng = np.random.default_rng(1)
    n = 4000
    anomaly = rng.normal(0, 1.8, n)
    d = pd.DataFrame({"category": ["Beverages"] * (n // 2) + ["Grocery"] * (n // 2), "forecast": 100.0})
    d["temp_climatology"] = 25.0
    d["temperature_c"] = 25.0 + anomaly
    d["actual"] = 100 * (1 + np.where(d["category"] == "Beverages", 0.03 * anomaly, 0)) + rng.normal(0, 3, n)
    corr, bands = ea.temperature_check(d)
    c = corr.set_index("group")["correlation"]
    assert c["Beverages"] > 0.5 and abs(c["Other categories"]) < 0.1
    assert bands.iloc[0, 1] < 0 < bands.iloc[-1, 1]


# ------------------------------------------------------------------ plots


def test_report_charts_can_be_drawn(tmp_path, sales, feats):
    folds = make_folds("2023-09-30", n_folds=2, horizon=28)
    res = run_backtest(feats, make_forecaster("lightgbm", "ratio", SMALL), folds, "LightGBM (tuned)")
    other = res.assign(model="Naive", forecast=res["forecast"] * 1.1)
    both = pd.concat([res, other], ignore_index=True)

    report_plots.plot_wape_by_fold(both, folds, tmp_path / "a.png")
    report_plots.plot_total_forecast(both, 1, ["LightGBM (tuned)", "Naive"], tmp_path / "b.png")

    overall = pd.DataFrame({"model": ["LightGBM (tuned)", "Naive"], "WAPE": [12.0, 26.0]})
    report_plots.plot_model_comparison(overall, {"LightGBM (tuned)": "Boosting (tuned)", "Naive": "Baseline"}, tmp_path / "c.png")

    fc = res.rename(columns={"forecast": "forecast"})[["date", "store_id", "product_id", "forecast"]]
    history = sales[sales["date"] <= "2023-09-02"]
    products = pd.DataFrame({"product_id": sorted(sales["product_id"].unique())})
    products["category"] = "Grocery"
    report_plots.plot_forecast(history, fc[fc["date"] > "2023-09-02"], products, None, tmp_path / "d.png")

    for name in "abcd":
        assert (tmp_path / f"{name}.png").stat().st_size > 1000
