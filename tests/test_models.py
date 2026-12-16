import numpy as np
import pandas as pd
import pytest

from retail_forecast import ml_models, statistical_models
from retail_forecast.evaluation import make_folds, run_backtest
from retail_forecast.features import feature_columns
from conftest import make_panel

SMALL = dict(n_estimators=20, learning_rate=0.2)


def split(feats, origin="2023-08-02", days=28):
    origin = pd.Timestamp(origin)
    train = feats[feats["date"] <= origin]
    test = feats[(feats["date"] > origin) & (feats["date"] <= origin + pd.Timedelta(days=days))]
    return train, test


# ---------------------------------------------------------------- boosting


@pytest.mark.parametrize("kind,target", [("lightgbm", "ratio"), ("lightgbm", "raw"), ("lightgbm", "poisson"),
                                         ("xgboost", "ratio")])
def test_boosting_forecasts_have_the_right_shape(feats, kind, target):
    train, test = split(feats)
    params = SMALL if kind == "lightgbm" else dict(n_estimators=20, learning_rate=0.2, max_depth=4)
    pred = ml_models.make_forecaster(kind, target, params)(train, test)
    assert pred.shape == (len(test),)
    assert np.isfinite(pred).all() and (pred >= 0).all()


def test_ratio_forecast_is_on_the_scale_of_the_series(feats):
    train, test = split(feats)
    pred = ml_models.make_forecaster("lightgbm", "ratio", SMALL)(train, test)
    assert 0.7 < pred.mean() / test["roll_mean_28"].mean() < 1.5
    assert np.corrcoef(pred, test["units_sold"])[0, 1] > 0.9


def test_boosting_beats_a_flat_guess(feats):
    train, test = split(feats)
    pred = ml_models.make_forecaster("lightgbm", "ratio", dict(n_estimators=60, learning_rate=0.1))(train, test)
    model_error = np.abs(pred - test["units_sold"]).sum()
    flat_error = np.abs(test["roll_mean_28"] - test["units_sold"]).sum()
    assert model_error < flat_error


def test_forecaster_keeps_the_fitted_model(feats):
    train, test = split(feats)
    fc = ml_models.make_forecaster("lightgbm", "ratio", SMALL)
    fc(train, test)
    assert fc.model is not None and fc.columns == feature_columns()


def test_unknown_options_are_refused():
    with pytest.raises(ValueError):
        ml_models.make_forecaster("lightgbm", "log")
    with pytest.raises(ValueError):
        ml_models._build_model("catboost", "ratio", None)


def test_boosting_backtest_runs(feats):
    folds = make_folds("2023-09-30", n_folds=2, horizon=28)
    res = run_backtest(feats, ml_models.make_forecaster("lightgbm", "ratio", SMALL), folds, "lgbm")
    assert len(res) == 2 * 28 * 100 and res["forecast"].notna().all()


# -------------------------------------------------------------- statistical


def two_series(feats):
    keep = feats[(feats["store_id"] == "S01") & feats["product_id"].isin(["P001", "P006"])]
    return keep


@pytest.mark.parametrize("kind", ["ets", "sarima"])
def test_statistical_models_follow_the_weekly_pattern(kind):
    pattern = np.array([0.90, 0.85, 0.90, 1.00, 1.25, 1.20, 1.00])      # Monday first
    days = np.arange(200)
    values = np.round(100 * pattern[days % 7] * (1 + 0.0005 * days))
    train = make_panel(values)
    test = make_panel([0] * 14, start=str(train["date"].max().date() + pd.Timedelta(days=1)))

    pred = statistical_models.make_forecaster(kind, history_days=150)(train, test)
    assert pred.shape == (14,) and (pred > 0).all()
    assert np.corrcoef(pred, pattern[(days[-1] + 1 + np.arange(14)) % 7])[0, 1] > 0.95
    assert 90 < pred.mean() < 130


@pytest.mark.parametrize("kind", ["ets", "sarima"])
def test_statistical_models_on_generated_data(feats, kind):
    data = two_series(feats)
    train, test = split(data, days=14)
    pred = statistical_models.make_forecaster(kind, history_days=150)(train, test)
    assert pred.shape == (len(test),) and np.isfinite(pred).all() and (pred > 0).all()


def test_sarimax_uses_the_known_inputs(feats):
    data = two_series(feats)
    train, test = split(data, days=14)
    fc = statistical_models.make_forecaster("sarimax", history_days=150)
    pred = fc(train, test)
    assert pred.shape == (len(test),) and np.isfinite(pred).all() and (pred > 0).all()
    assert fc.fallbacks == []


def test_exog_columns(feats):
    x = statistical_models.make_exog(feats.head(500))
    assert list(x.columns) == statistical_models.EXOG_COLUMNS
    assert x["discount"].between(0, 0.3).all()
    assert set(x["pre_eid"].unique()) <= {0.0, 1.0}


def test_failed_fit_falls_back_to_the_recent_mean(feats, monkeypatch):
    def broken(y, horizon, **kwargs):
        raise RuntimeError("no convergence")

    monkeypatch.setitem(statistical_models.FITTERS, "ets", broken)
    data = two_series(feats)
    train, test = split(data, days=7)
    fc = statistical_models.make_forecaster("ets", history_days=100)
    pred = fc(train, test)
    assert len(fc.fallbacks) == 2
    expected = train[train["product_id"] == "P001"]["units_sold"].tail(28).mean()
    assert np.allclose(pred[test["product_id"].to_numpy() == "P001"], expected)
