import json

import numpy as np
import pandas as pd
import pytest

from retail_forecast import pipeline
from retail_forecast.features import build_features, feature_columns

FEATURE_CFG = {"lags": [28, 35, 42, 49, 56], "rolling_windows": [7, 14, 28, 56],
               "holiday_cap_days": 30, "eid_cap_days": 60, "promo_cap_days": 30}
SMALL = dict(n_estimators=20, learning_rate=0.2)
ORIGIN = pd.Timestamp("2023-08-02")


@pytest.fixture(scope="module")
def history(sales):
    return sales[sales["date"] <= ORIGIN]


@pytest.fixture(scope="module")
def future(history):
    return pipeline.make_future_frame(history, ORIGIN, 28)


def test_future_frame_covers_every_series_and_day(future):
    assert len(future) == 100 * 28
    assert future["date"].min() == ORIGIN + pd.Timedelta(days=1)
    assert future["date"].max() == ORIGIN + pd.Timedelta(days=28)
    assert not future.duplicated(["date", "store_id", "product_id"]).any()


def test_future_frame_without_plan_has_no_promotions(future, history):
    assert (future["discount_pct"] == 0).all() and (future["promo_flag"] == 0).all()
    assert future["units_sold"].isna().all() and future["temperature_c"].isna().all()

    last = history[history["date"] == ORIGIN].set_index(["store_id", "product_id"])
    regular = (last["unit_price"] / (1 - last["discount_pct"] / 100)).round(2)
    f = future.set_index(["store_id", "product_id"])
    assert np.allclose(f["unit_price"], regular.loc[f.index], atol=0.01)


def test_future_frame_marks_holidays(sales):
    origin = pd.Timestamp("2023-04-10")
    f = pipeline.make_future_frame(sales[sales["date"] <= origin], origin, 28)
    flagged = set(f.loc[f["is_holiday"] == 1, "date"].dt.strftime("%m-%d"))
    assert flagged == {"04-14", "04-22", "04-23", "05-01"}      # Boishakh, Eid and the day after, Labour day


def test_promotion_plan_is_applied(history, future):
    plan = pd.DataFrame({
        "date": ["2023-08-10", "2023-08-11"],            # as text, like in a CSV file
        "store_id": "S01", "product_id": "P006", "discount_pct": [20, 30],
    })
    f = pipeline.make_future_frame(history, ORIGIN, 28, plan)
    changed = f[f["discount_pct"] > 0]
    assert len(changed) == 2 and (changed["promo_flag"] == 1).all()
    row = f[(f["store_id"] == "S01") & (f["product_id"] == "P006") & (f["date"] == "2023-08-11")].iloc[0]
    base = future[(future["store_id"] == "S01") & (future["product_id"] == "P006") & (future["date"] == "2023-08-11")].iloc[0]
    assert row["unit_price"] == pytest.approx(base["unit_price"] * 0.7, abs=0.01)
    rest = f[f["discount_pct"] == 0].sort_values(["date", "store_id", "product_id"]).reset_index(drop=True)
    assert len(rest) == 2800 - 2


def test_plan_price_overrides_the_computed_price(history):
    plan = pd.DataFrame({"date": ["2023-08-10"], "store_id": "S01", "product_id": "P006",
                         "discount_pct": [10], "unit_price": [33.33]})
    f = pipeline.make_future_frame(history, ORIGIN, 28, plan)
    row = f[(f["store_id"] == "S01") & (f["product_id"] == "P006") & (f["date"] == "2023-08-10")].iloc[0]
    assert row["unit_price"] == 33.33


def test_origin_needs_sales(history):
    with pytest.raises(ValueError):
        pipeline.make_future_frame(history, pd.Timestamp("2023-12-01"), 28)


def test_features_of_the_forecast_window_equal_the_real_features(sales, history, stores, products, future):
    """With the real plan as input, the future frame must give exactly the features of the real data."""
    window = sales[(sales["date"] > ORIGIN) & (sales["date"] <= ORIGIN + pd.Timedelta(days=28))]
    plan = window[["date", "store_id", "product_id", "discount_pct", "unit_price"]]
    fut = pipeline.make_future_frame(history, ORIGIN, 28, plan)
    built = pipeline.build_all_features(history, fut, stores, products, FEATURE_CFG, 28)
    built = built[built["date"] > ORIGIN].reset_index(drop=True)

    real = build_features(sales, stores, products, climatology_fit=history)
    real = real[(real["date"] > ORIGIN) & (real["date"] <= ORIGIN + pd.Timedelta(days=28))].reset_index(drop=True)

    for col in feature_columns():
        if not pd.api.types.is_numeric_dtype(real[col]):
            assert (built[col] == real[col]).all(), col
        else:
            assert np.allclose(built[col].astype(float), real[col].astype(float), atol=0.011), col


def test_train_save_load_predict(tmp_path, history, future, stores, products):
    feats = pipeline.build_all_features(history, future, stores, products, FEATURE_CFG, 28)
    hist, fut = feats[feats["date"] <= ORIGIN], feats[feats["date"] > ORIGIN].reset_index(drop=True)

    bundle = pipeline.train_boosting(hist, "lightgbm", SMALL)
    assert bundle["origin"] == "2023-08-02" and bundle["training_rows"] > 10000
    path = pipeline.save_bundle(bundle, tmp_path)
    assert path.name == "lightgbm.joblib"

    loaded = pipeline.load_bundle("lightgbm", tmp_path)
    pred = pipeline.predict_boosting(loaded, fut)
    assert pred.shape == (2800,) and np.isfinite(pred).all() and (pred >= 0).all()
    assert np.allclose(pred, pipeline.predict_boosting(bundle, fut))

    pipeline.write_metadata([bundle], tmp_path, 28)
    meta = json.loads((tmp_path / "metadata.json").read_text())
    assert meta["origin"] == "2023-08-02" and meta["horizon_days"] == 28
    assert len(meta["features"]) == 42


def test_prediction_does_not_depend_on_which_series_are_included(history, future, stores, products):
    feats = pipeline.build_all_features(history, future, stores, products, FEATURE_CFG, 28)
    hist, fut = feats[feats["date"] <= ORIGIN], feats[feats["date"] > ORIGIN].reset_index(drop=True)
    bundle = pipeline.train_boosting(hist, "lightgbm", SMALL)

    full = pipeline.predict_boosting(bundle, fut)
    one = (fut["store_id"] == "S03") & (fut["product_id"] == "P010")
    part = pipeline.predict_boosting(bundle, fut[one])
    assert np.allclose(full[one.to_numpy()], part)


def test_rows_without_history_are_refused(history, future, stores, products):
    feats = pipeline.build_all_features(history, future, stores, products, FEATURE_CFG, 28)
    hist, fut = feats[feats["date"] <= ORIGIN], feats[feats["date"] > ORIGIN].reset_index(drop=True)
    bundle = pipeline.train_boosting(hist, "lightgbm", SMALL)
    broken = fut.copy()
    broken.loc[0, "roll_mean_28"] = np.nan
    with pytest.raises(ValueError):
        pipeline.predict_boosting(bundle, broken)


def test_missing_model_file_gives_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        pipeline.load_bundle("lightgbm", tmp_path)
