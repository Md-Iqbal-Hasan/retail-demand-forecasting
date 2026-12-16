import numpy as np
import pandas as pd
import pytest

from retail_forecast.features import (
    SERIES,
    add_demand_features,
    build_features,
    feature_columns,
    public_holiday_flag,
)


def row(feats, date, store="S01", product="P001"):
    d = feats[(feats["date"] == date) & (feats["store_id"] == store) & (feats["product_id"] == product)]
    assert len(d) == 1
    return d.iloc[0]


def test_one_row_per_series_and_day(feats, sales):
    assert len(feats) == len(sales)
    assert not feats.duplicated(["date"] + SERIES).any()


def test_feature_columns_are_unique_and_present(feats):
    cols = feature_columns()
    assert len(cols) == len(set(cols)) == 42
    assert set(cols) <= set(feats.columns)


def test_calendar_features(feats):
    r = row(feats, "2023-03-03")           # a Friday
    assert r["dayofweek"] == 4 and r["is_weekend"] == 1
    assert r["day_of_month"] == 3 and r["month"] == 3 and r["quarter"] == 1
    assert row(feats, "2023-03-06")["is_weekend"] == 0   # Monday
    assert row(feats, "2023-03-31")["is_month_end"] == 1


def test_eid_features_around_eid_ul_fitr_2023(feats):
    eid = row(feats, "2023-04-22")
    assert eid["days_to_next_eid"] == 0 and eid["days_since_last_eid"] == 0
    assert eid["is_eid_period"] == 1 and eid["in_pre_eid_window"] == 0

    after = row(feats, "2023-04-23")
    assert after["is_eid_period"] == 1 and after["days_since_last_eid"] == 1
    assert row(feats, "2023-04-24")["is_eid_period"] == 0

    assert row(feats, "2023-04-21")["days_to_next_eid"] == 1
    assert row(feats, "2023-04-16")["in_pre_eid_window"] == 1      # six days before
    assert row(feats, "2023-04-15")["in_pre_eid_window"] == 0      # seven days before


def test_next_eid_type(feats):
    assert row(feats, "2023-04-10")["next_eid_is_fitr"] == 1
    assert row(feats, "2023-05-10")["next_eid_is_fitr"] == 0       # Eid-ul-Adha comes next


def test_holiday_distances_are_capped(feats):
    r = row(feats, "2023-09-15")
    assert r["days_to_next_eid"] == 60 and r["days_since_last_eid"] == 60
    assert feats["days_to_next_holiday"].max() <= 30
    assert feats["days_since_last_holiday"].max() <= 30


def test_public_holiday_flag_for_future_dates():
    dates = pd.DatetimeIndex(["2026-02-21", "2026-03-21", "2026-03-22", "2026-03-23", "2026-05-28", "2026-06-10"])
    assert list(public_holiday_flag(dates)) == [1, 1, 1, 0, 1, 0]


def test_holiday_flag_matches_the_data(feats, sales):
    flag = public_holiday_flag(pd.DatetimeIndex(sales["date"].unique()))
    from_data = sales.groupby("date")["is_holiday"].first().to_numpy()
    assert (flag == from_data).all()


def test_lags_point_to_the_right_day(feats, sales):
    s = sales.set_index(["store_id", "product_id", "date"])["units_sold"]
    sample = feats.dropna(subset=["lag_56"]).sample(300, random_state=0)
    for lag in (28, 35, 56):
        expected = [s.loc[(r.store_id, r.product_id, r.date - pd.Timedelta(days=lag))] for r in sample.itertuples()]
        assert np.array_equal(sample[f"lag_{lag}"].to_numpy(), np.array(expected))


def test_rolling_mean_is_shifted_by_the_horizon(feats, sales):
    r = feats.dropna(subset=["roll_mean_7"]).iloc[5000]
    s = sales[(sales["store_id"] == r["store_id"]) & (sales["product_id"] == r["product_id"])].set_index("date")["units_sold"]
    end = r["date"] - pd.Timedelta(days=28)
    expected = s[end - pd.Timedelta(days=6): end].mean()
    assert r["roll_mean_7"] == pytest.approx(expected)


def test_warm_up_rows_are_empty_and_later_rows_complete(feats):
    first_day = feats["date"].min()
    early = feats[feats["date"] < first_day + pd.Timedelta(days=83)]
    late = feats[feats["date"] >= first_day + pd.Timedelta(days=83)]
    assert early["roll_mean_56"].isna().all()
    assert not late[feature_columns()].isna().any().any()


def test_features_never_use_sales_less_than_28_days_old(sales, stores, products, feats):
    """Change all sales from a cut-off date on: features of the next 28 days must not move."""
    cut = pd.Timestamp("2023-06-01")
    changed = sales.copy()
    later = changed["date"] >= cut
    changed.loc[later, "units_sold"] = changed.loc[later, "units_sold"] * 3 + 7
    other = build_features(changed, stores, products)

    history_cols = [c for c in feats.columns if c.startswith(("lag_", "roll_", "same_weekday", "trend_ratio"))]
    safe = feats["date"] < cut + pd.Timedelta(days=28)
    a = feats.loc[safe, history_cols].fillna(-1).to_numpy()
    b = other.loc[safe, history_cols].fillna(-1).to_numpy()
    assert np.array_equal(a, b)

    after = ~safe
    assert not np.array_equal(feats.loc[after, history_cols].fillna(-1).to_numpy(),
                              other.loc[after, history_cols].fillna(-1).to_numpy())


def test_lags_shorter_than_the_horizon_are_refused(sales):
    with pytest.raises(ValueError):
        add_demand_features(sales, horizon=28, lags=(7, 28))


def test_gaps_in_the_data_are_refused(sales):
    with pytest.raises(ValueError):
        add_demand_features(sales.drop(index=1000), horizon=28)


def test_price_and_promotion_features(feats):
    promo = feats["promo_flag"] == 1
    assert (feats.loc[promo, "days_since_promo"] == 0).all()
    assert (feats.loc[~promo, "days_since_promo"] > 0).all()
    assert (feats.loc[promo, "promo_run_day"] >= 1).all()
    assert (feats.loc[~promo, "promo_run_day"] == 0).all()
    assert feats["days_since_promo"].max() <= 30

    expected = feats["unit_price"] / (1 - feats["discount_pct"] / 100)
    assert np.allclose(feats["regular_price"], expected, atol=0.01)


def test_promo_run_day_counts_up_inside_a_promotion(feats):
    s = feats[(feats["store_id"] == "S01") & (feats["product_id"] == "P006")].sort_values("date")
    run = s["promo_run_day"].to_numpy()
    for i in range(1, len(run)):
        if run[i] > 0:
            assert run[i] in (1, run[i - 1] + 1)


def test_climatology_is_a_seasonal_average(feats):
    assert not feats["temp_climatology"].isna().any()
    assert 10 < feats["temp_climatology"].min() and feats["temp_climatology"].max() < 40
