import pandas as pd

from retail_forecast.data_generation import STORES, PRODUCTS, build_calendar, generate_sales

COLUMNS = ["date", "store_id", "product_id", "units_sold", "unit_price", "promo_flag",
           "discount_pct", "is_holiday", "temperature_c"]


def test_shape_and_columns(sales):
    days = (pd.Timestamp("2023-09-30") - pd.Timestamp("2023-01-01")).days + 1
    assert len(sales) == days * len(STORES) * len(PRODUCTS)
    assert list(sales.columns) == COLUMNS


def test_same_seed_gives_same_data(sales):
    again = generate_sales("2023-01-01", "2023-09-30", seed=1, add_data_issues=False)
    pd.testing.assert_frame_equal(sales, again)


def test_different_seed_gives_different_data(sales):
    other = generate_sales("2023-01-01", "2023-09-30", seed=2, add_data_issues=False)
    assert not sales["units_sold"].equals(other["units_sold"])


def test_data_without_issues_is_clean(sales):
    assert not sales.isna().any().any()
    assert not sales.duplicated().any()
    assert (sales["units_sold"] >= 0).all()
    assert (sales["unit_price"] > 0).all()


def test_issues_are_added_on_request(sales_with_issues):
    s = sales_with_issues
    assert s.duplicated().sum() > 0
    assert s["units_sold"].isna().sum() > 0
    assert s["temperature_c"].isna().sum() > 0


def test_promo_flag_matches_discount(sales):
    assert ((sales["discount_pct"] > 0).astype(int) == sales["promo_flag"]).all()
    assert set(sales["discount_pct"].unique()) <= {0, 10, 15, 20, 25, 30}


def test_holiday_flags(sales):
    flagged = set(sales.loc[sales["is_holiday"] == 1, "date"].dt.strftime("%Y-%m-%d"))
    # fixed holidays, Eid-ul-Fitr (22 April) and the day after, Eid-ul-Adha (29 June) and the day after
    for day in ["2023-02-21", "2023-03-26", "2023-04-14", "2023-04-22", "2023-04-23", "2023-06-29", "2023-06-30"]:
        assert day in flagged
    assert "2023-04-24" not in flagged
    assert "2023-03-01" not in flagged


def test_calendar_effects():
    cal = build_calendar("2023-04-01", "2023-05-01").set_index("date")
    assert cal.loc["2023-04-22", "holiday_effect"] < 1          # Eid day: low demand
    assert cal.loc["2023-04-18", "holiday_effect"] > 1.3        # shopping peak before Eid
    assert cal.loc["2023-04-10", "holiday_effect"] == 1.0       # normal day


def test_friday_and_saturday_sell_more(sales):
    mean = sales.groupby(sales["date"].dt.dayofweek)["units_sold"].mean()
    assert mean[[4, 5]].min() > mean[[0, 1, 2]].max()


def test_demand_rises_before_eid_and_drops_on_eid(sales):
    daily = sales.groupby("date")["units_sold"].sum()
    normal = daily["2023-04-01":"2023-04-10"].mean()
    before = daily["2023-04-16":"2023-04-21"].mean()
    eid = daily["2023-04-22":"2023-04-23"].mean()
    assert before > 1.15 * normal
    assert eid < 0.8 * normal


def test_promotion_raises_sales(sales):
    d = sales.merge(sales.groupby(["store_id", "product_id"])["units_sold"].mean().rename("mean"),
                    on=["store_id", "product_id"])
    d["ratio"] = d["units_sold"] / d["mean"]
    assert d.loc[d["discount_pct"] == 30, "ratio"].mean() > d.loc[d["discount_pct"] == 0, "ratio"].mean() * 1.2
