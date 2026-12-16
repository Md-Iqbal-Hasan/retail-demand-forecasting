import numpy as np
import pandas as pd
import pytest

from retail_forecast import baselines
from retail_forecast.evaluation import add_segments, make_folds, run_backtest
from conftest import make_panel


def week_panel(weeks=8):
    """Eight weeks starting on a Monday, value = 10 * week + weekday (Monday = 0)."""
    values = [10 * (i // 7) + i % 7 for i in range(7 * weeks)]
    return make_panel(values)


def test_folds_are_back_to_back_and_end_at_the_last_date():
    folds = make_folds("2025-12-31", n_folds=12, horizon=28)
    assert len(folds) == 12
    assert folds[-1].test_end == pd.Timestamp("2025-12-31")
    for f in folds:
        assert (f.test_end - f.test_start).days == 27
        assert f.origin == f.test_start - pd.Timedelta(days=1)
    for a, b in zip(folds, folds[1:]):
        assert b.test_start == a.test_end + pd.Timedelta(days=1)


def test_backtest_gives_forecasters_only_the_past(sales):
    folds = make_folds("2023-09-30", n_folds=3, horizon=28)
    seen = []

    def spy(train, test):
        seen.append((train["date"].max(), test["date"].min(), test["date"].max()))
        assert train["date"].max() < test["date"].min()
        return np.zeros(len(test))

    res = run_backtest(sales, spy, folds, "spy")
    for fold, (train_end, test_start, test_end) in zip(folds, seen):
        assert train_end == fold.origin and test_start == fold.test_start and test_end == fold.test_end
    assert len(res) == 3 * 28 * 100
    assert set(res["horizon_day"]) == set(range(1, 29))
    assert list(res["fold"].unique()) == [1, 2, 3]


def test_backtest_rejects_wrong_number_of_forecasts(sales):
    folds = make_folds("2023-09-30", n_folds=1, horizon=28)
    with pytest.raises(ValueError):
        run_backtest(sales, lambda train, test: np.zeros(3), folds, "bad")


def split(panel, test_days):
    return panel.iloc[:-test_days], panel.iloc[-test_days:]


def test_naive_repeats_the_last_day():
    train = week_panel()
    test = make_panel([0] * 14, start="2023-02-27")        # the 14 days after the data
    assert (baselines.naive(train, test) == 76).all()       # week 7, Sunday


def test_seasonal_naive_repeats_the_last_week():
    train = week_panel()
    test = make_panel([0] * 14, start="2023-02-27")
    pred = baselines.seasonal_naive(train, test)
    assert pred[0] == 70 and pred[1] == 71 and pred[6] == 76      # Monday, Tuesday, Sunday of week 7
    assert np.array_equal(pred[:7], pred[7:])                      # the second week repeats the first


def test_weekday_average_uses_the_last_four_same_weekdays():
    train = week_panel()
    test = make_panel([0] * 7, start="2023-02-27")
    pred = baselines.weekday_average(train, test)
    assert pred[0] == pytest.approx((70 + 60 + 50 + 40) / 4)       # Mondays of weeks 7, 6, 5, 4
    assert pred[6] == pytest.approx((76 + 66 + 56 + 46) / 4)


def test_moving_average_uses_the_last_28_days():
    train = week_panel()
    test = make_panel([0] * 3, start="2023-02-27")
    expected = train["units_sold"].tail(28).mean()
    assert np.allclose(baselines.moving_average(train, test), expected)


def test_seasonal_naive_year_looks_364_days_back():
    train = make_panel(list(range(400)))
    test = make_panel([0] * 3, start=str(train["date"].max().date() + pd.Timedelta(days=1)))
    pred = baselines.seasonal_naive_year(train, test)
    assert list(pred) == [400 - 364, 401 - 364, 402 - 364]


def test_baselines_need_test_rows_after_the_data():
    train = week_panel()
    inside = train.tail(3)
    for fn in baselines.BASELINES.values():
        with pytest.raises(ValueError):
            fn(train, inside)


def test_all_baselines_run_in_a_backtest(sales):
    folds = make_folds("2023-09-30", n_folds=2, horizon=28)
    for name, fn in baselines.BASELINES.items():
        if "1 year" in name:
            continue            # needs a year of history
        res = run_backtest(sales, fn, folds, name)
        assert len(res) == 2 * 28 * 100
        assert res["forecast"].notna().all() and (res["forecast"] >= 0).all()


def test_segments(sales, feats):
    folds = make_folds("2023-09-30", n_folds=8, horizon=28)
    res = run_backtest(sales, baselines.naive, folds, "naive")
    seg = add_segments(res, sales)
    assert set(seg["segment"]) <= {"Normal", "Promotion", "Eid period"}
    assert (seg.loc[seg["date"] == "2023-04-22", "segment"] == "Eid period").all()
