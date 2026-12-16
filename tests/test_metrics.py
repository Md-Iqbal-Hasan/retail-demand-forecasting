import numpy as np
import pandas as pd
import pytest

from retail_forecast import metrics
from retail_forecast.reporting import to_markdown

ACTUAL = np.array([100.0, 50.0, 10.0])
FORECAST = np.array([110.0, 40.0, 10.0])


def test_wape():
    # (10 + 10 + 0) / 160
    assert metrics.wape(ACTUAL, FORECAST) == pytest.approx(20 / 160)


def test_mape():
    assert metrics.mape(ACTUAL, FORECAST) == pytest.approx((0.1 + 0.2 + 0.0) / 3)


def test_mape_skips_zero_actuals():
    assert metrics.mape([0, 10], [5, 12]) == pytest.approx(0.2)


def test_mae_and_rmse():
    assert metrics.mae(ACTUAL, FORECAST) == pytest.approx(20 / 3)
    assert metrics.rmse(ACTUAL, FORECAST) == pytest.approx(np.sqrt(200 / 3))


def test_bias_sign():
    assert metrics.bias(ACTUAL, FORECAST) == pytest.approx(0.0)
    assert metrics.bias([100, 100], [120, 110]) == pytest.approx(0.15)     # too high
    assert metrics.bias([100, 100], [80, 90]) == pytest.approx(-0.15)      # too low


def test_perfect_forecast():
    assert metrics.wape(ACTUAL, ACTUAL) == 0
    assert metrics.rmse(ACTUAL, ACTUAL) == 0


def test_metrics_table_overall_and_by_group():
    df = pd.DataFrame({"actual": [100.0, 100.0, 50.0, 50.0], "forecast": [110.0, 90.0, 50.0, 60.0],
                       "g": ["a", "a", "b", "b"]})
    overall = metrics.metrics_table(df).iloc[0]
    assert overall["rows"] == 4
    assert overall["WAPE"] == pytest.approx(30 / 300 * 100)
    by = metrics.metrics_table(df, by="g").set_index("g")
    assert by.loc["a", "WAPE"] == pytest.approx(10.0)
    assert by.loc["b", "WAPE"] == pytest.approx(10.0)
    assert by.loc["a", "Bias"] == pytest.approx(0.0)
    assert by.loc["b", "Bias"] == pytest.approx(10.0)


def test_markdown_table():
    text = to_markdown(pd.DataFrame({"name": ["x"], "value": [1.2345]}), digits=2)
    assert text.splitlines() == ["| name | value |", "|---|---|", "| x | 1.23 |"]
