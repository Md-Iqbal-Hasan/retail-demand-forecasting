"""Shared small datasets for the tests (a few months of generated data)."""

import matplotlib
import pandas as pd
import pytest

from retail_forecast.data_generation import generate_sales, get_products, get_stores

matplotlib.use("Agg")

START, END = "2023-01-01", "2023-09-30"


@pytest.fixture(scope="session")
def sales():
    """273 days, 5 stores x 20 products, without injected data problems."""
    return generate_sales(START, END, seed=1, add_data_issues=False)


@pytest.fixture(scope="session")
def sales_with_issues():
    """120 days with duplicates, missing values and spikes (same seed as the clean version)."""
    return generate_sales("2023-01-01", "2023-04-30", seed=1, add_data_issues=True)


@pytest.fixture(scope="session")
def sales_short_clean():
    return generate_sales("2023-01-01", "2023-04-30", seed=1, add_data_issues=False)


@pytest.fixture(scope="session")
def stores():
    return get_stores()


@pytest.fixture(scope="session")
def products():
    return get_products()


@pytest.fixture(scope="session")
def feats(sales, stores, products):
    from retail_forecast.features import build_features

    return build_features(sales, stores, products)


def make_panel(values, start="2023-01-02", store="S01", product="P001"):
    """One store/product series as a sales table (only the columns the baselines need)."""
    dates = pd.date_range(start, periods=len(values), freq="D")
    return pd.DataFrame({"date": dates, "store_id": store, "product_id": product, "units_sold": values})
