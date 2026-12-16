import numpy as np
import pytest

from retail_forecast.cleaning import clean_sales
from retail_forecast.validation import KEY, detect_spikes, validate_sales
from conftest import make_panel


def test_validation_finds_the_problems(sales_with_issues):
    r = validate_sales(sales_with_issues)
    assert r["duplicate_rows"] > 0
    assert r["missing_units_sold"] > 0
    assert r["missing_temperature_c"] > 0
    assert r["units_spikes"] > 0
    assert r["negative_units"] == 0


def test_validation_on_clean_data_finds_nothing(sales_short_clean, stores, products):
    r = validate_sales(sales_short_clean, stores, products)
    for key in ["duplicate_rows", "missing_units_sold", "missing_temperature_c", "units_spikes",
                "negative_units", "nonpositive_price", "promo_flag_mismatch", "unknown_store_ids",
                "unknown_product_ids", "missing_store_product_days"]:
        assert r[key] == 0, key


def test_validation_reports_missing_days(sales_short_clean):
    r = validate_sales(sales_short_clean.drop(index=[0, 1, 2]))
    assert r["missing_store_product_days"] == 3


def test_validation_needs_all_columns(sales_short_clean):
    with pytest.raises(ValueError):
        validate_sales(sales_short_clean.drop(columns="unit_price"))


def test_spike_detection_on_a_simple_series():
    values = [50] * 40
    values[20] = 400            # scanner error
    values[30] = 140            # busy day (2.8 times the level) is not a spike
    panel = make_panel(values).assign(units_sold=lambda d: d["units_sold"].astype(float))
    flags = detect_spikes(panel)
    assert flags.sum() == 1
    assert flags.iloc[20]


def test_cleaning_removes_all_problems(sales_with_issues, sales_short_clean, stores, products):
    clean = clean_sales(sales_with_issues)
    r = validate_sales(clean, stores, products)

    assert len(clean) == len(sales_short_clean)            # one row per day, store and product
    assert r["duplicate_rows"] == 0
    assert r["missing_units_sold"] == 0
    assert r["missing_temperature_c"] == 0
    assert r["units_spikes"] == 0
    assert np.issubdtype(clean["units_sold"].dtype, np.integer)
    assert {"units_fixed", "temperature_filled"} <= set(clean.columns)


def test_cleaning_only_changes_flagged_values(sales_with_issues, sales_short_clean):
    clean = clean_sales(sales_with_issues).set_index(KEY)
    truth = sales_short_clean.set_index(KEY).loc[clean.index]

    untouched = clean["units_fixed"] == 0
    assert (clean.loc[untouched, "units_sold"] == truth.loc[untouched, "units_sold"]).all()
    # filled temperatures come from the same store and day, so they are exact
    assert np.allclose(clean["temperature_c"], truth["temperature_c"])
    # replaced values are in a sensible range
    fixed = clean["units_fixed"] == 1
    assert fixed.sum() > 0
    assert (clean.loc[fixed, "units_sold"] > 0).all()
    assert clean.loc[fixed, "units_sold"].max() < 3 * truth["units_sold"].max()


def test_cleaning_catches_every_injected_spike(sales_with_issues, sales_short_clean):
    raw = sales_with_issues.drop_duplicates().set_index(KEY)
    truth = sales_short_clean.set_index(KEY).loc[raw.index]
    injected = raw["units_sold"].notna() & (raw["units_sold"] != truth["units_sold"])

    clean = clean_sales(sales_with_issues).set_index(KEY)
    assert injected.sum() > 0
    assert (clean.loc[injected[injected].index, "units_fixed"] == 1).all()
