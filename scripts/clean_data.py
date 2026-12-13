"""Validate and clean the raw data.

Reads data/raw/*.csv, writes data/processed/sales_clean.csv and a
before/after summary to reports/data_quality_report.md.

Usage:
    python scripts/clean_data.py
"""

import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_forecast.cleaning import clean_sales  # noqa: E402
from retail_forecast.data_loading import load_raw_data  # noqa: E402
from retail_forecast.validation import quality_report_markdown, validate_sales  # noqa: E402


def main():
    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    sales, stores, products = load_raw_data(ROOT / cfg["paths"]["raw_data"])

    before = validate_sales(sales, stores, products)
    clean = clean_sales(sales)
    after = validate_sales(clean, stores, products)

    out_dir = ROOT / cfg["paths"]["processed_data"]
    out_dir.mkdir(parents=True, exist_ok=True)
    clean.to_csv(out_dir / "sales_clean.csv", index=False)

    report_path = ROOT / "reports" / "data_quality_report.md"
    report_path.write_text(quality_report_markdown(before, after))

    print(f"rows: {before['rows']:,} -> {after['rows']:,}")
    print(f"units fixed: {int(clean['units_fixed'].sum())}")
    print(f"temperature filled: {int(clean['temperature_filled'].sum())}")
    print(f"saved {out_dir / 'sales_clean.csv'}")
    print(f"saved {report_path}")


if __name__ == "__main__":
    main()
