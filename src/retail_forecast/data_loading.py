"""Helpers for reading the raw CSV files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def load_sales(path: str | Path) -> pd.DataFrame:
    """Read sales.csv with the right dtypes."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/generate_data.py` first."
        )
    return pd.read_csv(
        path,
        parse_dates=["date"],
        dtype={"store_id": str, "product_id": str},
    )


def load_stores(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype=str)


def load_products(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"product_id": str, "product_name": str, "category": str})


def load_raw_data(raw_dir: str | Path):
    """Return (sales, stores, products) from a raw data folder."""
    raw_dir = Path(raw_dir)
    sales = load_sales(raw_dir / "sales.csv")
    stores = load_stores(raw_dir / "stores.csv")
    products = load_products(raw_dir / "products.csv")
    return sales, stores, products
