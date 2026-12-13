"""Generate the synthetic retail dataset and write it to data/raw/.

Usage:
    python scripts/generate_data.py
    python scripts/generate_data.py --start 2023-01-01 --end 2025-12-31 --seed 7
    python scripts/generate_data.py --no-issues
"""

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_forecast.data_generation import generate_sales, get_products, get_stores  # noqa: E402


def main():
    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    gen_cfg = cfg["data_generation"]

    parser = argparse.ArgumentParser(description="Generate synthetic retail sales data")
    parser.add_argument("--start", default=gen_cfg["start_date"])
    parser.add_argument("--end", default=gen_cfg["end_date"])
    parser.add_argument("--seed", type=int, default=cfg["project"]["random_seed"])
    parser.add_argument("--out-dir", default=str(ROOT / cfg["paths"]["raw_data"]))
    parser.add_argument(
        "--no-issues",
        action="store_true",
        help="do not inject missing values, duplicates and spikes",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    add_issues = gen_cfg["add_data_issues"] and not args.no_issues
    sales = generate_sales(args.start, args.end, args.seed, add_data_issues=add_issues)

    sales.to_csv(out_dir / "sales.csv", index=False)
    get_stores().to_csv(out_dir / "stores.csv", index=False)
    get_products().to_csv(out_dir / "products.csv", index=False)

    print(f"sales.csv: {len(sales):,} rows, {sales['date'].min().date()} to {sales['date'].max().date()}")
    print(f"written to {out_dir}")


if __name__ == "__main__":
    main()
