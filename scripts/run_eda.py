"""Save all EDA charts to reports/figures/.

Usage:
    python scripts/run_eda.py
"""

import sys
import warnings
from pathlib import Path

import matplotlib
import yaml

matplotlib.use("Agg")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from retail_forecast import eda  # noqa: E402


def main():
    with open(ROOT / "configs" / "config.yaml") as f:
        cfg = yaml.safe_load(f)

    df = eda.load_eda_data(ROOT / cfg["paths"]["processed_data"], ROOT / cfg["paths"]["raw_data"])
    fig_dir = ROOT / cfg["paths"]["figures"]

    for name, func in eda.PLOTS.items():
        func(df, save_path=fig_dir / f"{name}.png")
        print("saved", f"{name}.png")


if __name__ == "__main__":
    main()
