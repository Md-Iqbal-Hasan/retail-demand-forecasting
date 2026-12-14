"""Small helpers for writing the markdown reports."""

from __future__ import annotations

import pandas as pd


def to_markdown(df: pd.DataFrame, digits: int = 1) -> str:
    """Markdown table from a DataFrame (floats rounded to `digits`)."""
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, row in df.iterrows():
        cells = [f"{v:.{digits}f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
