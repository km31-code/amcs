"""Funding schema utilities."""

from __future__ import annotations

import pandas as pd

from amcs.common.time import ensure_utc


REQUIRED_FUNDING_COLUMNS = ["timestamp", "funding_rate"]


def validate_funding_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_FUNDING_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required funding columns: {missing}")
    out = df.copy()
    out["timestamp"] = ensure_utc(out["timestamp"])
    out["funding_rate"] = pd.to_numeric(out["funding_rate"], errors="coerce")
    out = out.dropna(subset=REQUIRED_FUNDING_COLUMNS)
    out = out.sort_values("timestamp").reset_index(drop=True)
    return out
