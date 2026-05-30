"""Market bar data contract and validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

from amcs.common.time import ensure_utc


REQUIRED_BAR_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]
OPTIONAL_BAR_COLUMNS = ["funding_rate", "bid_ask_spread"]


class BarContract(BaseModel):
    """Data contract for replay-ready bars."""

    timestamp: pd.Timestamp
    open: float
    high: float
    low: float
    close: float
    volume: float
    funding_rate: float | None = None
    bid_ask_spread: float | None = None

    model_config = {"arbitrary_types_allowed": True}


class BarDatasetSummary(BaseModel):
    path: str
    rows: int
    start: str
    end: str
    columns: list[str] = Field(default_factory=list)


def validate_bar_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in REQUIRED_BAR_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required bar columns: {missing}")

    out = df.copy()
    out["timestamp"] = ensure_utc(out["timestamp"])
    out = out.sort_values("timestamp").reset_index(drop=True)

    for col in REQUIRED_BAR_COLUMNS[1:]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    for col in OPTIONAL_BAR_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out = out.dropna(subset=REQUIRED_BAR_COLUMNS)
    if not out["timestamp"].is_monotonic_increasing:
        raise ValueError("timestamp must be sorted ascending")

    if out.duplicated(subset=["timestamp"]).any():
        raise ValueError("duplicate timestamps detected")

    return out


def dataset_summary(path: str | Path, df: pd.DataFrame) -> BarDatasetSummary:
    return BarDatasetSummary(
        path=str(path),
        rows=int(len(df)),
        start=str(df["timestamp"].iloc[0]),
        end=str(df["timestamp"].iloc[-1]),
        columns=list(df.columns),
    )
