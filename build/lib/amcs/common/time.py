"""Time handling helpers for deterministic UTC processing."""

from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd


UTC = timezone.utc


def now_utc() -> datetime:
    return datetime.now(tz=UTC)


def ensure_utc(ts: pd.Series) -> pd.Series:
    out = pd.to_datetime(ts, utc=True)
    return out


def isoformat_utc(ts: datetime) -> str:
    return ts.astimezone(UTC).isoformat()
