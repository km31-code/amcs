"""Liquidity schema helpers."""

from __future__ import annotations

import pandas as pd


LIQUIDITY_COLUMNS = ["bid_ask_spread", "volume"]


def has_liquidity_fields(df: pd.DataFrame) -> bool:
    return any(col in df.columns for col in LIQUIDITY_COLUMNS)
