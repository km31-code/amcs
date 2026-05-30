"""Futures market loader."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from amcs.data.loaders.base import BaseMarketLoader
from amcs.data.schemas.bars import validate_bar_dataframe
from amcs.data.sources.files import read_table


class FuturesLoader(BaseMarketLoader):
    """Loads futures bars from local files."""

    def __init__(self, bars_path: str) -> None:
        self.bars_path = Path(bars_path)

    def load(self) -> pd.DataFrame:
        bars = validate_bar_dataframe(read_table(self.bars_path))
        if "funding_rate" not in bars.columns:
            bars["funding_rate"] = 0.0
        if "bid_ask_spread" not in bars.columns:
            bars["bid_ask_spread"] = (bars["high"] - bars["low"]) / bars["close"].clip(lower=1e-12)
        return bars
