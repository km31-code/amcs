"""Crypto market loader with optional synthetic fallback."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from amcs.common.logging import get_logger
from amcs.data.loaders.base import BaseMarketLoader
from amcs.data.loaders.synthetic import SyntheticConfig, generate_btc_like_ohlcv
from amcs.data.schemas.bars import validate_bar_dataframe
from amcs.data.schemas.funding import validate_funding_dataframe
from amcs.data.sources.files import read_table, write_table


LOGGER = get_logger(__name__)


class CryptoLoader(BaseMarketLoader):
    """Loads BTC perpetual bars and aligned funding."""

    def __init__(
        self,
        bars_path: str,
        funding_path: str | None,
        interval_minutes: int,
        synthetic_if_missing: bool,
        synthetic_years: int,
        seed: int,
    ) -> None:
        self.bars_path = Path(bars_path)
        self.funding_path = Path(funding_path) if funding_path else None
        self.interval_minutes = interval_minutes
        self.synthetic_if_missing = synthetic_if_missing
        self.synthetic_years = synthetic_years
        self.seed = seed

    def _ensure_data(self) -> None:
        if self.bars_path.exists() and (self.funding_path is None or self.funding_path.exists()):
            return
        if not self.synthetic_if_missing:
            raise FileNotFoundError(
                f"Missing data files bars={self.bars_path} funding={self.funding_path}"
            )

        LOGGER.info("Generating synthetic BTC-like dataset at %s", self.bars_path)
        bars, funding = generate_btc_like_ohlcv(
            SyntheticConfig(
                interval_minutes=self.interval_minutes,
                years=self.synthetic_years,
                seed=self.seed,
            )
        )
        write_table(bars, self.bars_path)
        if self.funding_path is not None:
            write_table(funding, self.funding_path)

    def load(self) -> pd.DataFrame:
        self._ensure_data()
        bars = validate_bar_dataframe(read_table(self.bars_path))

        if self.funding_path and self.funding_path.exists():
            funding = validate_funding_dataframe(read_table(self.funding_path))
            bars = bars.merge(funding, on="timestamp", how="left", suffixes=("", "_funding"))
            if "funding_rate_funding" in bars.columns:
                bars["funding_rate"] = bars["funding_rate"].fillna(bars["funding_rate_funding"])
                bars = bars.drop(columns=["funding_rate_funding"])

        if "funding_rate" not in bars.columns:
            bars["funding_rate"] = 0.0
        if "bid_ask_spread" not in bars.columns:
            bars["bid_ask_spread"] = (bars["high"] - bars["low"]) / bars["close"].clip(lower=1e-12)

        bars["funding_rate"] = bars["funding_rate"].fillna(0.0)
        bars["bid_ask_spread"] = bars["bid_ask_spread"].fillna(
            (bars["high"] - bars["low"]) / bars["close"].clip(lower=1e-12)
        )
        return bars
