from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from amcs.common.config import AMCSConfig
from amcs.common.utils import load_yaml


@pytest.fixture()
def default_cfg() -> AMCSConfig:
    path = Path(__file__).resolve().parents[2] / "amcs" / "config" / "default.yaml"
    raw = load_yaml(path)
    raw["features"]["realized_vol_window"] = 4
    raw["features"]["vol_of_vol_window"] = 4
    raw["features"]["trend_fast_window"] = 3
    raw["features"]["trend_slow_window"] = 6
    raw["features"]["liquidity_window"] = 4
    raw["candidate"]["encoder_window"] = 4
    raw["data"]["synthetic_years"] = 1
    return AMCSConfig(**raw)


@pytest.fixture()
def tiny_market_df() -> pd.DataFrame:
    ts = pd.date_range("2022-01-01", periods=50, freq="5min", tz="UTC")
    close = pd.Series(range(100, 150), dtype=float)
    out = pd.DataFrame(
        {
            "timestamp": ts,
            "open": close.shift(1).fillna(close.iloc[0]),
            "high": close + 0.5,
            "low": close - 0.5,
            "close": close,
            "volume": 1000.0,
            "funding_rate": 0.0,
            "bid_ask_spread": 0.0,
        }
    )
    return out
