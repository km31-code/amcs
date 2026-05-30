"""Synthetic regime-shift data generator for offline verification runs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SyntheticConfig:
    interval_minutes: int
    years: int
    seed: int


def generate_btc_like_ohlcv(cfg: SyntheticConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    periods_per_day = (24 * 60) // cfg.interval_minutes
    total_steps = periods_per_day * 365 * cfg.years

    rng = np.random.default_rng(cfg.seed)
    ts = pd.date_range(
        end=pd.Timestamp.now(tz="UTC").floor(f"{cfg.interval_minutes}min"),
        periods=total_steps,
        freq=f"{cfg.interval_minutes}min",
        tz="UTC",
    )

    regime = np.zeros(total_steps)
    regime[total_steps // 6 : total_steps // 3] = 1
    regime[total_steps // 2 : total_steps // 2 + total_steps // 8] = 2
    regime[total_steps // 2 + total_steps // 8 : total_steps // 2 + total_steps // 4] = 3

    base_drift = np.array([0.00002, 0.0, -0.00007, 0.00003])
    base_vol = np.array([0.001, 0.0022, 0.0045, 0.0018])

    ret = np.array([
        rng.normal(base_drift[int(r)], base_vol[int(r)]) for r in regime
    ])

    # Adversarial shock bursts to create falsification stress windows.
    shock_idx = rng.choice(total_steps - 6, size=max(12, total_steps // 2000), replace=False)
    for idx in shock_idx:
        ret[idx : idx + 6] += rng.normal(-0.006, 0.003, size=6)

    close = 20_000 * np.exp(np.cumsum(ret))
    open_ = np.concatenate([[close[0]], close[:-1]])
    intrabar_noise = np.abs(rng.normal(0, 0.002, size=total_steps))
    high = np.maximum(open_, close) * (1 + intrabar_noise)
    low = np.minimum(open_, close) * (1 - intrabar_noise)

    volume = (1_000 + 800 * np.abs(ret) / (np.std(ret) + 1e-12)) * np.exp(
        rng.normal(0, 0.15, size=total_steps)
    )
    spread = np.clip(0.5 * np.abs(ret) + 0.0001 * rng.random(total_steps), 0.00005, 0.01)
    funding = np.clip(0.00001 + 0.0005 * np.tanh(ret * 40), -0.002, 0.002)

    bars = pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "bid_ask_spread": spread,
        }
    )

    funding_df = pd.DataFrame({"timestamp": ts, "funding_rate": funding})
    return bars, funding_df
