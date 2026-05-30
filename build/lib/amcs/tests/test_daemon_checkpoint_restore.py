from __future__ import annotations

import numpy as np
import pandas as pd

from amcs.cli.run_paper_live_daemon import PaperLiveEngine
from amcs.common.utils import set_global_seed
from amcs.learning_plane.evaluation.harness import _derive_features, _warmup_index


def _synthetic_market(rows: int = 1500) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=rows, freq="5min", tz="UTC")
    x = np.arange(rows, dtype=float)
    ret = 0.00005 + 0.00031 * np.sin(x / 33.0) + 0.00014 * np.cos(x / 15.0)
    close = 21000.0 * np.exp(np.cumsum(ret))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) * (1.0 + 0.0004)
    low = np.minimum(open_, close) * (1.0 - 0.0004)
    volume = 950.0 + 60.0 * (1.0 + np.sin(x / 19.0))
    funding = 0.00001 * np.sin(x / 51.0)
    spread = 0.0002 + 0.00005 * np.cos(x / 23.0)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "funding_rate": funding,
            "bid_ask_spread": spread,
        }
    )


def test_daemon_checkpoint_restore_equivalence(default_cfg) -> None:
    cfg = default_cfg.model_copy(deep=True)
    cfg.run.seed = 123
    cfg.candidate["counterfactual_horizon"] = 4
    cfg.candidate["counterfactual_samples"] = 4
    cfg.candidate["memory_lineage_glob"] = None
    cfg.candidate["v4_enable_memory_retrieval_priors"] = False
    cfg.candidate["v4_enable_self_repair"] = False
    cfg.candidate["alpha_enabled"] = True
    cfg.candidate["alpha_maturation_enabled"] = True
    cfg.candidate["alpha_trend_ema_slow_steps"] = 32
    cfg.candidate["alpha_vol_risk_long_window_steps"] = 96
    cfg.candidate["alpha_funding_pressure_window_steps"] = 96
    cfg.candidate["alpha_funding_pressure_persistence_steps"] = 24

    set_global_seed(int(cfg.run.seed))
    df = _derive_features(_synthetic_market(rows=1500), cfg)
    warmup = _warmup_index(cfg)
    last_idx = len(df) - 1
    split_t = int(warmup + ((last_idx - warmup) // 2))

    full_engine = PaperLiveEngine(cfg)
    full_last: dict | None = None
    for t in range(warmup, last_idx):
        full_last = full_engine.step(
            row=df.iloc[t],
            next_row=df.iloc[t + 1],
            symbol="BTCUSDT",
            dry_run=True,
        )
    assert full_last is not None

    first_engine = PaperLiveEngine(cfg)
    for t in range(warmup, split_t):
        first_engine.step(
            row=df.iloc[t],
            next_row=df.iloc[t + 1],
            symbol="BTCUSDT",
            dry_run=True,
        )
    checkpoint = first_engine.checkpoint(config_hash="test_daemon_checkpoint")

    second_engine = PaperLiveEngine(cfg)
    second_engine.restore(checkpoint)
    resumed_last: dict | None = None
    for t in range(split_t, last_idx):
        resumed_last = second_engine.step(
            row=df.iloc[t],
            next_row=df.iloc[t + 1],
            symbol="BTCUSDT",
            dry_run=True,
        )
    assert resumed_last is not None

    eps = 1e-8
    assert abs(float(full_last["equity"]) - float(resumed_last["equity"])) <= eps
    assert abs(float(full_last["exposure"]) - float(resumed_last["exposure"])) <= eps

    full_weights = full_last.get("alpha_weights", {}) or {}
    resumed_weights = resumed_last.get("alpha_weights", {}) or {}
    keys = sorted(set(full_weights.keys()) | set(resumed_weights.keys()))
    l1 = float(sum(abs(float(full_weights.get(k, 0.0)) - float(resumed_weights.get(k, 0.0))) for k in keys))
    assert l1 <= eps
