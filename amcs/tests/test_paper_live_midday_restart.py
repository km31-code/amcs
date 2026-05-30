from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from amcs.cli.run_stage4_paper_live import run_paper_live
from amcs.common.utils import set_global_seed
from amcs.learning_plane.evaluation.harness import _derive_features


def _synthetic_market(rows: int = 5000) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=rows, freq="5min", tz="UTC")
    x = np.arange(rows, dtype=float)
    ret = 0.00003 + 0.00022 * np.sin(x / 31.0) + 0.00011 * np.cos(x / 17.0)
    close = 25000.0 * np.exp(np.cumsum(ret))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) * (1.0 + 0.00035)
    low = np.minimum(open_, close) * (1.0 - 0.00035)
    volume = 1200.0 + 75.0 * (1.0 + np.sin(x / 27.0))
    funding = 0.00001 * np.sin(x / 47.0)
    spread = 0.00025 + 0.00005 * np.cos(x / 19.0)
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


def test_paper_live_midday_restart_short_window(default_cfg, tmp_path: Path) -> None:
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
    df = _derive_features(_synthetic_market(rows=5000), cfg)
    start_ts = pd.Timestamp("2024-01-06 00:00:00+00:00")
    end_ts = pd.Timestamp("2024-01-10 23:55:00+00:00")
    window_df = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)].copy().reset_index(drop=True)

    out_root = tmp_path / "paper_live_short_window"
    summary = run_paper_live(
        cfg=cfg,
        agent_name="v5_amcs",
        df=window_df,
        start_ts=start_ts,
        end_ts=end_ts,
        out_root=out_root,
        epsilon=1e-10,
        sample_days=2,
        sample_seed=7,
    )

    assert bool(summary["paper_live"]["all_days_ok"]) is True

    checks = summary["paper_live"]["midday_restart_checks"]
    assert len(checks) == 2
    for chk in checks:
        assert bool(chk["ok"]) is True
        assert float(chk["equity_diff"]) <= 1e-10
        assert float(chk["weights_l1_diff"]) <= 1e-10
        max_metric = max(abs(float(v)) for v in chk["metrics_diff"].values())
        assert max_metric <= 1e-10

    report_path = Path(summary["paper_live"]["daily_reports_path"])
    assert report_path.exists()
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    assert "days" in payload
    assert len(payload["days"]) == 5
