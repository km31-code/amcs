from __future__ import annotations

from pathlib import Path

import pandas as pd

from amcs.cli.run_stage4_paper_live import run_paper_live
from amcs.common.utils import set_global_seed
from amcs.config.load import load_config
from amcs.learning_plane.evaluation.harness import _derive_features, _load_market_df


def test_usefulness_not_aliased(tmp_path: Path) -> None:
    cfg_path = (
        Path(__file__).resolve().parents[2]
        / "amcs"
        / "config"
        / "paper_live.yaml"
    )
    loaded = load_config(str(cfg_path), require_recovery=True)
    cfg = loaded.cfg

    set_global_seed(int(cfg.run.seed))
    raw_df = _load_market_df(cfg)
    df = _derive_features(raw_df, cfg)

    start_ts = pd.Timestamp("2024-09-02 00:00:00+00:00")
    end_ts = pd.Timestamp("2024-09-15 23:55:00+00:00")
    window_df = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)].copy().reset_index(drop=True)

    out_root = tmp_path / "paper_live_usefulness_aliasing"
    summary = run_paper_live(
        cfg=cfg,
        agent_name="v5_amcs",
        df=window_df,
        start_ts=start_ts,
        end_ts=end_ts,
        out_root=out_root,
        epsilon=1e-10,
        sample_days=3,
        sample_seed=9,
    )

    assert bool(summary["aliasing_resolved"]) is True
    per_advisor = summary["usefulness_integrity"]["per_advisor"]
    for advisor, stats in per_advisor.items():
        most_similar = stats.get("most_similar", {})
        identical_frac = float(most_similar.get("identical_frac", 0.0))
        assert identical_frac <= 0.99, advisor
