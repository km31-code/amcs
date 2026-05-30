from __future__ import annotations

from pathlib import Path

from amcs.baselines.vol_target import VolTargetAgent
from amcs.learning_plane.evaluation.harness import _derive_features, _warmup_index, run_agent
from amcs.learning_plane.evaluation.metrics import detect_stress_events
from amcs.live_plane.lineage.reader import read_all
from amcs.live_plane.lineage.replay import replay_equity_curve
from amcs.live_plane.lineage.schema import REQUIRED_LINEAGE_FIELDS


def test_lineage_schema_and_replay(default_cfg, tiny_market_df, tmp_path: Path):
    df = _derive_features(tiny_market_df, default_cfg)
    warmup = _warmup_index(default_cfg)
    eval_df = df.iloc[warmup : len(df) - 1].reset_index(drop=True)
    events = detect_stress_events(
        eval_df,
        vol_percentile=0.8,
        ret_percentile=0.2,
        drawdown_threshold=0.05,
    )

    out = run_agent(
        agent=VolTargetAgent(k=0.01, target_vol=0.02, trend_weight=1.0),
        df=df,
        cfg=default_cfg,
        out_dir=tmp_path,
        config_hash="test_hash",
        events=events,
        scenario_name="base",
    )

    rows = read_all(out.lineage_path)
    assert rows, "Lineage should not be empty"
    for row in rows[:5]:
        assert REQUIRED_LINEAGE_FIELDS.issubset(set(row.keys()))
        assert row["schema_version"]

    replay = replay_equity_curve(out.lineage_path)
    assert len(replay) == len(out.run_df)
    assert abs(replay["equity"].iloc[-1] - out.run_df["equity"].iloc[-1]) < 1e-9
