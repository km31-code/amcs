from __future__ import annotations

import math
from pathlib import Path

from amcs.common.types import ActionProposal, InternalState, Observation, Outcome, Posture
from amcs.learning_plane.evaluation.harness import _derive_features, _warmup_index, run_agent
from amcs.learning_plane.evaluation.metrics import detect_stress_events
from amcs.live_plane.decision.interfaces import DecisionAgent


class ConstantExposureAgent(DecisionAgent):
    name = "constant_agent"

    def observe(self, observation: Observation, internal: InternalState) -> None:
        _ = observation, internal

    def propose_action(self) -> ActionProposal:
        return ActionProposal(target_exposure=1.0, urgency=0.0, posture=Posture.RISK_ON, uncertainty=0.1)

    def update(self, outcome: Outcome) -> None:
        _ = outcome


def test_derived_features_are_causal(default_cfg, tiny_market_df):
    df = _derive_features(tiny_market_df, default_cfg)

    # realized vol at t must only use returns up to t (not t+1)
    t = 20
    expected = df.loc[:t, "returns_1"].tail(default_cfg.features.realized_vol_window).std(ddof=0)
    assert math.isclose(df.loc[t, "realized_vol"], expected, rel_tol=1e-9, abs_tol=1e-12)

    # return_next at t is close[t+1]/close[t]-1 and should not alter derived fields at t
    expected_next = tiny_market_df.loc[t + 1, "close"] / tiny_market_df.loc[t, "close"] - 1.0
    assert math.isclose(df.loc[t, "return_next"], expected_next, rel_tol=1e-9, abs_tol=1e-12)


def test_outcome_is_applied_after_decision(default_cfg, tiny_market_df, tmp_path: Path):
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
        agent=ConstantExposureAgent(),
        df=df,
        cfg=default_cfg,
        out_dir=tmp_path,
        config_hash="test",
        events=events,
        scenario_name="base",
    )

    first = out.run_df.iloc[0]
    source_idx = warmup
    expected_return = df.iloc[source_idx]["return_next"]
    assert math.isclose(first["pnl_delta"], expected_return, rel_tol=1e-9, abs_tol=1e-12)
