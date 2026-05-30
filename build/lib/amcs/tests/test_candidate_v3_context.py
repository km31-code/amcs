from __future__ import annotations

from amcs.common.types import InternalState, Observation
from amcs.learning_plane.control.hierarchical.agent import CandidateAMCSAgent, CandidateRuntimeConfig


def _obs() -> Observation:
    return Observation(
        timestamp="2022-01-01T00:00:00Z",
        open=100,
        high=101,
        low=99,
        close=100,
        volume=1000,
        funding_rate=0.0,
        bid_ask_spread=0.001,
        returns_1=0.001,
        returns_3=0.001,
        returns_12=0.001,
        realized_vol=0.01,
        vol_of_vol=0.003,
        liquidity_proxy=0.2,
        trend_proxy=0.02,
    )


def test_candidate_v3_context_includes_regime_failure_learning_fields():
    agent = CandidateAMCSAgent(CandidateRuntimeConfig(latent_dim=16, counterfactual_samples=8, counterfactual_horizon=6))
    internal = InternalState(exposure=0.1, drawdown=0.0)

    agent.observe(_obs(), internal)
    proposal = agent.propose_action()
    ctx = agent.decision_context()
    immune = agent.immune_signal()

    assert proposal is not None
    assert "regime_state" in ctx
    assert "failure_modes_considered" in ctx
    assert "irreversibility_probability" in ctx
    assert "learning_directive" in ctx
    assert "learning_response" in ctx
    assert immune.regime_id is not None
