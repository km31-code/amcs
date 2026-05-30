from __future__ import annotations

from datetime import datetime, timezone

from amcs.common.types import ImmuneDirective, InternalState, Observation, RegimeState
from amcs.learning_plane.control.hierarchical.allocator import Allocator
from amcs.learning_plane.control.hierarchical.memory import ScarTissueMemory
from amcs.learning_plane.world_model.simulation import CounterfactualWorldModel


def _obs() -> Observation:
    return Observation(
        timestamp=datetime.now(timezone.utc),
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.0,
        volume=1000.0,
        funding_rate=0.0,
        bid_ask_spread=0.0005,
        returns_1=0.0002,
        returns_3=0.0004,
        returns_12=0.0006,
        realized_vol=0.006,
        vol_of_vol=0.003,
        liquidity_proxy=0.18,
        trend_proxy=0.002,
    )


def _regime() -> RegimeState:
    return RegimeState(regime_id="R0", regime_embedding=[0.0], confidence=0.9, transition_entropy=0.1)


def test_learning_value_only_when_safe_gate():
    allocator = Allocator(
        v5_enable_learning_value=True,
        v5_disable_learning_value=False,
        learning_value_safe_u=0.45,
        learning_value_safe_irreversibility=1.0,
    )
    memory = ScarTissueMemory()
    world = CounterfactualWorldModel(base_seed=11)

    safe = allocator.allocate(
        latent=[0.02, 0.01, 0.0, 0.005, 0.003, 0.2, 0.002, 0.0],
        uncertainty=0.12,
        internal=InternalState(exposure=0.0, drawdown=0.0),
        observation=_obs(),
        immune=ImmuneDirective(explanation_code="NOMINAL"),
        world_model=world,
        memory=memory,
        preferred_target=0.1,
        preferred_urgency=0.4,
        horizon=8,
        num_samples=10,
        regime_state=_regime(),
    )

    assert any(ev.learning_value_safe_gate for ev in safe.evaluations)
    assert max(float(ev.learning_value) for ev in safe.evaluations) >= 0.0

    stress = allocator.allocate(
        latent=[0.02, 0.01, 0.0, 0.03, 0.02, 0.9, -0.004, 0.0],
        uncertainty=0.78,
        internal=InternalState(exposure=0.2, drawdown=0.1),
        observation=_obs().model_copy(update={"realized_vol": 0.03, "liquidity_proxy": 0.9, "trend_proxy": -0.003}),
        immune=ImmuneDirective(explanation_code="CAPITAL_PRESERVATION", block_increase=True),
        world_model=world,
        memory=memory,
        preferred_target=-0.1,
        preferred_urgency=0.8,
        horizon=8,
        num_samples=10,
        regime_state=_regime().model_copy(update={"transition_entropy": 0.6, "confidence": 0.4}),
    )

    assert all(not ev.learning_value_safe_gate for ev in stress.evaluations)
    assert all(float(ev.learning_value) == 0.0 for ev in stress.evaluations)
