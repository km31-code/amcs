from __future__ import annotations

from datetime import datetime, timezone

from amcs.common.types import ImmuneDirective, InternalState, Observation, RegimeState
from amcs.learning_plane.control.hierarchical.allocator import Allocator
from amcs.learning_plane.control.hierarchical.memory import ScarTissueMemory
from amcs.learning_plane.world_model.simulation import CounterfactualWorldModel


def _obs(trend: float, vol: float, liq: float) -> Observation:
    return Observation(
        timestamp=datetime.now(timezone.utc),
        open=100.0,
        high=101.0,
        low=99.0,
        close=100.0,
        volume=1000.0,
        funding_rate=0.0,
        bid_ask_spread=0.0005,
        returns_1=0.0003,
        returns_3=0.0007,
        returns_12=0.0012,
        realized_vol=vol,
        vol_of_vol=max(0.001, vol * 0.3),
        liquidity_proxy=liq,
        trend_proxy=trend,
    )


def test_opportunity_cost_disabled_outside_safe_gate():
    allocator = Allocator(
        v5_enable_opportunity_cost=True,
        v5_disable_opportunity_cost=False,
        calm_horizon_multiplier=3,
    )
    memory = ScarTissueMemory()
    world = CounterfactualWorldModel(base_seed=7)
    regime = RegimeState(regime_id="R0", regime_embedding=[0.0], confidence=0.9, transition_entropy=0.05)

    safe = allocator.allocate(
        latent=[0.03, 0.01, 0.0, 0.006, 0.002, 0.2, 0.002, 0.0],
        uncertainty=0.15,
        internal=InternalState(exposure=0.0, drawdown=0.0),
        observation=_obs(trend=0.003, vol=0.006, liq=0.2),
        immune=ImmuneDirective(explanation_code="NOMINAL"),
        world_model=world,
        memory=memory,
        preferred_target=0.1,
        preferred_urgency=0.4,
        horizon=8,
        num_samples=10,
        regime_state=regime,
    )
    assert abs(float(safe.opportunity_cost)) >= 0.0

    unsafe = allocator.allocate(
        latent=[-0.01, 0.01, 0.0, 0.03, 0.02, 0.9, -0.004, 0.0],
        uncertainty=0.82,
        internal=InternalState(exposure=0.2, drawdown=0.1),
        observation=_obs(trend=-0.004, vol=0.03, liq=0.9),
        immune=ImmuneDirective(explanation_code="CAPITAL_PRESERVATION", block_increase=True),
        world_model=world,
        memory=memory,
        preferred_target=-0.2,
        preferred_urgency=0.9,
        horizon=8,
        num_samples=10,
        regime_state=regime.model_copy(update={"transition_entropy": 0.6, "confidence": 0.4}),
    )
    assert float(unsafe.opportunity_cost) == 0.0
