from __future__ import annotations

from amcs.common.types import Outcome, RegimeState
from amcs.learning_plane.immune_system.reflexive import ReflexiveImmuneConfig, ReflexiveImmuneSystem
from amcs.learning_plane.perception.regime import RegimeInferencer, RegimeInferencerConfig


def test_regime_inference_contract():
    inferencer = RegimeInferencer(RegimeInferencerConfig(latent_dim=16, num_regimes=4, temperature=2.0, seed=9))
    regime = inferencer.infer([0.1] * 16)

    assert regime.regime_id.startswith("R")
    assert len(regime.regime_embedding) == 4
    assert 0.0 <= regime.confidence <= 1.0
    assert 0.0 <= regime.transition_entropy <= 1.0


def test_immune_emits_learning_quarantine_under_extreme_conditions():
    immune = ReflexiveImmuneSystem(
        ReflexiveImmuneConfig(
            extreme_novelty_threshold=0.9,
            low_regime_confidence_threshold=0.5,
            quarantine_loss_threshold=0.01,
        )
    )

    regime = RegimeState(
        regime_id="R3",
        regime_embedding=[0.1, 0.1, 0.7, 0.1],
        confidence=0.3,
        transition_entropy=0.8,
    )
    outcomes = [
        Outcome(
            timestamp="2022-01-01T00:00:00Z",
            return_next=-0.02,
            pnl_delta=-0.02,
            cost_proxy=0.0,
            equity=0.98,
            drawdown=0.08,
        )
    ] * 10

    directive = immune.evaluate(
        z_t=[0.0] * 16,
        u_t=0.95,
        regime_state=regime,
        recent_outcomes=outcomes,
        world_model_calibration=0.25,
    )

    assert directive.learning_directive.quarantine_flag
    assert regime.regime_id in directive.learning_directive.priority_regimes_to_study
