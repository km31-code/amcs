from __future__ import annotations

from amcs.common.types import ActionProposal, FailureModeLabel, Posture
from amcs.learning_plane.world_model.simulation import CounterfactualWorldModel


def test_world_model_outputs_failure_mode_and_reversibility_fields():
    model = CounterfactualWorldModel(tail_drawdown_threshold=0.04, base_seed=19)
    action = ActionProposal(
        target_exposure=0.8,
        urgency=0.9,
        posture=Posture.RISK_ON,
        uncertainty=0.2,
    )

    futures = model.sample_futures(
        z_t=[0.05] * 16,
        action=action,
        horizon=10,
        num_samples=12,
        failure_mode_bias={
            FailureModeLabel.CASCADE.value: 0.7,
            FailureModeLabel.LIQUIDITY_CLIFF.value: 0.2,
            FailureModeLabel.SLOW_BLEED.value: 0.1,
        },
        regime_transition_entropy=0.7,
    )

    assert len(futures) == 12
    for fut in futures:
        assert fut.failure_mode_label in set(FailureModeLabel)
        assert 0.0 <= fut.reversibility_score <= 1.0
        assert fut.time_to_failure is None or fut.time_to_failure >= 0
