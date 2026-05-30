from __future__ import annotations

from amcs.common.types import ActionProposal, Posture
from amcs.learning_plane.world_model.simulation import CounterfactualWorldModel


def test_world_model_structural_outputs_present():
    wm = CounterfactualWorldModel(base_seed=123)
    action = ActionProposal(
        target_exposure=0.3,
        urgency=0.6,
        posture=Posture.CAUTIOUS,
        uncertainty=0.2,
    )
    futures = wm.sample_futures(
        z_t=[0.02, 0.01, 0.0, 0.01, 0.005, 0.2, 0.01, 0.0],
        action=action,
        horizon=10,
        num_samples=12,
    )

    assert len(futures) == 12
    for f in futures:
        assert isinstance(f.failure_mode_label.value, str)
        assert len(f.returns_path) == 10
        assert len(f.vol_path) == 10
        assert len(f.liquidity_stress_path) == 10
        assert len(f.irreversibility_path) == 10
        assert len(f.failure_mode_path) == 10
        assert isinstance(f.failure_mode_mixture, dict)
        assert sum(float(v) for v in f.failure_mode_mixture.values()) > 0.0
        assert all(0.0 <= x <= 1.0 for x in f.irreversibility_path)
