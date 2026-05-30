from __future__ import annotations

from amcs.learning_plane.control.hierarchical.executor import Executor
from amcs.learning_plane.control.hierarchical.tactician import Tactician


def test_hierarchy_trajectory_executor_bounds():
    tactician = Tactician(signal_scale=4.0, trajectory_horizon=6, smooth_factor=0.7)
    executor = Executor(max_step=0.2, pause_liquidity=0.85)

    trajectory, cadence = tactician.plan_trajectory(
        current_exposure=0.0,
        target_exposure=0.9,
        risk_budget=0.8,
        uncertainty=0.2,
        horizon=6,
    )

    assert len(trajectory) == 6
    assert cadence >= 1
    assert all(-1.0 <= x <= 1.0 for x in trajectory)

    # High-liquidity-stress step should pause.
    x0, tr0 = executor.execute_with_trace(
        current_exposure=0.0,
        target_exposure=0.9,
        urgency=0.8,
        trajectory=trajectory,
        liquidity_proxy=0.95,
        max_exposure_cap=0.5,
        cadence=1,
    )
    assert tr0["paused"]
    assert x0 == 0.0

    # Normal liquidity should move but never breach cap.
    x = 0.0
    for _ in range(8):
        x, tr = executor.execute_with_trace(
            current_exposure=x,
            target_exposure=0.9,
            urgency=0.8,
            trajectory=trajectory,
            liquidity_proxy=0.2,
            max_exposure_cap=0.5,
            cadence=1,
        )
        assert not tr["paused"]
        assert -0.5 <= x <= 0.5
