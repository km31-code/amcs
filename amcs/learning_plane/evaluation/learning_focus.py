"""Learning-focus responses generated from immune learning directives."""

from __future__ import annotations

from amcs.common.types import LearningDirective, RegimeState


def build_learning_response(
    directive: LearningDirective,
    regime_state: RegimeState,
) -> dict:
    """Constructs a concrete learning attention response for logging/auditing."""

    weights: dict[str, float] = {regime_state.regime_id: 1.0}
    for rid in directive.priority_regimes_to_study:
        weights[rid] = max(weights.get(rid, 1.0), 2.5)

    diagnostics: list[str] = []
    if directive.actions_to_stress_test:
        diagnostics.append("stress_test_actions")
    if directive.data_windows_to_replay:
        diagnostics.append("replay_windows")
    if directive.quarantine_flag:
        diagnostics.append("learning_quarantine")

    return {
        "regime_weights": weights,
        "scheduled_replays": directive.data_windows_to_replay,
        "stress_test_actions": [a.value for a in directive.actions_to_stress_test],
        "diagnostics": diagnostics,
        "quarantine": directive.quarantine_flag,
    }
