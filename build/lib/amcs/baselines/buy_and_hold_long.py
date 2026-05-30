"""Buy-and-hold long baseline."""

from __future__ import annotations

from amcs.common.math import safe_clip
from amcs.common.types import ActionProposal, InternalState, Observation, Outcome, Posture
from amcs.live_plane.decision.interfaces import DecisionAgent


class BuyAndHoldLongAgent(DecisionAgent):
    """Always target fixed long exposure."""

    def __init__(self, exposure: float = 1.0) -> None:
        self.name = "baseline_buy_and_hold_long"
        self.exposure = safe_clip(float(exposure), 0.0, 1.0)
        self._obs: Observation | None = None
        self._internal: InternalState | None = None

    def observe(self, observation: Observation, internal: InternalState) -> None:
        self._obs = observation
        self._internal = internal

    def propose_action(self) -> ActionProposal:
        _ = self._obs
        _ = self._internal
        return ActionProposal(
            target_exposure=float(self.exposure),
            urgency=0.0,
            posture=Posture.RISK_ON if self.exposure > 0.0 else Posture.CAUTIOUS,
            uncertainty=0.0,
            rationale="buy_and_hold_long",
        )

    def decision_context(self) -> dict[str, object]:
        return {
            "chosen_action": "maintain" if self.exposure > 0.0 else "flatten",
            "uncertainty_effective": 0.0,
            "inferred_mode": "BASELINE_BUYHOLD",
            "inferred_mode_confidence": 1.0,
            "predicted_failure_mode": "UNKNOWN",
            "counterfactual_regret": 0.0,
            "chosen_tail_probability": 0.0,
            "best_alternative_tail_probability": 0.0,
            "memory_penalty": 0.0,
            "regime_state": {
                "regime_id": "BASELINE",
                "confidence": 1.0,
                "transition_entropy": 0.0,
            },
        }

    def update(self, outcome: Outcome) -> None:
        _ = outcome
