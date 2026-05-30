"""Drawdown-triggered de-risk baseline with hysteresis."""

from __future__ import annotations

from amcs.common.types import ActionProposal, InternalState, Observation, Outcome, Posture
from amcs.live_plane.decision.interfaces import DecisionAgent


class DrawdownRuleAgent(DecisionAgent):
    """Heuristic drawdown gate baseline."""

    def __init__(self, d1: float, d2: float, reduced_exposure: float, hysteresis: float) -> None:
        self.name = "baseline_drawdown_rule"
        self.d1 = d1
        self.d2 = d2
        self.reduced_exposure = reduced_exposure
        self.hysteresis = hysteresis
        self._obs: Observation | None = None
        self._internal: InternalState | None = None
        self._state = "full"

    def observe(self, observation: Observation, internal: InternalState) -> None:
        self._obs = observation
        self._internal = internal

        dd = internal.drawdown
        if dd >= self.d2:
            self._state = "flat"
        elif dd >= self.d1:
            self._state = "reduced"
        elif self._state == "flat" and dd <= max(0.0, self.d1 - self.hysteresis):
            self._state = "reduced"
        elif self._state == "reduced" and dd <= max(0.0, self.d1 - self.hysteresis):
            self._state = "full"

    def propose_action(self) -> ActionProposal:
        if self._obs is None:
            return ActionProposal(target_exposure=0.0, urgency=0.0, posture=Posture.CAUTIOUS, uncertainty=1.0)

        trend_sign = 1.0 if self._obs.trend_proxy >= 0 else -1.0
        if self._state == "flat":
            exposure = 0.0
            posture = Posture.RISK_OFF
        elif self._state == "reduced":
            exposure = self.reduced_exposure * trend_sign
            posture = Posture.CAUTIOUS
        else:
            exposure = 1.0 * trend_sign
            posture = Posture.RISK_ON

        uncertainty = min(1.0, (self._internal.drawdown if self._internal else 0.0) / max(self.d2, 1e-6))
        return ActionProposal(
            target_exposure=exposure,
            urgency=0.3,
            posture=posture,
            uncertainty=uncertainty,
            rationale=f"drawdown_state={self._state}",
        )

    def update(self, outcome: Outcome) -> None:
        _ = outcome
