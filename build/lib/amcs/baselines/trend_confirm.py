"""Trend confirmation baseline with delayed switching."""

from __future__ import annotations

from collections import deque

from amcs.common.math import safe_clip
from amcs.common.types import ActionProposal, InternalState, Observation, Outcome, Posture
from amcs.live_plane.decision.interfaces import DecisionAgent


class TrendConfirmAgent(DecisionAgent):
    """Changes exposure only after persistent trend confirmation."""

    def __init__(self, persistence_steps: int, exposure_step: float) -> None:
        self.name = "baseline_trend_confirm"
        self.persistence_steps = max(1, persistence_steps)
        self.exposure_step = exposure_step
        self._obs: Observation | None = None
        self._internal: InternalState | None = None
        self._trend_hist: deque[int] = deque(maxlen=self.persistence_steps)
        self._target = 0.0

    def observe(self, observation: Observation, internal: InternalState) -> None:
        self._obs = observation
        self._internal = internal
        sign = 1 if observation.trend_proxy > 0 else -1 if observation.trend_proxy < 0 else 0
        self._trend_hist.append(sign)

    def propose_action(self) -> ActionProposal:
        if self._obs is None:
            return ActionProposal(target_exposure=0.0, urgency=0.0, posture=Posture.CAUTIOUS, uncertainty=1.0)

        if len(self._trend_hist) == self.persistence_steps:
            if all(v > 0 for v in self._trend_hist):
                self._target = safe_clip(self._target + self.exposure_step, -1.0, 1.0)
            elif all(v < 0 for v in self._trend_hist):
                self._target = safe_clip(self._target - self.exposure_step, -1.0, 1.0)

        if self._internal and self._internal.drawdown > 0.08:
            self._target *= 0.5

        uncertainty = min(1.0, abs(self._obs.trend_proxy) * 10.0)
        posture = Posture.RISK_ON if abs(self._target) > 0.2 else Posture.CAUTIOUS
        return ActionProposal(
            target_exposure=self._target,
            urgency=0.2,
            posture=posture,
            uncertainty=1.0 - min(1.0, uncertainty),
            rationale="trend_confirmation_delay",
        )

    def update(self, outcome: Outcome) -> None:
        _ = outcome
