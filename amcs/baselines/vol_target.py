"""Volatility targeting baseline."""

from __future__ import annotations

import math

from amcs.common.math import safe_clip
from amcs.common.types import ActionProposal, InternalState, Observation, Outcome, Posture
from amcs.live_plane.decision.interfaces import DecisionAgent


class VolTargetAgent(DecisionAgent):
    """Exposure scales inversely with realized volatility."""

    def __init__(self, k: float, target_vol: float, trend_weight: float = 1.0) -> None:
        self.name = "baseline_vol_target"
        self.k = k
        self.target_vol = target_vol
        self.trend_weight = trend_weight
        self._obs: Observation | None = None
        self._internal: InternalState | None = None

    def observe(self, observation: Observation, internal: InternalState) -> None:
        self._obs = observation
        self._internal = internal

    def propose_action(self) -> ActionProposal:
        if self._obs is None:
            return ActionProposal(target_exposure=0.0, urgency=0.0, posture=Posture.CAUTIOUS, uncertainty=1.0)

        vol = max(self._obs.realized_vol, 1e-6)
        raw = self.k / vol
        trend_sign = math.copysign(1.0, self._obs.trend_proxy) if abs(self._obs.trend_proxy) > 1e-9 else 0.0
        exposure = safe_clip(raw * trend_sign * self.trend_weight, -1.0, 1.0)
        uncertainty = safe_clip(vol / max(self.target_vol, 1e-6), 0.0, 1.0)
        posture = Posture.RISK_ON if uncertainty < 0.4 else Posture.CAUTIOUS
        return ActionProposal(
            target_exposure=exposure,
            urgency=0.4,
            posture=posture,
            uncertainty=uncertainty,
            rationale="inverse_vol_scaling",
        )

    def update(self, outcome: Outcome) -> None:
        _ = outcome
