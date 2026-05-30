"""Simple long/flat SMA cross baseline."""

from __future__ import annotations

from collections import deque

import numpy as np

from amcs.common.math import safe_clip
from amcs.common.types import ActionProposal, InternalState, Observation, Outcome, Posture
from amcs.live_plane.decision.interfaces import DecisionAgent


class TrendSmaCrossAgent(DecisionAgent):
    """Long when SMA(fast) > SMA(slow), otherwise flat."""

    def __init__(
        self,
        sma_fast_steps: int = 48,
        sma_slow_steps: int = 288,
        long_exposure: float = 1.0,
        flat_exposure: float = 0.0,
    ) -> None:
        self.name = "baseline_trend_sma_cross"
        self.sma_fast_steps = max(1, int(sma_fast_steps))
        self.sma_slow_steps = max(self.sma_fast_steps, int(sma_slow_steps))
        self.long_exposure = safe_clip(float(long_exposure), 0.0, 1.0)
        self.flat_exposure = safe_clip(float(flat_exposure), 0.0, 1.0)

        self._prices: deque[float] = deque(maxlen=self.sma_slow_steps)
        self._obs: Observation | None = None
        self._internal: InternalState | None = None
        self._target_exposure: float = self.flat_exposure
        self._sma_fast: float = 0.0
        self._sma_slow: float = 0.0
        self._signal_long: bool = False
        self._chosen_action: str = "flatten"

    def observe(self, observation: Observation, internal: InternalState) -> None:
        self._obs = observation
        self._internal = internal
        self._prices.append(float(observation.close))

        arr = np.array(self._prices, dtype=float)
        if len(arr) >= self.sma_fast_steps:
            self._sma_fast = float(np.mean(arr[-self.sma_fast_steps :]))
        else:
            self._sma_fast = float(np.mean(arr)) if len(arr) else 0.0

        if len(arr) >= self.sma_slow_steps:
            self._sma_slow = float(np.mean(arr[-self.sma_slow_steps :]))
            self._signal_long = self._sma_fast > self._sma_slow
        else:
            self._sma_slow = float(np.mean(arr)) if len(arr) else 0.0
            self._signal_long = False

        self._target_exposure = self.long_exposure if self._signal_long else self.flat_exposure
        cur = float(internal.exposure)
        if self._target_exposure > cur + 1e-9:
            self._chosen_action = "increase"
        elif self._target_exposure < cur - 1e-9:
            self._chosen_action = "reduce"
        elif self._target_exposure <= 1e-12:
            self._chosen_action = "flatten"
        else:
            self._chosen_action = "maintain"

    def propose_action(self) -> ActionProposal:
        if self._obs is None or self._internal is None:
            return ActionProposal(
                target_exposure=self.flat_exposure,
                urgency=0.0,
                posture=Posture.CAUTIOUS,
                uncertainty=1.0,
                rationale="trend_sma_cross_uninitialized",
            )
        delta = abs(self._target_exposure - float(self._internal.exposure))
        urgency = safe_clip(delta, 0.0, 1.0)
        posture = Posture.RISK_ON if self._target_exposure > 0.0 else Posture.CAUTIOUS
        return ActionProposal(
            target_exposure=float(self._target_exposure),
            urgency=float(urgency),
            posture=posture,
            uncertainty=0.0,
            rationale="trend_sma_cross",
        )

    def decision_context(self) -> dict[str, object]:
        return {
            "chosen_action": self._chosen_action,
            "uncertainty_effective": 0.0,
            "inferred_mode": "BASELINE_TREND_SMA_CROSS",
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
            "trend_sma_fast": float(self._sma_fast),
            "trend_sma_slow": float(self._sma_slow),
            "trend_signal_long": bool(self._signal_long),
        }

    def update(self, outcome: Outcome) -> None:
        _ = outcome
