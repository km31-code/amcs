"""Always-long volatility targeting baseline for life-sim comparisons."""

from __future__ import annotations

from collections import deque
import math

import numpy as np

from amcs.common.math import safe_clip
from amcs.common.types import ActionProposal, InternalState, Observation, Outcome, Posture
from amcs.live_plane.decision.interfaces import DecisionAgent


class VolTargetLongAgent(DecisionAgent):
    """Always long BTC; scale exposure by annualized realized volatility."""

    def __init__(
        self,
        lookback_steps: int = 288,
        target_vol_annual: float = 0.20,
        max_leverage: float = 1.0,
        interval_minutes: int = 5,
    ) -> None:
        self.name = "baseline_vol_target_long"
        self.lookback_steps = max(2, int(lookback_steps))
        self.target_vol_annual = max(0.0, float(target_vol_annual))
        self.max_leverage = max(0.0, float(max_leverage))
        self.interval_minutes = max(1, int(interval_minutes))

        self._log_returns: deque[float] = deque(maxlen=self.lookback_steps)
        self._obs: Observation | None = None
        self._internal: InternalState | None = None
        self._target_exposure: float = 0.0
        self._uncertainty: float = 1.0
        self._realized_vol_annual: float = 0.0
        self._chosen_action: str = "maintain"

    @property
    def annualization_factor(self) -> float:
        steps_per_year = (365.0 * 24.0 * 60.0) / float(self.interval_minutes)
        return float(math.sqrt(steps_per_year))

    def observe(self, observation: Observation, internal: InternalState) -> None:
        self._obs = observation
        self._internal = internal

        # Log-return history is fully causal at t (uses close_t / close_t-1).
        simple_ret = float(observation.returns_1)
        simple_ret = float(np.clip(simple_ret, -0.999999, 10.0))
        self._log_returns.append(float(np.log1p(simple_ret)))

        if len(self._log_returns) >= 2:
            sigma_step = float(np.std(np.array(self._log_returns, dtype=float), ddof=0))
        else:
            sigma_step = 0.0
        self._realized_vol_annual = sigma_step * self.annualization_factor

        if self._realized_vol_annual <= 1e-12:
            w_t = self.max_leverage if self.target_vol_annual > 0 else 0.0
        else:
            w_t = self.target_vol_annual / self._realized_vol_annual
        self._target_exposure = safe_clip(w_t, 0.0, self.max_leverage)

        denom = max(self.target_vol_annual, 1e-12)
        self._uncertainty = safe_clip(self._realized_vol_annual / denom, 0.0, 1.0)

        current = float(internal.exposure)
        if self._target_exposure > current + 1e-9:
            self._chosen_action = "increase"
        elif self._target_exposure < current - 1e-9:
            self._chosen_action = "reduce"
        else:
            self._chosen_action = "maintain"
        if self._target_exposure <= 1e-12:
            self._chosen_action = "flatten"

    def propose_action(self) -> ActionProposal:
        if self._obs is None or self._internal is None:
            return ActionProposal(
                target_exposure=0.0,
                urgency=0.0,
                posture=Posture.CAUTIOUS,
                uncertainty=1.0,
                rationale="vol_target_long_uninitialized",
            )

        delta = abs(self._target_exposure - float(self._internal.exposure))
        urgency = safe_clip(delta / max(self.max_leverage, 1e-12), 0.0, 1.0)
        posture = Posture.RISK_ON if self._target_exposure > 1e-9 else Posture.CAUTIOUS
        return ActionProposal(
            target_exposure=float(self._target_exposure),
            urgency=float(urgency),
            posture=posture,
            uncertainty=float(self._uncertainty),
            rationale="always_long_vol_target",
        )

    def decision_context(self) -> dict[str, object]:
        return {
            "chosen_action": self._chosen_action,
            "uncertainty_effective": float(self._uncertainty),
            "inferred_mode": "BASELINE_VOL_TARGET_LONG",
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
            "vol_target_long_realized_vol_annual": float(self._realized_vol_annual),
            "vol_target_long_annualization_factor": float(self.annualization_factor),
        }

    def update(self, outcome: Outcome) -> None:
        _ = outcome
