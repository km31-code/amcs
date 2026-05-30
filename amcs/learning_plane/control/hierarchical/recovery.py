"""Post-damage recovery controller.

Config is bound once at startup and validated loudly. The controller never
overrides constitution or immune hard constraints; it only emits bounded
recovery directives and diagnostics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from amcs.common.types import RecoveryDirective


MISSING_RECOVERY_MSG = (
    "Missing recovery config section. Add recovery:{enabled:true,...} to config YAML."
)


@dataclass
class RecoveryBoundConfig:
    enabled: bool
    max_drawdown_recovery_threshold: float
    max_uncertainty: float
    max_irreversibility: float
    min_regime_confidence: float
    cooldown_steps: int
    target_exposure_cap: float
    ramp_rate: float


@dataclass
class _RecoveryState:
    active: bool = False
    cap_progress: float = 0.0
    last_immune_step: int = -1
    last_drawdown_step: int = -1
    drawdown_episode_start: int | None = None
    drawdown_episode_open: bool = False
    drawdown_episode_count: int = 0
    drawdown_recovered_count: int = 0
    activation_count: int = 0
    time_to_recovery_steps: list[int] | None = None
    safe_streak: int = 0
    last_reason: str = "DISABLED"

    def __post_init__(self) -> None:
        if self.time_to_recovery_steps is None:
            self.time_to_recovery_steps = []


class RecoveryController:
    """Config-driven controller that re-enables bounded risk after damage stabilizes."""

    def __init__(self, config: Any) -> None:
        self.cfg = self._bind_config(config)
        self._state = _RecoveryState()

    @staticmethod
    def _pick(config: Any, names: tuple[str, ...]) -> Any:
        for name in names:
            if hasattr(config, name):
                return getattr(config, name)
            if isinstance(config, dict) and name in config:
                return config[name]
        raise ValueError(MISSING_RECOVERY_MSG)

    def _bind_config(self, config: Any) -> RecoveryBoundConfig:
        bound = RecoveryBoundConfig(
            enabled=bool(self._pick(config, ("enabled", "recovery_enabled"))),
            max_drawdown_recovery_threshold=float(
                self._pick(
                    config,
                    (
                        "max_drawdown_recovery_threshold",
                        "recovery_max_drawdown_recovery_threshold",
                    ),
                )
            ),
            max_uncertainty=float(
                self._pick(config, ("max_uncertainty", "recovery_max_uncertainty"))
            ),
            max_irreversibility=float(
                self._pick(config, ("max_irreversibility", "recovery_max_irreversibility"))
            ),
            min_regime_confidence=float(
                self._pick(
                    config, ("min_regime_confidence", "recovery_min_regime_confidence")
                )
            ),
            cooldown_steps=int(self._pick(config, ("cooldown_steps", "recovery_cooldown_steps"))),
            target_exposure_cap=float(
                self._pick(
                    config, ("target_exposure_cap", "recovery_target_exposure_cap")
                )
            ),
            ramp_rate=float(self._pick(config, ("ramp_rate", "recovery_ramp_rate"))),
        )
        if bound.enabled and bound.target_exposure_cap <= 0.0:
            raise ValueError(
                "Recovery enabled but target_exposure_cap <= 0. Set recovery.target_exposure_cap > 0."
            )
        if bound.enabled and bound.ramp_rate <= 0.0:
            raise ValueError(
                "Recovery enabled but ramp_rate <= 0. Set recovery.ramp_rate > 0."
            )
        return bound

    def evaluate(
        self,
        equity_curve: list[float],
        exposure: float,
        uncertainty: float,
        regime_confidence: float,
        irreversibility_prob: float,
        binding_gate: str,
        time_index: int,
    ) -> RecoveryDirective:
        gate = str(binding_gate or "NONE").upper()
        if gate == "IMMUNE_THROTTLE":
            self._state.last_immune_step = int(time_index)

        eq = np.asarray(equity_curve, dtype=float)
        if eq.size == 0:
            peak = 1.0
            dd = 0.0
        else:
            cur = float(eq[-1])
            peak = float(np.max(eq))
            dd = float((peak - cur) / max(peak, 1e-12))

        in_drawdown_zone = dd > self.cfg.max_drawdown_recovery_threshold
        if in_drawdown_zone:
            self._state.last_drawdown_step = int(time_index)
            if not self._state.drawdown_episode_open:
                self._state.drawdown_episode_open = True
                self._state.drawdown_episode_start = int(time_index)
                self._state.drawdown_episode_count += 1

        time_since_last_drawdown = (
            int(time_index - self._state.last_drawdown_step)
            if self._state.last_drawdown_step >= 0
            else int(time_index + 1)
        )
        time_since_last_immune = (
            int(time_index - self._state.last_immune_step)
            if self._state.last_immune_step >= 0
            else int(time_index + 1)
        )

        cond_drawdown = dd <= self.cfg.max_drawdown_recovery_threshold
        cond_uncertainty = float(uncertainty) <= self.cfg.max_uncertainty
        cond_irrev = float(irreversibility_prob) <= self.cfg.max_irreversibility
        cond_regime = float(regime_confidence) >= self.cfg.min_regime_confidence
        cond_gate = gate == "NONE"
        cond_cooldown = time_since_last_immune >= self.cfg.cooldown_steps

        safe_conditions = bool(cond_drawdown and cond_uncertainty and cond_irrev and cond_regime and cond_gate)
        if safe_conditions:
            self._state.safe_streak += 1
        else:
            self._state.safe_streak = 0

        eligible = bool(self.cfg.enabled and safe_conditions and cond_cooldown)
        if not self.cfg.enabled:
            self._state.active = False
            self._state.last_reason = "RECOVERY_DISABLED"
            return RecoveryDirective(
                recovery_active=False,
                target_exposure_cap=0.0,
                ramp_rate=self.cfg.ramp_rate,
                learning_reenabled=False,
                reason_code=self._state.last_reason,
            )

        if eligible:
            if not self._state.active:
                self._state.activation_count += 1
                if self._state.drawdown_episode_open and self._state.drawdown_episode_start is not None:
                    self._state.drawdown_recovered_count += 1
                    self._state.time_to_recovery_steps.append(
                        int(time_index - self._state.drawdown_episode_start)
                    )
                    self._state.drawdown_episode_open = False
                    self._state.drawdown_episode_start = None
            self._state.active = True
            start_cap = max(float(abs(exposure)), self._state.cap_progress)
            self._state.cap_progress = float(
                min(self.cfg.target_exposure_cap, start_cap + self.cfg.ramp_rate)
            )
            self._state.last_reason = "RECOVERY_ACTIVE"
            return RecoveryDirective(
                recovery_active=True,
                target_exposure_cap=float(self._state.cap_progress),
                ramp_rate=self.cfg.ramp_rate,
                learning_reenabled=True,
                reason_code=self._state.last_reason,
            )

        self._state.active = False
        self._state.cap_progress = float(min(self.cfg.target_exposure_cap, max(0.0, abs(exposure))))
        if not cond_drawdown:
            reason = "RECOVERY_BLOCK_DRAWDOWN"
        elif not cond_uncertainty:
            reason = "RECOVERY_BLOCK_UNCERTAINTY"
        elif not cond_irrev:
            reason = "RECOVERY_BLOCK_IRREVERSIBILITY"
        elif not cond_regime:
            reason = "RECOVERY_BLOCK_REGIME_CONFIDENCE"
        elif not cond_gate:
            reason = "RECOVERY_BLOCK_BINDING_GATE"
        elif not cond_cooldown:
            reason = "RECOVERY_BLOCK_COOLDOWN"
        else:
            reason = "RECOVERY_BLOCK_OTHER"
        self._state.last_reason = reason
        return RecoveryDirective(
            recovery_active=False,
            target_exposure_cap=float(self.cfg.target_exposure_cap),
            ramp_rate=self.cfg.ramp_rate,
            learning_reenabled=False,
            reason_code=reason,
        )

    def diagnostics(self, equity_curve: list[float], time_index: int) -> dict[str, float | int | bool]:
        eq = np.asarray(equity_curve, dtype=float)
        if eq.size == 0:
            peak = 1.0
            dd = 0.0
        else:
            cur = float(eq[-1])
            peak = float(np.max(eq))
            dd = float((peak - cur) / max(peak, 1e-12))
        time_since_last_drawdown = (
            int(time_index - self._state.last_drawdown_step)
            if self._state.last_drawdown_step >= 0
            else int(time_index + 1)
        )
        time_since_last_immune = (
            int(time_index - self._state.last_immune_step)
            if self._state.last_immune_step >= 0
            else int(time_index + 1)
        )
        mean_ttr = (
            float(np.mean(self._state.time_to_recovery_steps))
            if self._state.time_to_recovery_steps
            else float("nan")
        )
        recurrence = (
            float(
                max(0, self._state.drawdown_episode_count - self._state.drawdown_recovered_count)
                / max(1, self._state.drawdown_episode_count)
            )
            if self._state.drawdown_episode_count > 0
            else 0.0
        )
        cooldown_remaining = max(0, int(self.cfg.cooldown_steps) - time_since_last_immune)
        return {
            "recovery_enabled": bool(self.cfg.enabled),
            "peak_equity": float(peak),
            "drawdown_from_peak": float(dd),
            "time_since_last_drawdown": time_since_last_drawdown,
            "time_since_last_immune": time_since_last_immune,
            "recovery_safe_streak": int(self._state.safe_streak),
            "recovery_cooldown_remaining": int(cooldown_remaining),
            "recovery_activation_count": int(self._state.activation_count),
            "mean_time_to_recovery": mean_ttr,
            "drawdown_recurrence_rate": recurrence,
            "drawdown_episode_count": int(self._state.drawdown_episode_count),
            "drawdown_recovered_count": int(self._state.drawdown_recovered_count),
            "last_immune_step": int(self._state.last_immune_step),
        }

    def state_dict(self) -> dict[str, Any]:
        return {
            "cfg": asdict(self.cfg),
            "state": asdict(self._state),
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if not payload:
            return
        state = payload.get("state", payload)
        for k, v in state.items():
            if hasattr(self._state, k):
                setattr(self._state, k, v)

