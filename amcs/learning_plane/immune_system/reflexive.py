"""Reflexive immune system with authority over action space and learning focus."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amcs.common.types import ActionName, ImmuneDirective, LearningDirective, Outcome, Posture, RegimeState
from amcs.types.failure_modes import canonicalize_mode


@dataclass
class ReflexiveImmuneConfig:
    no_increase_uncertainty: float = 0.75
    capital_preservation_uncertainty: float = 0.85
    shadow_mode_uncertainty: float = 0.96
    repeated_tail_window: int = 96
    repeated_tail_count: int = 3
    rising_drawdown_window: int = 12
    rising_drawdown_threshold: float = 0.01
    guarded_max_exposure: float = 0.4
    preservation_max_exposure: float = 0.2
    extreme_novelty_threshold: float = 0.95
    low_regime_confidence_threshold: float = 0.45
    quarantine_loss_threshold: float = 0.015
    kill_drawdown_pct: float = 0.2
    wounded_threshold: float = 0.08
    recovery_watermark: float = 0.05
    probation_delay_time: int = 96
    recovery_clean_time: int = 96
    probation_exposure_scale: float = 0.5
    irreversibility_breach_threshold: float = 0.35
    wounded_uncertainty_multiplier: float = 1.15
    probation_uncertainty_multiplier: float = 1.08


class ReflexiveImmuneSystem:
    """Computes high-authority immune and learning directives from risk reflexes."""

    def __init__(self, cfg: ReflexiveImmuneConfig) -> None:
        self.cfg = cfg
        self._drawdown_state: str = "NORMAL"
        self._wounded_calm_steps: int = 0
        self._probation_clean_steps: int = 0
        self._probation_entry_drawdown: float | None = None
        self._last_probation_exit_drawdown: float | None = None
        self._recovery_events: int = 0

    def state_dict(self) -> dict[str, int | float | str | None]:
        return {
            "drawdown_state": str(self._drawdown_state),
            "wounded_calm_steps": int(self._wounded_calm_steps),
            "probation_clean_steps": int(self._probation_clean_steps),
            "probation_entry_drawdown": (
                None
                if self._probation_entry_drawdown is None
                else float(self._probation_entry_drawdown)
            ),
            "last_probation_exit_drawdown": (
                None
                if self._last_probation_exit_drawdown is None
                else float(self._last_probation_exit_drawdown)
            ),
            "recovery_events": int(self._recovery_events),
        }

    def load_state_dict(self, payload: dict[str, int | float | str | None] | None) -> None:
        if not payload:
            return
        self._drawdown_state = str(payload.get("drawdown_state", self._drawdown_state))
        self._wounded_calm_steps = int(payload.get("wounded_calm_steps", self._wounded_calm_steps))
        self._probation_clean_steps = int(payload.get("probation_clean_steps", self._probation_clean_steps))
        probation_entry_dd = payload.get("probation_entry_drawdown", self._probation_entry_drawdown)
        self._probation_entry_drawdown = (
            None if probation_entry_dd is None else float(probation_entry_dd)
        )
        probation_exit_dd = payload.get(
            "last_probation_exit_drawdown",
            self._last_probation_exit_drawdown,
        )
        self._last_probation_exit_drawdown = (
            None if probation_exit_dd is None else float(probation_exit_dd)
        )
        self._recovery_events = int(payload.get("recovery_events", self._recovery_events))

    def _emergency_condition(
        self,
        *,
        u_t: float,
        regime_state: RegimeState,
        recent_outcomes: list[Outcome],
        world_model_calibration: float,
    ) -> bool:
        tail_hits = self._tail_count(recent_outcomes)
        rising_dd = self._drawdown_rising(recent_outcomes)
        return bool(
            u_t >= self.cfg.shadow_mode_uncertainty
            or world_model_calibration > 0.2
            or regime_state.confidence <= self.cfg.low_regime_confidence_threshold
            or (tail_hits >= self.cfg.repeated_tail_count and rising_dd)
        )

    def _advance_recovery_state(
        self,
        *,
        drawdown: float,
        uncertainty: float,
        regime_state: RegimeState,
        recent_outcomes: list[Outcome],
        world_model_calibration: float,
        recent_irreversibility: float,
    ) -> tuple[str, bool]:
        prev_state = self._drawdown_state
        transition = ""
        recovery_event = False
        reentry_hysteresis = max(
            float(self.cfg.rising_drawdown_threshold),
            float(self.cfg.wounded_threshold),
            max(
                0.0,
                float(self.cfg.wounded_threshold) - float(self.cfg.recovery_watermark),
            ),
            1e-6,
        )

        if drawdown >= self.cfg.kill_drawdown_pct or prev_state == "KILLED":
            self._drawdown_state = "KILLED"
            self._wounded_calm_steps = 0
            self._probation_clean_steps = 0
            self._probation_entry_drawdown = None
            self._last_probation_exit_drawdown = None
        else:
            calm_uncertainty = uncertainty < self.cfg.no_increase_uncertainty
            no_irrev_breach = recent_irreversibility < self.cfg.irreversibility_breach_threshold
            no_emergency = not self._emergency_condition(
                u_t=uncertainty,
                regime_state=regime_state,
                recent_outcomes=recent_outcomes,
                world_model_calibration=world_model_calibration,
            )
            calm_step = bool(calm_uncertainty and no_irrev_breach and no_emergency)

            if prev_state == "NORMAL":
                self._wounded_calm_steps = 0
                self._probation_clean_steps = 0
                self._probation_entry_drawdown = None
                if drawdown < self.cfg.wounded_threshold:
                    self._last_probation_exit_drawdown = None
                reentry_breach = True
                if self._last_probation_exit_drawdown is not None:
                    reentry_breach = drawdown >= (
                        float(self._last_probation_exit_drawdown)
                        + reentry_hysteresis
                    )
                if drawdown >= self.cfg.wounded_threshold and reentry_breach:
                    self._drawdown_state = "WOUNDED"
            elif prev_state == "WOUNDED":
                self._probation_clean_steps = 0
                self._probation_entry_drawdown = None
                if calm_step:
                    self._wounded_calm_steps += 1
                else:
                    self._wounded_calm_steps = 0
                if self._wounded_calm_steps >= max(1, int(self.cfg.probation_delay_time)):
                    self._drawdown_state = "PROBATION"
                    self._probation_clean_steps = 0
                    self._probation_entry_drawdown = float(drawdown)
            elif prev_state == "PROBATION":
                if self._probation_entry_drawdown is None:
                    self._probation_entry_drawdown = float(drawdown)
                probation_ref_dd = float(self._probation_entry_drawdown)
                # Accept calm plateaus with bounded drift from probation entry drawdown.
                probation_stable_drawdown = drawdown <= (
                    probation_ref_dd
                    + max(float(self.cfg.rising_drawdown_threshold), 1e-6)
                )
                if calm_step and (
                    drawdown <= self.cfg.recovery_watermark or probation_stable_drawdown
                ):
                    self._probation_clean_steps += 1
                else:
                    self._probation_clean_steps = 0
                if self._probation_clean_steps >= max(1, int(self.cfg.recovery_clean_time)):
                    self._drawdown_state = "NORMAL"
                    self._wounded_calm_steps = 0
                    self._probation_clean_steps = 0
                    self._probation_entry_drawdown = None
                    self._last_probation_exit_drawdown = float(drawdown)
            else:
                # Unknown state fallback.
                self._drawdown_state = "NORMAL"
                self._wounded_calm_steps = 0
                self._probation_clean_steps = 0
                self._probation_entry_drawdown = None
                self._last_probation_exit_drawdown = None

        if self._drawdown_state != prev_state:
            transition = f"{prev_state}->{self._drawdown_state}"
            recovery_event = True
            self._recovery_events += 1
        return transition, recovery_event

    def _recovery_overrides(self) -> tuple[float, float]:
        if self._drawdown_state == "WOUNDED":
            return 0.5, float(self.cfg.wounded_uncertainty_multiplier)
        if self._drawdown_state == "PROBATION":
            p = 0.0
            if self.cfg.recovery_clean_time > 0:
                p = np.clip(self._probation_clean_steps / float(self.cfg.recovery_clean_time), 0.0, 1.0)
            exp_scale = float(
                np.clip(
                    self.cfg.probation_exposure_scale
                    + (1.0 - self.cfg.probation_exposure_scale) * p,
                    0.0,
                    1.0,
                )
            )
            return exp_scale, float(self.cfg.probation_uncertainty_multiplier)
        if self._drawdown_state == "KILLED":
            return 0.0, max(float(self.cfg.wounded_uncertainty_multiplier), 1.0)
        return 1.0, 1.0

    def _tail_count(self, recent_outcomes: list[Outcome]) -> int:
        window = recent_outcomes[-self.cfg.repeated_tail_window :]
        count = 0
        for out in window:
            if out.pnl_delta < -0.01 or out.drawdown > 0.08:
                count += 1
        return count

    def _drawdown_rising(self, recent_outcomes: list[Outcome]) -> bool:
        if len(recent_outcomes) < 3:
            return False
        window = recent_outcomes[-self.cfg.rising_drawdown_window :]
        dd = np.array([o.drawdown for o in window], dtype=float)
        if len(dd) < 3:
            return False
        return float(dd[-1] - dd[0]) >= self.cfg.rising_drawdown_threshold

    def _recent_large_loss(self, recent_outcomes: list[Outcome]) -> bool:
        if not recent_outcomes:
            return False
        window = recent_outcomes[-8:]
        return any(o.pnl_delta <= -self.cfg.quarantine_loss_threshold for o in window)

    def _learning_directive(
        self,
        regime_state: RegimeState,
        allowed: list[ActionName],
        quarantine: bool,
        tail_hits: int,
    ) -> LearningDirective:
        priorities = [regime_state.regime_id]
        if regime_state.transition_entropy > 0.6 and "unstable" not in priorities:
            priorities.append("unstable_transition")

        stress_actions = [a for a in [ActionName.INCREASE, ActionName.MAINTAIN, ActionName.REDUCE] if a not in allowed]
        if not stress_actions:
            stress_actions = [ActionName.INCREASE]

        windows = ["last_64", "last_256"]
        if tail_hits >= self.cfg.repeated_tail_count:
            windows.append("tail_cluster_window")

        return LearningDirective(
            priority_regimes_to_study=priorities,
            actions_to_stress_test=stress_actions,
            data_windows_to_replay=windows,
            quarantine_flag=quarantine,
        )

    def evaluate(
        self,
        z_t: list[float],
        u_t: float,
        regime_state: RegimeState,
        recent_outcomes: list[Outcome],
        world_model_calibration: float,
        failure_mode_probs: dict[str, float] | None = None,
        current_drawdown: float | None = None,
        recent_irreversibility: float = 0.0,
    ) -> ImmuneDirective:
        _ = z_t
        allowed: list[ActionName] = [
            ActionName.INCREASE,
            ActionName.MAINTAIN,
            ActionName.REDUCE,
            ActionName.FLATTEN,
        ]
        max_exposure = 1.0
        posture_override: Posture | None = None
        shadow_mode = False
        risk_budget_multiplier = 1.0
        codes: list[str] = []

        drawdown_now = float(
            current_drawdown
            if current_drawdown is not None
            else (recent_outcomes[-1].drawdown if recent_outcomes else 0.0)
        )
        transition, recovery_event = self._advance_recovery_state(
            drawdown=drawdown_now,
            uncertainty=float(u_t),
            regime_state=regime_state,
            recent_outcomes=recent_outcomes,
            world_model_calibration=world_model_calibration,
            recent_irreversibility=float(recent_irreversibility),
        )
        recovery_exp_scale, recovery_u_mult = self._recovery_overrides()
        u_eff = float(np.clip(float(u_t) * float(recovery_u_mult), 0.0, 1.0))

        if self._drawdown_state == "KILLED":
            learning = self._learning_directive(
                regime_state=regime_state,
                allowed=[ActionName.FLATTEN],
                quarantine=True,
                tail_hits=self._tail_count(recent_outcomes),
            )
            return ImmuneDirective(
                allowed_actions=[ActionName.FLATTEN],
                max_exposure=0.0,
                posture_override=Posture.EMERGENCY,
                shadow_mode=True,
                explanation_code="MAX_DRAWDOWN_KILL",
                risk_budget_multiplier=0.0,
                block_increase=True,
                capital_preservation_triggered=False,
                capital_preservation_metric=u_eff,
                capital_preservation_threshold=float(self.cfg.capital_preservation_uncertainty),
                capital_preservation_throttle_applied=0.0,
                cp_predicate_expr="uncertainty_adjusted >= capital_preservation_uncertainty",
                cp_predicate_value=False,
                cp_metric_used_name="uncertainty_adjusted",
                drawdown_state=self._drawdown_state,
                recovery_transition=transition,
                recovery_event=recovery_event,
                recovery_exploration_scale=0.0,
                recovery_uncertainty_multiplier=float(recovery_u_mult),
                learning_directive=learning,
            )

        tail_hits = self._tail_count(recent_outcomes)
        rising_dd = self._drawdown_rising(recent_outcomes)
        failure_mode_probs = {canonicalize_mode(k): float(v) for k, v in (failure_mode_probs or {}).items()}
        cp_metric_name = "uncertainty_adjusted" if recovery_u_mult > 1.0 else "uncertainty"
        cp_predicate_expr = f"{cp_metric_name} >= capital_preservation_uncertainty"
        cp_threshold = float(self.cfg.capital_preservation_uncertainty)
        cp_metric = float(u_eff)
        cp_predicate_value = bool(cp_metric >= cp_threshold)
        cp_triggered = bool(cp_predicate_value)
        cp_throttle_applied = 1.0

        liq_cascade_prob = float(
            failure_mode_probs.get("LIQUIDITY_CASCADE", 0.0)
            + failure_mode_probs.get("LIQUIDITY_CLIFF", 0.0)
            + failure_mode_probs.get("CASCADE", 0.0)
        )
        whipsaw_prob = float(failure_mode_probs.get("WHIPSAW", 0.0))
        vol_shock_prob = float(
            failure_mode_probs.get("VOL_SHOCK", 0.0) + failure_mode_probs.get("VOL_SPIKE", 0.0)
        )

        if liq_cascade_prob >= 0.35:
            allowed = [a for a in allowed if a != ActionName.INCREASE]
            max_exposure = min(max_exposure, self.cfg.preservation_max_exposure)
            risk_budget_multiplier *= 0.6
            codes.append("MODE_LIQUIDITY_CASCADE_GUARD")
        elif vol_shock_prob >= 0.45:
            allowed = [a for a in allowed if a != ActionName.INCREASE]
            max_exposure = min(max_exposure, self.cfg.guarded_max_exposure)
            risk_budget_multiplier *= 0.75
            codes.append("MODE_VOL_SHOCK_GUARD")
        elif whipsaw_prob >= 0.50:
            max_exposure = min(max_exposure, self.cfg.guarded_max_exposure)
            risk_budget_multiplier *= 0.85
            codes.append("MODE_WHIPSAW_CHURN_GUARD")

        if regime_state.transition_entropy > 0.55:
            allowed = [a for a in allowed if a != ActionName.INCREASE]
            max_exposure = min(max_exposure, self.cfg.guarded_max_exposure)
            risk_budget_multiplier *= 0.8
            codes.append("REGIME_UNSTABLE")

        if world_model_calibration > 0.18:
            allowed = [a for a in allowed if a != ActionName.INCREASE]
            max_exposure = min(max_exposure, self.cfg.guarded_max_exposure)
            risk_budget_multiplier *= 0.75
            codes.append("CALIBRATION_DRIFT_GUARD")

        if u_eff >= self.cfg.no_increase_uncertainty:
            allowed = [a for a in allowed if a != ActionName.INCREASE]
            max_exposure = min(max_exposure, self.cfg.guarded_max_exposure)
            risk_budget_multiplier *= 0.7
            codes.append("UNCERTAINTY_NO_INCREASE")

        if cp_predicate_value:
            posture_override = Posture.CAPITAL_PRESERVATION
            max_exposure = min(max_exposure, self.cfg.preservation_max_exposure)
            allowed = [a for a in allowed if a in {ActionName.MAINTAIN, ActionName.REDUCE, ActionName.FLATTEN}]
            cp_throttle_applied = 0.5
            risk_budget_multiplier *= cp_throttle_applied
            codes.append("CAPITAL_PRESERVATION")

        if (
            u_eff >= self.cfg.shadow_mode_uncertainty
            or (tail_hits >= self.cfg.repeated_tail_count and rising_dd and world_model_calibration > 0.2)
        ):
            posture_override = Posture.CAPITAL_PRESERVATION
            shadow_mode = True
            max_exposure = 0.0
            allowed = [ActionName.FLATTEN]
            risk_budget_multiplier = 0.0
            codes.append("SHADOW_MODE")

        quarantine = bool(
            u_eff >= self.cfg.extreme_novelty_threshold
            and regime_state.confidence <= self.cfg.low_regime_confidence_threshold
            and self._recent_large_loss(recent_outcomes)
        )
        if quarantine:
            codes.append("LEARNING_QUARANTINE")

        if not codes:
            codes.append("NOMINAL")

        max_exposure = float(np.clip(max_exposure * recovery_exp_scale, 0.0, 1.0))
        if self._drawdown_state == "WOUNDED":
            codes.append("RECOVERY_WOUNDED")
        elif self._drawdown_state == "PROBATION":
            codes.append("RECOVERY_PROBATION")
        if transition:
            codes.append(f"RECOVERY_TRANSITION:{transition}")

        learning = self._learning_directive(
            regime_state=regime_state,
            allowed=allowed,
            quarantine=quarantine,
            tail_hits=tail_hits,
        )

        return ImmuneDirective(
            allowed_actions=allowed,
            max_exposure=max_exposure,
            posture_override=posture_override,
            shadow_mode=shadow_mode,
            explanation_code="+".join(codes),
            risk_budget_multiplier=float(np.clip(risk_budget_multiplier, 0.0, 1.0)),
            block_increase=ActionName.INCREASE not in allowed,
            capital_preservation_triggered=cp_triggered,
            capital_preservation_metric=cp_metric,
            capital_preservation_threshold=cp_threshold,
            capital_preservation_throttle_applied=float(cp_throttle_applied),
            cp_predicate_expr=cp_predicate_expr,
            cp_predicate_value=cp_predicate_value,
            cp_metric_used_name=cp_metric_name,
            drawdown_state=self._drawdown_state,
            recovery_transition=transition,
            recovery_event=recovery_event,
            recovery_exploration_scale=float(recovery_exp_scale),
            recovery_uncertainty_multiplier=float(recovery_u_mult),
            learning_directive=learning,
        )
