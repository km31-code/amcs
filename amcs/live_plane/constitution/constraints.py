"""Constitution layer: non-negotiable hard constraints."""

from __future__ import annotations

from dataclasses import dataclass

from amcs.common.config import ConstitutionConfig
from amcs.common.math import safe_clip
from amcs.common.types import ActionName, ActionProposal, ConstitutionDecision, ImmuneSignal, InternalState, Observation, Posture
from amcs.live_plane.constitution.kill_switch import should_kill_switch
from amcs.live_plane.constitution.posture import strictest_posture


@dataclass
class ConstitutionLayer:
    """Enforces hard risk constraints outside learned components."""

    cfg: ConstitutionConfig

    def apply(
        self,
        proposal: ActionProposal,
        observation: Observation,
        internal: InternalState,
        immune_signal: ImmuneSignal,
        drawdown_velocity: float,
        daily_loss_pct: float,
    ) -> ConstitutionDecision:
        reason_codes: list[str] = []
        target = float(proposal.target_exposure)
        posture = proposal.posture
        current_exposure = float(internal.exposure)

        def _inferred_action(curr: float, nxt: float) -> ActionName:
            eps = 1e-8
            if abs(nxt) <= eps:
                return ActionName.FLATTEN
            if abs(nxt) > abs(curr) + eps:
                return ActionName.INCREASE
            if abs(nxt) < abs(curr) - eps:
                return ActionName.REDUCE
            return ActionName.MAINTAIN

        def _coerce_to_allowed(curr: float, allowed: set[str]) -> float:
            if ActionName.FLATTEN.value in allowed:
                return 0.0
            if ActionName.REDUCE.value in allowed:
                return curr * 0.5
            if ActionName.MAINTAIN.value in allowed:
                return curr
            return 0.0

        if abs(target) > self.cfg.max_abs_exposure:
            target = safe_clip(target, -self.cfg.max_abs_exposure, self.cfg.max_abs_exposure)
            reason_codes.append("MAX_ABS_EXPOSURE")

        kill = should_kill_switch(
            drawdown=internal.drawdown,
            max_drawdown_pct=self.cfg.max_drawdown_pct,
            already_engaged=internal.kill_switch_engaged,
        )
        shadow_mode = immune_signal.shadow_mode

        if kill:
            target = 0.0
            posture = Posture.EMERGENCY
            reason_codes.append("KILL_SWITCH")

        if daily_loss_pct >= self.cfg.max_daily_loss_pct:
            target = 0.0
            posture = strictest_posture(posture, Posture.RISK_OFF)
            reason_codes.append("MAX_DAILY_LOSS")

        if drawdown_velocity >= self.cfg.drawdown_velocity_limit:
            target *= 0.5
            posture = strictest_posture(posture, Posture.CAUTIOUS)
            reason_codes.append("DRAWDOWN_VELOCITY")

        if observation.liquidity_proxy >= self.cfg.liquidity_danger_threshold:
            target *= 0.5
            posture = strictest_posture(posture, Posture.CAUTIOUS)
            reason_codes.append("LIQUIDITY_DANGER")

        if (
            immune_signal.novelty_score >= self.cfg.novelty_emergency_threshold
            and internal.drawdown >= self.cfg.emergency_drawdown_rising_threshold
        ):
            target = 0.0
            posture = strictest_posture(posture, Posture.EMERGENCY)
            reason_codes.append("NOVELTY_PLUS_DRAWDOWN")

        if immune_signal.calibration_drift >= self.cfg.drift_emergency_threshold:
            target *= 0.5
            posture = strictest_posture(posture, Posture.CAUTIOUS)
            reason_codes.append("CALIBRATION_DRIFT")

        if immune_signal.irreversibility_probability > self.cfg.max_irreversible_prob:
            if abs(current_exposure) > 0.05:
                target = current_exposure * 0.5
            else:
                target = 0.0
            posture = strictest_posture(posture, Posture.CAPITAL_PRESERVATION)
            reason_codes.append("IRREVERSIBLE_STATE_AVOIDANCE")

        if immune_signal.allowed_actions is not None:
            allowed = {getattr(a, "value", str(a)) for a in immune_signal.allowed_actions}
            action_name = _inferred_action(current_exposure, target).value
            if action_name not in allowed:
                target = _coerce_to_allowed(current_exposure, allowed)
                reason_codes.append("IMMUNE_ACTION_SET")

        if immune_signal.block_increase and abs(target) > abs(current_exposure) + 1e-8:
            target = current_exposure
            reason_codes.append("IMMUNE_NO_INCREASE")

        if immune_signal.uncertainty_critical and abs(target) > abs(current_exposure) + 1e-8:
            target = current_exposure
            reason_codes.append("UNCERTAINTY_VETO")

        if immune_signal.max_exposure is not None and immune_signal.max_exposure >= 0:
            if abs(target) > immune_signal.max_exposure:
                target = safe_clip(target, -immune_signal.max_exposure, immune_signal.max_exposure)
                reason_codes.append("IMMUNE_MAX_EXPOSURE")

        if immune_signal.posture_override is not None:
            posture = immune_signal.posture_override
            reason_codes.append("IMMUNE_POSTURE_OVERRIDE")

        if immune_signal.novelty_score >= self.cfg.shadow_mode_novelty_threshold or shadow_mode:
            target = 0.0
            posture = strictest_posture(posture, Posture.SHADOW)
            reason_codes.append("SHADOW_MODE")
            shadow_mode = True

        target *= immune_signal.throttle
        target = safe_clip(target, -self.cfg.max_abs_exposure, self.cfg.max_abs_exposure)

        overridden = len(reason_codes) > 0 or (target != proposal.target_exposure)
        return ConstitutionDecision(
            final_target_exposure=target,
            final_posture=posture,
            reason_codes=reason_codes,
            overridden=overridden,
            kill_switch_engaged=kill,
            shadow_mode=shadow_mode,
        )
