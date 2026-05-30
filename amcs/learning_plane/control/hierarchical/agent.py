"""Candidate AMCS agent with regime identity, failure-mode imagination, and reflexive governance."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np

from amcs.common.logging import get_logger
from amcs.common.types import (
    ActionName,
    ActionProposal,
    FailureModeLabel,
    ImmuneDirective,
    ImmuneSignal,
    InternalState,
    LearningDirective,
    Observation,
    Outcome,
    Posture,
    RecoveryDirective,
    RegimeState,
)
from amcs.learning_plane.control.hierarchical.allocator import Allocator
from amcs.learning_plane.control.hierarchical.alpha import (
    AlphaAdvisor,
    AlphaAdvisorConfig,
    AlphaSnapshot,
)
from amcs.learning_plane.control.hierarchical.executor import Executor
from amcs.learning_plane.control.hierarchical.memory import ScarTissueMemory
from amcs.learning_plane.control.hierarchical.recovery import RecoveryController
from amcs.learning_plane.control.hierarchical.tactician import Tactician
from amcs.learning_plane.evaluation.learning_focus import build_learning_response
from amcs.learning_plane.immune_system.detectors import CalibrationDriftTracker, NoveltyDetector
from amcs.learning_plane.immune_system.gating import throttle_from_immune
from amcs.learning_plane.immune_system.reflexive import ReflexiveImmuneConfig, ReflexiveImmuneSystem
from amcs.learning_plane.memory.priors import PriorShapingConfig
from amcs.learning_plane.memory.scar_profiles import scar_profile_to_dict
from amcs.learning_plane.perception.failure_mode_head import FailureModeHead
from amcs.learning_plane.perception.regime import RegimeInferencer, RegimeInferencerConfig
from amcs.learning_plane.perception.uncertainty import distance_uncertainty
from amcs.learning_plane.world_model.simulation import CounterfactualWorldModel
from amcs.live_plane.decision.interfaces import DecisionAgent
from amcs.types.failure_modes import canonicalize_mode


LOGGER = get_logger(__name__)


@dataclass
class CandidateRuntimeConfig:
    latent_dim: int = 16
    signal_scale: float = 4.0
    executor_max_step: float = 0.25
    uncertainty_baseline: float = 0.2
    seed: int = 42

    counterfactual_horizon: int = 12
    counterfactual_samples: int = 32
    tail_drawdown_threshold: float = 0.04

    tail_risk_weight: float = 1.0
    uncertainty_weight: float = 0.8
    opportunity_weight: float = 0.35
    irreversibility_weight: float = 1.2
    irreversible_prob_threshold: float = 0.35
    reversibility_floor: float = 0.4
    failure_mode_weights: dict[str, float] | None = None

    u_critical: float = 0.85
    min_confidence_to_increase: float = 0.6
    uncertainty_decay_power: float = 1.5
    alpha_enabled: bool = False
    alpha_trend_ema_slow_steps: int = 288
    alpha_trend_smoothing: float = 0.2
    alpha_carry_smoothing: float = 0.2
    alpha_mean_reversion_window_steps: int = 288
    alpha_chop_window_steps: int = 288
    alpha_downside_window_steps: int = 288
    alpha_downside_confidence_power: float = 1.5
    alpha_skew_window_steps: int = 288
    alpha_skew_asymmetry_enabled: bool = True
    alpha_vol_risk_premia_enabled: bool = True
    alpha_vol_risk_short_window_steps: int = 288
    alpha_vol_risk_long_window_steps: int = 2016
    alpha_funding_pressure_window_steps: int = 2016
    alpha_funding_pressure_persistence_steps: int = 288
    alpha_funding_pressure_enabled: bool = True
    alpha_vol_median_window_steps: int = 288
    alpha_vol_rise_lookback_steps: int = 12
    alpha_vol_filter_floor: float = 0.3
    alpha_trend_weight: float = 0.5
    alpha_carry_weight: float = 0.3
    alpha_vol_weight: float = 0.2
    alpha_mean_reversion_weight: float = 0.0
    alpha_chop_weight: float = 0.0
    alpha_downside_volatility_weight: float = 0.0
    alpha_skew_asymmetry_weight: float = 0.0
    alpha_vol_risk_premia_weight: float = 0.0
    alpha_funding_pressure_weight: float = 0.0
    alpha_maturation_enabled: bool = False

    memory_penalty_weight: float = 0.5
    memory_lineage_glob: str | None = "artifacts/*/base/candidate_amcs/lineage.jsonl"
    memory_similarity_threshold: float = 0.55
    memory_top_k: int = 5
    memory_prior_similarity_threshold: float = 0.55
    memory_prior_failure_mode_blend: float = 0.5
    memory_prior_tail_penalty_scale: float = 0.45
    memory_prior_irreversibility_scale: float = 0.7
    memory_prior_uncertainty_alpha: float = 0.5
    memory_prior_mode_context_weight: float = 0.35
    memory_prior_decay_weight_scale: float = 0.25
    v4_enable_memory_retrieval_priors: bool = False

    num_regimes: int = 5
    regime_temperature: float = 2.0

    no_increase_uncertainty: float = 0.75
    capital_preservation_uncertainty: float = 0.85
    shadow_mode_uncertainty: float = 0.96
    immune_throttle_start: float = 0.6
    immune_throttle_full: float = 0.95
    repeated_tail_window: int = 96
    repeated_tail_count: int = 3
    rising_drawdown_window: int = 12
    rising_drawdown_threshold: float = 0.01
    extreme_novelty_threshold: float = 0.95
    low_regime_confidence_threshold: float = 0.45
    quarantine_loss_threshold: float = 0.015
    max_drawdown_pct: float = 0.2
    max_irreversible_prob: float = 0.35

    # Drawdown recovery doctrine.
    recovery_wounded_threshold: float = 0.08
    recovery_watermark: float = 0.05
    recovery_probation_delay_time: int = 96
    recovery_clean_time: int = 96
    recovery_probation_exposure_scale: float = 0.5
    recovery_enabled: bool = False
    recovery_max_drawdown_recovery_threshold: float = 0.12
    recovery_max_uncertainty: float = 0.20
    recovery_max_irreversibility: float = 0.05
    recovery_min_regime_confidence: float = 0.60
    recovery_cooldown_steps: int = 500
    recovery_target_exposure_cap: float = 0.06
    recovery_ramp_rate: float = 0.002
    max_abs_exposure: float = 1.0

    # Optional bounded exploration budget (diagnostic only).
    exploration_budget_enabled: bool = False
    exploration_max_exposure: float = 0.08
    exploration_u_low: float = 0.12
    exploration_min_regime_confidence: float = 0.65
    exploration_max_irreversibility: float = 0.12
    exploration_require_nominal_immune: bool = True
    exploration_revoke_on_immune_trigger: bool = True
    exploration_single_shot: bool = True

    # Hierarchy v4: trajectory tactician + pacing executor.
    v4_enable_hierarchy_trajectory: bool = False
    trajectory_horizon: int = 6
    trajectory_smooth_factor: float = 0.65
    executor_pause_liquidity: float = 0.9

    # Offline self-repair package (trained between runs only).
    v4_enable_self_repair: bool = False
    self_repair_package_path: str | None = None

    # v5 developmental upgrades (all opt-in via config).
    v5_enable_failure_mode_differentiation: bool = False
    v5_enable_learning_value: bool = False
    v5_enable_opportunity_cost: bool = False
    v5_enable_scar_decay: bool = False
    v5_disable_failure_modes: bool = False
    v5_disable_learning_value: bool = False
    v5_disable_opportunity_cost: bool = False
    v5_disable_scar_decay: bool = False

    learning_value_beta: float = 0.12
    learning_value_safe_u: float = 0.45
    learning_value_safe_irreversibility: float = 0.15
    opportunity_cost_weight: float = 0.18
    calm_horizon_multiplier: int = 3

    scar_decay_lambda_time: float = 0.04
    scar_decay_lambda_heal: float = 0.25
    scar_decay_min_weight: float = 0.08


class CandidateAMCSAgent(DecisionAgent):
    """Regime-aware, failure-mode-aware AMCS candidate controller."""

    _throttle_log_emitted: bool = False
    _recovery_log_emitted: bool = False

    def __init__(self, cfg: CandidateRuntimeConfig) -> None:
        self.name = "candidate_amcs"
        self.cfg = cfg

        if not CandidateAMCSAgent._throttle_log_emitted:
            LOGGER.info(
                "IMMUNE throttle thresholds: start=%.4f full=%.4f (from config)",
                float(cfg.immune_throttle_start),
                float(cfg.immune_throttle_full),
            )
            CandidateAMCSAgent._throttle_log_emitted = True
        if not CandidateAMCSAgent._recovery_log_emitted:
            LOGGER.info(
                (
                    "RECOVERY config: enabled=%s cap=%.4f ramp=%.4f cooldown=%d "
                    "dd_thr=%.4f u_max=%.4f irr_max=%.4f conf_min=%.4f"
                ),
                bool(cfg.recovery_enabled),
                float(cfg.recovery_target_exposure_cap),
                float(cfg.recovery_ramp_rate),
                int(cfg.recovery_cooldown_steps),
                float(cfg.recovery_max_drawdown_recovery_threshold),
                float(cfg.recovery_max_uncertainty),
                float(cfg.recovery_max_irreversibility),
                float(cfg.recovery_min_regime_confidence),
            )
            CandidateAMCSAgent._recovery_log_emitted = True

        self._obs: Observation | None = None
        self._internal: InternalState | None = None
        self._latent: list[float] = [0.0] * cfg.latent_dim
        self._uncertainty: float = cfg.uncertainty_baseline
        self._proposal: ActionProposal = ActionProposal(
            target_exposure=0.0,
            urgency=0.0,
            posture=Posture.CAUTIOUS,
            uncertainty=cfg.uncertainty_baseline,
            rationale="bootstrap",
        )

        self.tactician = Tactician(
            signal_scale=cfg.signal_scale,
            trajectory_horizon=cfg.trajectory_horizon,
            smooth_factor=cfg.trajectory_smooth_factor,
        )
        self.executor = Executor(
            max_step=cfg.executor_max_step,
            pause_liquidity=cfg.executor_pause_liquidity,
        )
        self.allocator = Allocator(
            min_budget=0.0,
            tail_risk_weight=cfg.tail_risk_weight,
            uncertainty_weight=cfg.uncertainty_weight,
            opportunity_weight=cfg.opportunity_weight,
            irreversibility_weight=cfg.irreversibility_weight,
            irreversible_prob_threshold=cfg.irreversible_prob_threshold,
            reversibility_floor=cfg.reversibility_floor,
            failure_mode_weights=cfg.failure_mode_weights,
            u_critical=cfg.u_critical,
            min_confidence_to_increase=cfg.min_confidence_to_increase,
            v5_enable_failure_mode_differentiation=cfg.v5_enable_failure_mode_differentiation,
            v5_enable_learning_value=cfg.v5_enable_learning_value,
            v5_enable_opportunity_cost=cfg.v5_enable_opportunity_cost,
            v5_disable_failure_modes=cfg.v5_disable_failure_modes,
            v5_disable_learning_value=cfg.v5_disable_learning_value,
            v5_disable_opportunity_cost=cfg.v5_disable_opportunity_cost,
            learning_value_beta=cfg.learning_value_beta,
            learning_value_safe_u=cfg.learning_value_safe_u,
            learning_value_safe_irreversibility=cfg.learning_value_safe_irreversibility,
            opportunity_cost_weight=cfg.opportunity_cost_weight,
            calm_horizon_multiplier=cfg.calm_horizon_multiplier,
        )

        self.world_model = CounterfactualWorldModel(
            tail_drawdown_threshold=cfg.tail_drawdown_threshold,
            base_seed=cfg.seed,
        )
        self.memory = ScarTissueMemory(penalty_weight=cfg.memory_penalty_weight)
        self.memory.set_decay_config(
            lambda_time=cfg.scar_decay_lambda_time,
            lambda_heal=cfg.scar_decay_lambda_heal,
            min_weight=cfg.scar_decay_min_weight,
            disabled=(not cfg.v5_enable_scar_decay) or cfg.v5_disable_scar_decay,
        )
        if cfg.memory_lineage_glob:
            self.memory.load_from_lineage_glob(cfg.memory_lineage_glob)
        self.memory_prior_cfg = PriorShapingConfig(
            similarity_threshold=cfg.memory_prior_similarity_threshold,
            failure_mode_blend=cfg.memory_prior_failure_mode_blend,
            action_tail_penalty_scale=cfg.memory_prior_tail_penalty_scale,
            action_irreversibility_scale=cfg.memory_prior_irreversibility_scale,
            uncertainty_alpha=cfg.memory_prior_uncertainty_alpha,
            mode_context_weight=cfg.memory_prior_mode_context_weight,
            scar_decay_weight_scale=cfg.memory_prior_decay_weight_scale,
        )
        self._self_repair_calibration: dict[str, Any] | None = None
        self._self_repair_calibration_quality: float = 0.0
        if cfg.v4_enable_self_repair and cfg.self_repair_package_path:
            path = Path(cfg.self_repair_package_path)
            if path.exists():
                try:
                    self._self_repair_calibration = json.loads(path.read_text(encoding="utf-8"))
                    tail = self._self_repair_calibration.get("tail", {}) if isinstance(self._self_repair_calibration, dict) else {}
                    irr = self._self_repair_calibration.get("irreversibility", {}) if isinstance(self._self_repair_calibration, dict) else {}
                    tail_pre = float((tail.get("metrics_pre", {}) or {}).get("binary_reliability_error", 0.0))
                    tail_post = float((tail.get("metrics_post", {}) or {}).get("binary_reliability_error", tail_pre))
                    irr_pre = float((irr.get("metrics_pre", {}) or {}).get("binary_reliability_error", 0.0))
                    irr_post = float((irr.get("metrics_post", {}) or {}).get("binary_reliability_error", irr_pre))
                    gain = max(0.0, tail_pre - tail_post) + max(0.0, irr_pre - irr_post)
                    self._self_repair_calibration_quality = float(np.clip(gain, 0.0, 1.0))
                    self.memory.set_calibration_quality(self._self_repair_calibration_quality)
                except Exception:
                    self._self_repair_calibration = None
                    self._self_repair_calibration_quality = 0.0

        self.failure_mode_head = FailureModeHead()
        self.alpha_advisor = AlphaAdvisor(
            AlphaAdvisorConfig(
                enabled=bool(cfg.alpha_enabled),
                maturation_enabled=bool(cfg.alpha_maturation_enabled),
                trend_ema_slow_steps=int(cfg.alpha_trend_ema_slow_steps),
                trend_smoothing=float(cfg.alpha_trend_smoothing),
                carry_smoothing=float(cfg.alpha_carry_smoothing),
                mean_reversion_window_steps=int(cfg.alpha_mean_reversion_window_steps),
                chop_window_steps=int(cfg.alpha_chop_window_steps),
                downside_window_steps=int(cfg.alpha_downside_window_steps),
                downside_confidence_power=float(cfg.alpha_downside_confidence_power),
                skew_window_steps=int(cfg.alpha_skew_window_steps),
                skew_asymmetry_enabled=bool(cfg.alpha_skew_asymmetry_enabled),
                vol_risk_premia_enabled=bool(cfg.alpha_vol_risk_premia_enabled),
                vol_risk_short_window_steps=int(cfg.alpha_vol_risk_short_window_steps),
                vol_risk_long_window_steps=int(cfg.alpha_vol_risk_long_window_steps),
                funding_pressure_window_steps=int(cfg.alpha_funding_pressure_window_steps),
                funding_pressure_persistence_steps=int(
                    cfg.alpha_funding_pressure_persistence_steps
                ),
                funding_pressure_enabled=bool(cfg.alpha_funding_pressure_enabled),
                vol_median_window_steps=int(cfg.alpha_vol_median_window_steps),
                vol_rise_lookback_steps=int(cfg.alpha_vol_rise_lookback_steps),
                vol_filter_floor=float(cfg.alpha_vol_filter_floor),
                trend_weight=float(cfg.alpha_trend_weight),
                carry_weight=float(cfg.alpha_carry_weight),
                vol_weight=float(cfg.alpha_vol_weight),
                mean_reversion_weight=float(cfg.alpha_mean_reversion_weight),
                chop_weight=float(cfg.alpha_chop_weight),
                downside_volatility_weight=float(cfg.alpha_downside_volatility_weight),
                skew_asymmetry_weight=float(cfg.alpha_skew_asymmetry_weight),
                vol_risk_premia_weight=float(cfg.alpha_vol_risk_premia_weight),
                funding_pressure_weight=float(cfg.alpha_funding_pressure_weight),
            )
        )
        self._alpha_snapshot = AlphaSnapshot()
        self._alpha_learning_safe: bool = False
        self._last_executed_exposure: float = 0.0
        self._last_alpha_adjusted_target: float = 0.0
        self._last_counterfactual_exposures: dict[str, float] = {}
        self._last_counterfactual_alpha_targets: dict[str, float] = {}
        self._last_counterfactual_delta_pnl: dict[str, float] = {}

        self.regime_inferencer = RegimeInferencer(
            RegimeInferencerConfig(
                latent_dim=cfg.latent_dim,
                num_regimes=cfg.num_regimes,
                temperature=cfg.regime_temperature,
                seed=cfg.seed,
            )
        )

        self.immune_system = ReflexiveImmuneSystem(
            ReflexiveImmuneConfig(
                no_increase_uncertainty=cfg.no_increase_uncertainty,
                capital_preservation_uncertainty=cfg.capital_preservation_uncertainty,
                shadow_mode_uncertainty=cfg.shadow_mode_uncertainty,
                repeated_tail_window=cfg.repeated_tail_window,
                repeated_tail_count=cfg.repeated_tail_count,
                rising_drawdown_window=cfg.rising_drawdown_window,
                rising_drawdown_threshold=cfg.rising_drawdown_threshold,
                extreme_novelty_threshold=cfg.extreme_novelty_threshold,
                low_regime_confidence_threshold=cfg.low_regime_confidence_threshold,
                quarantine_loss_threshold=cfg.quarantine_loss_threshold,
                kill_drawdown_pct=cfg.max_drawdown_pct,
                wounded_threshold=cfg.recovery_wounded_threshold,
                recovery_watermark=cfg.recovery_watermark,
                probation_delay_time=cfg.recovery_probation_delay_time,
                recovery_clean_time=cfg.recovery_clean_time,
                probation_exposure_scale=cfg.recovery_probation_exposure_scale,
                irreversibility_breach_threshold=cfg.max_irreversible_prob,
            )
        )

        self.novelty = NoveltyDetector(latent_dim=cfg.latent_dim)
        self.calibration = CalibrationDriftTracker(window=256)

        self._regime_state = RegimeState(regime_id="R0", regime_embedding=[1.0], confidence=1.0, transition_entropy=0.0)
        self._immune_directive = ImmuneDirective()
        self.recovery_controller = RecoveryController(
            {
                "enabled": bool(cfg.recovery_enabled),
                "max_drawdown_recovery_threshold": float(
                    cfg.recovery_max_drawdown_recovery_threshold
                ),
                "max_uncertainty": float(cfg.recovery_max_uncertainty),
                "max_irreversibility": float(cfg.recovery_max_irreversibility),
                "min_regime_confidence": float(cfg.recovery_min_regime_confidence),
                "cooldown_steps": int(cfg.recovery_cooldown_steps),
                "target_exposure_cap": float(cfg.recovery_target_exposure_cap),
                "ramp_rate": float(cfg.recovery_ramp_rate),
            }
        )
        self._recovery_directive = RecoveryDirective(
            recovery_active=False,
            target_exposure_cap=0.0,
            ramp_rate=float(cfg.recovery_ramp_rate),
            learning_reenabled=False,
            reason_code="RECOVERY_INIT",
        )
        self._recovery_diag: dict[str, float | int] = {}
        self._equity_curve: deque[float] = deque(maxlen=20_000)
        self._last_binding_gate: str = "NONE"
        self._step_index: int = 0
        self._learning_directive = LearningDirective()
        self._learning_response: dict[str, Any] = {}
        self._learning_quarantine = False

        self._immune_signal = ImmuneSignal()
        self._pred_return_mean: float = 0.0
        self._pred_return_std: float = 0.01

        self._recent_outcomes: deque[Outcome] = deque(maxlen=max(256, cfg.repeated_tail_window))
        self._last_chosen_action: ActionName = ActionName.MAINTAIN
        self._last_predicted_failure_mode: FailureModeLabel = FailureModeLabel.UNKNOWN
        self._inferred_mode_probs: dict[str, float] = {FailureModeLabel.UNKNOWN.value: 1.0}
        self._inferred_mode: str = FailureModeLabel.UNKNOWN.value
        self._inferred_mode_confidence: float = 0.0
        self._last_decision_context: dict[str, Any] = {}
        self._exploration_active: bool = False
        self._exploration_revoked: bool = False
        self._last_irreversibility_probability: float = 0.0

    def _encode_latent(self, obs: Observation) -> list[float]:
        x = np.array(
            [
                obs.returns_1,
                obs.returns_3,
                obs.returns_12,
                obs.realized_vol,
                obs.vol_of_vol,
                obs.liquidity_proxy,
                obs.trend_proxy,
                obs.funding_rate or 0.0,
                obs.bid_ask_spread or 0.0,
            ],
            dtype=np.float32,
        )
        if len(x) < self.cfg.latent_dim:
            x = np.pad(x, (0, self.cfg.latent_dim - len(x)), mode="constant")
        else:
            x = x[: self.cfg.latent_dim]
        return x.tolist()

    def _predict_world(self, obs: Observation, target_exposure: float, urgency: float) -> tuple[float, float]:
        mean = target_exposure * (0.5 * obs.trend_proxy) - 0.3 * obs.liquidity_proxy * urgency
        std = max(0.001, 0.3 * obs.realized_vol + 0.2 * obs.vol_of_vol + 0.1 * urgency)
        return float(mean), float(std)

    def _uncertainty_decay(self, exposure_target: float) -> float:
        factor = (1.0 - self._uncertainty) ** self.cfg.uncertainty_decay_power
        return float(np.clip(exposure_target * factor, -1.0, 1.0))

    def _immune_triggered(self) -> bool:
        raw = str(self._immune_directive.explanation_code or "NONE").strip().upper()
        if raw in {"NOMINAL", "NONE", "BASELINE"}:
            return False
        parts = [p.strip() for p in raw.replace("|", "+").split("+") if p.strip()]
        non_recovery = [
            p
            for p in parts
            if not p.startswith("RECOVERY_WOUNDED")
            and not p.startswith("RECOVERY_PROBATION")
            and not p.startswith("RECOVERY_TRANSITION:")
        ]
        return bool(non_recovery)

    def _calibrate_prob(self, p: float, a: float, b: float) -> float:
        p_clip = float(np.clip(p, 1e-6, 1.0 - 1e-6))
        logit = np.log(p_clip / (1.0 - p_clip))
        return float(1.0 / (1.0 + np.exp(-(a * logit + b))))

    def _apply_self_repair_calibration(self, allocation) -> None:
        if not self._self_repair_calibration:
            return

        tail = self._self_repair_calibration.get("tail", {})
        irr = self._self_repair_calibration.get("irreversibility", {})
        a_tail = float(tail.get("a", 1.0))
        b_tail = float(tail.get("b", 0.0))
        a_irr = float(irr.get("a", 1.0))
        b_irr = float(irr.get("b", 0.0))

        for ev in allocation.evaluations:
            tail_old = float(ev.probability_drawdown)
            irr_old = float(ev.irreversibility_probability)
            ev.probability_drawdown = self._calibrate_prob(tail_old, a_tail, b_tail)
            ev.irreversibility_probability = self._calibrate_prob(irr_old, a_irr, b_irr)

            # Favor calibrated risk and irreversibility over raw estimates.
            ev.objective = float(
                ev.objective
                + 0.6 * (ev.probability_drawdown - tail_old)
                + 0.8 * (ev.irreversibility_probability - irr_old)
            )

            row = allocation.summary_stats.get(ev.action_name.value, {})
            row["probability_drawdown"] = ev.probability_drawdown
            row["irreversibility_probability"] = ev.irreversibility_probability
            row["objective"] = ev.objective
            allocation.summary_stats[ev.action_name.value] = row

        best = min(allocation.evaluations, key=lambda x: x.objective)
        allocation.chosen_action = best.action_name
        allocation.chosen_proposal = best.proposal

    def observe(self, observation: Observation, internal: InternalState) -> None:
        self._obs = observation
        self._internal = internal

        self._latent = self._encode_latent(observation)
        self._regime_state = self.regime_inferencer.infer(self._latent)

        latent_arr = np.array(self._latent, dtype=np.float32)
        unc_dist = distance_uncertainty(latent_arr, self.novelty.reference_mean)
        novelty_score = self.novelty.score(latent_arr) if self._learning_quarantine else self.novelty.update(latent_arr)

        base_uncertainty = np.clip(0.45 * unc_dist + 0.55 * novelty_score, 0.0, 1.0)
        memory_uncertainty_amp = self.memory.uncertainty_amplifier(self._regime_state.regime_id)
        uncertainty = base_uncertainty * memory_uncertainty_amp * (1.0 + 0.25 * self._regime_state.transition_entropy)
        if self._regime_state.confidence < 0.5:
            uncertainty *= 1.08
        self._uncertainty = float(np.clip(uncertainty, 0.0, 1.0))

        mode_inf = self.failure_mode_head.infer(
            latent=self._latent,
            realized_vol=float(observation.realized_vol),
            vol_of_vol=float(observation.vol_of_vol),
            liquidity_proxy=float(observation.liquidity_proxy),
            trend_proxy=float(observation.trend_proxy),
            funding_rate=float(observation.funding_rate or 0.0),
            regime_transition_entropy=float(self._regime_state.transition_entropy),
        )
        self._inferred_mode_probs = {canonicalize_mode(k): float(v) for k, v in mode_inf.probabilities.items()}
        self._inferred_mode = canonicalize_mode(mode_inf.dominant_mode)
        self._inferred_mode_confidence = float(mode_inf.confidence)
        self._alpha_snapshot = self.alpha_advisor.update(
            observation,
            uncertainty=float(self._uncertainty),
        )

        # Structural-mode-aware uncertainty semantics (v5): liquidity cascades should amplify caution.
        if self.cfg.v5_enable_failure_mode_differentiation and not self.cfg.v5_disable_failure_modes:
            cascade_like = float(
                self._inferred_mode_probs.get(FailureModeLabel.LIQUIDITY_CASCADE.value, 0.0)
                + self._inferred_mode_probs.get(FailureModeLabel.LIQUIDITY_CLIFF.value, 0.0)
                + self._inferred_mode_probs.get(FailureModeLabel.CASCADE.value, 0.0)
            )
            self._uncertainty = float(np.clip(self._uncertainty * (1.0 + 0.25 * cascade_like), 0.0, 1.0))

        drift = self.calibration.current_drift
        self._immune_directive = self.immune_system.evaluate(
            z_t=self._latent,
            u_t=self._uncertainty,
            regime_state=self._regime_state,
            recent_outcomes=list(self._recent_outcomes),
            world_model_calibration=drift,
            failure_mode_probs=self._inferred_mode_probs,
            current_drawdown=float(internal.drawdown),
            recent_irreversibility=float(self._last_irreversibility_probability),
        )
        self._equity_curve.append(float(internal.equity))
        self._recovery_directive = self.recovery_controller.evaluate(
            equity_curve=list(self._equity_curve),
            exposure=float(internal.exposure),
            uncertainty=float(self._uncertainty),
            regime_confidence=float(self._regime_state.confidence),
            irreversibility_prob=float(self._last_irreversibility_probability),
            binding_gate=str(self._last_binding_gate),
            time_index=int(self._step_index),
        )
        self._recovery_diag = self.recovery_controller.diagnostics(
            equity_curve=list(self._equity_curve),
            time_index=int(self._step_index),
        )
        self._step_index += 1
        self._learning_directive = self._immune_directive.learning_directive
        self._learning_quarantine = self._learning_directive.quarantine_flag
        self._learning_response = build_learning_response(
            directive=self._learning_directive,
            regime_state=self._regime_state,
        )

        throttle = throttle_from_immune(
            novelty=novelty_score,
            drift=drift,
            start=float(self.cfg.immune_throttle_start),
            full=float(self.cfg.immune_throttle_full),
        ) * self._immune_directive.risk_budget_multiplier

        diagnostics = []
        if novelty_score > 0.8:
            diagnostics.append("novelty_high")
        if drift > 0.2:
            diagnostics.append("calibration_drift_high")
        if self._regime_state.transition_entropy > 0.6:
            diagnostics.append("regime_transition_unstable")
        if self._immune_directive.explanation_code != "NOMINAL":
            diagnostics.append(self._immune_directive.explanation_code)
        diagnostics.append(f"drawdown_state={self._immune_directive.drawdown_state}")
        diagnostics.append(
            f"recovery_active={int(self._recovery_directive.recovery_active)}"
        )
        diagnostics.append(f"recovery_reason={self._recovery_directive.reason_code}")
        if self._immune_directive.recovery_transition:
            diagnostics.append(f"recovery_transition={self._immune_directive.recovery_transition}")
        diagnostics.append(f"mode={self._inferred_mode}")

        self._immune_signal = ImmuneSignal(
            novelty_score=float(novelty_score),
            calibration_drift=float(drift),
            throttle=float(np.clip(throttle, 0.0, 1.0)),
            shadow_mode=self._immune_directive.shadow_mode,
            allowed_actions=[a.value for a in self._immune_directive.allowed_actions],
            max_exposure=float(self._immune_directive.max_exposure),
            posture_override=self._immune_directive.posture_override,
            explanation_code=self._immune_directive.explanation_code,
            block_increase=self._immune_directive.block_increase,
            uncertainty_critical=bool(
                self._uncertainty * float(self._immune_directive.recovery_uncertainty_multiplier)
                >= self.cfg.u_critical
            ),
            irreversibility_probability=0.0,
            regime_id=self._regime_state.regime_id,
            regime_confidence=self._regime_state.confidence,
            regime_transition_entropy=self._regime_state.transition_entropy,
            drawdown_state=str(self._immune_directive.drawdown_state),
            recovery_transition=str(self._immune_directive.recovery_transition),
            recovery_event=bool(self._immune_directive.recovery_event),
            learning_quarantine=self._learning_quarantine,
            diagnostics=diagnostics,
        )

    def propose_action(self) -> ActionProposal:
        if self._obs is None or self._internal is None:
            return self._proposal

        recovery_uncertainty = float(
            np.clip(
                self._uncertainty * float(self._immune_directive.recovery_uncertainty_multiplier),
                0.0,
                1.0,
            )
        )
        if self._recovery_directive.recovery_active:
            recovery_uncertainty = float(
                np.clip(recovery_uncertainty * 0.95, 0.0, 1.0)
            )
        recovery_explore_scale = float(
            np.clip(self._immune_directive.recovery_exploration_scale, 0.0, 1.0)
        )
        effective_max_exposure_cap = float(self._immune_directive.max_exposure)
        if self._recovery_directive.recovery_active:
            effective_max_exposure_cap = float(
                np.clip(
                    min(
                        self._recovery_directive.target_exposure_cap,
                        self.cfg.max_abs_exposure,
                        float(self._immune_directive.max_exposure),
                    ),
                    0.0,
                    1.0,
                )
            )
        immune_for_allocator = self._immune_directive.model_copy(
            update={
                "max_exposure": effective_max_exposure_cap,
            }
        )

        preferred_target, preferred_urgency, _ = self.tactician.plan(
            latent=self._latent,
            uncertainty=recovery_uncertainty,
            risk_budget=max(0.05, 1.0 - recovery_uncertainty),
            trend_proxy=self._obs.trend_proxy,
        )

        scar_profile = None
        if self.cfg.v4_enable_memory_retrieval_priors:
            scar_profile = self.memory.scar_profile(
                regime_id=self._regime_state.regime_id,
                uncertainty=self._uncertainty,
                realized_vol=self._obs.realized_vol,
                liquidity_proxy=self._obs.liquidity_proxy,
                trend_proxy=self._obs.trend_proxy,
                regime_confidence=self._regime_state.confidence,
                drawdown=float(self._internal.drawdown),
                as_of_ts=str(self._obs.timestamp),
                top_k=self.cfg.memory_top_k,
                similarity_threshold=self.cfg.memory_similarity_threshold,
            )
        scar_profile_payload = scar_profile_to_dict(scar_profile) if scar_profile is not None else {}

        allocation = self.allocator.allocate(
            latent=self._latent,
            uncertainty=recovery_uncertainty,
            internal=self._internal,
            observation=self._obs,
            immune=immune_for_allocator,
            world_model=self.world_model,
            memory=self.memory,
            preferred_target=preferred_target,
            preferred_urgency=preferred_urgency,
            horizon=self.cfg.counterfactual_horizon,
            num_samples=self.cfg.counterfactual_samples,
            regime_state=self._regime_state,
            scar_profile=scar_profile,
            prior_cfg=self.memory_prior_cfg if self.cfg.v4_enable_memory_retrieval_priors else None,
            mode_context=self._inferred_mode_probs
            if (self.cfg.v5_enable_failure_mode_differentiation and not self.cfg.v5_disable_failure_modes)
            else None,
        )
        if self.cfg.v4_enable_self_repair and self._self_repair_calibration is not None:
            self._apply_self_repair_calibration(allocation)

        chosen = allocation.chosen_proposal
        chosen_eval = next(ev for ev in allocation.evaluations if ev.action_name == allocation.chosen_action)
        increase_eval = next((ev for ev in allocation.evaluations if ev.action_name == ActionName.INCREASE), None)
        increase_irreversible = (
            float(increase_eval.irreversibility_probability) if increase_eval is not None else 1.0
        )

        immune_triggered = self._immune_triggered()
        allowed_actions = {getattr(a, "value", str(a)) for a in self._immune_directive.allowed_actions}
        exploration_cap = float(
            np.clip(
                min(
                    self.cfg.exploration_max_exposure * recovery_explore_scale,
                    float(effective_max_exposure_cap),
                ),
                0.0,
                1.0,
            )
        )

        exploration_conditions = {
            "regime_confidence_ok": self._regime_state.confidence >= self.cfg.exploration_min_regime_confidence,
            "uncertainty_ok": recovery_uncertainty < self.cfg.exploration_u_low,
            "irreversibility_ok": increase_irreversible < self.cfg.exploration_max_irreversibility,
            "immune_nominal_ok": (not self.cfg.exploration_require_nominal_immune) or (not immune_triggered),
            "immune_allows_increase": ActionName.INCREASE.value in allowed_actions,
            "immune_not_blocking_increase": not self._immune_directive.block_increase,
            "not_shadow_mode": not self._immune_directive.shadow_mode,
            "not_revoked": not self._exploration_revoked,
            "cap_positive": exploration_cap > 0.0,
        }

        exploration_eligible = bool(
            self.cfg.exploration_budget_enabled and all(exploration_conditions.values())
        )
        exploration_used = False
        exploration_revoked = False
        exploration_revoked_reason: str | None = None

        if exploration_eligible:
            direction = float(np.sign(preferred_target))
            if abs(direction) < 1e-8:
                direction = float(np.sign(self._obs.trend_proxy))
            if abs(direction) < 1e-8:
                direction = float(np.sign(self._internal.exposure)) if abs(self._internal.exposure) > 1e-8 else 1.0

            explore_target = float(np.clip(direction * exploration_cap, -exploration_cap, exploration_cap))
            chosen = chosen.model_copy(
                update={
                    "target_exposure": explore_target,
                    "posture": Posture.CAUTIOUS,
                    "rationale": "bounded_exploration_budget",
                }
            )
            exploration_used = abs(explore_target) > 1e-8
            self._exploration_active = self._exploration_active or exploration_used

        decayed_target = float(
            np.clip(
                chosen.target_exposure * (1.0 - recovery_uncertainty) ** self.cfg.uncertainty_decay_power,
                -1.0,
                1.0,
            )
        )
        alpha_bias = float(self._alpha_snapshot.alpha_bias) if self.cfg.alpha_enabled else 1.0
        alpha_adjusted_target = float(np.clip(decayed_target * alpha_bias, -1.0, 1.0))
        trajectory: list[float] = []
        cadence = 1
        if self.cfg.v4_enable_hierarchy_trajectory:
            trajectory, cadence = self.tactician.plan_trajectory(
                current_exposure=float(self._internal.exposure),
                target_exposure=float(alpha_adjusted_target),
                risk_budget=float(allocation.risk_budget),
                uncertainty=float(recovery_uncertainty),
                horizon=self.cfg.trajectory_horizon,
            )
        executable, executor_trace = self.executor.execute_with_trace(
            current_exposure=self._internal.exposure,
            target_exposure=alpha_adjusted_target,
            urgency=chosen.urgency,
            trajectory=trajectory if self.cfg.v4_enable_hierarchy_trajectory else None,
            liquidity_proxy=float(self._obs.liquidity_proxy),
            max_exposure_cap=float(effective_max_exposure_cap),
            cadence=cadence,
        )
        executable = float(np.clip(executable, -effective_max_exposure_cap, effective_max_exposure_cap))
        if self._recovery_directive.recovery_active and self._recovery_directive.ramp_rate > 0.0:
            current_abs = abs(float(self._internal.exposure))
            target_abs = abs(float(executable))
            if target_abs > current_abs + 1e-12:
                max_allowed_abs = min(
                    target_abs,
                    current_abs + float(self._recovery_directive.ramp_rate),
                    float(effective_max_exposure_cap),
                )
                sign = float(np.sign(executable))
                if abs(sign) < 1e-12:
                    sign = float(np.sign(self._internal.exposure))
                if abs(sign) < 1e-12:
                    sign = 1.0
                executable = float(sign * max_allowed_abs)
        posture = chosen.posture

        def _simulate_counterfactual_executable(alpha_bias_cf: float) -> float:
            alpha_target_cf = float(np.clip(decayed_target * alpha_bias_cf, -1.0, 1.0))
            exec_cf, _ = self.executor.execute_with_trace(
                current_exposure=self._internal.exposure,
                target_exposure=alpha_target_cf,
                urgency=chosen.urgency,
                trajectory=trajectory if self.cfg.v4_enable_hierarchy_trajectory else None,
                liquidity_proxy=float(self._obs.liquidity_proxy),
                max_exposure_cap=float(effective_max_exposure_cap),
                cadence=cadence,
            )
            exec_cf = float(np.clip(exec_cf, -effective_max_exposure_cap, effective_max_exposure_cap))
            if self._recovery_directive.recovery_active and self._recovery_directive.ramp_rate > 0.0:
                current_abs = abs(float(self._internal.exposure))
                target_abs = abs(float(exec_cf))
                if target_abs > current_abs + 1e-12:
                    max_allowed_abs = min(
                        target_abs,
                        current_abs + float(self._recovery_directive.ramp_rate),
                        float(effective_max_exposure_cap),
                    )
                    sign = float(np.sign(exec_cf))
                    if abs(sign) < 1e-12:
                        sign = float(np.sign(self._internal.exposure))
                    if abs(sign) < 1e-12:
                        sign = 1.0
                    exec_cf = float(sign * max_allowed_abs)
            return exec_cf

        if self.cfg.exploration_budget_enabled and self._exploration_active:
            if self.cfg.exploration_revoke_on_immune_trigger and immune_triggered:
                exploration_revoked = True
                exploration_revoked_reason = f"IMMUNE_TRIGGER:{self._immune_directive.explanation_code}"
            elif recovery_uncertainty >= self.cfg.exploration_u_low:
                exploration_revoked = True
                exploration_revoked_reason = "UNCERTAINTY_RISE"
            elif increase_irreversible >= self.cfg.exploration_max_irreversibility:
                exploration_revoked = True
                exploration_revoked_reason = "FUTURE_IRREVERSIBILITY_RISE"

            if exploration_revoked:
                executable = 0.0
                posture = Posture.CAPITAL_PRESERVATION if immune_triggered else Posture.CAUTIOUS
                self._exploration_active = False
                if self.cfg.exploration_single_shot:
                    self._exploration_revoked = True

        if self._immune_directive.posture_override is not None:
            posture = self._immune_directive.posture_override
        if self._immune_directive.shadow_mode:
            posture = Posture.SHADOW
            executable = 0.0

        alpha_contrib_by_advisor = dict(self._alpha_snapshot.advisor_contributions)
        alpha_cf_exposure_by_advisor: dict[str, float] = {}
        alpha_cf_target_by_advisor: dict[str, float] = {}
        alpha_cf_bias_by_advisor: dict[str, float] = {}
        for aid, contrib in alpha_contrib_by_advisor.items():
            cf_bias = float(np.clip(alpha_bias - float(contrib), -1.0, 1.0))
            cf_alpha_target = float(np.clip(decayed_target * cf_bias, -1.0, 1.0))
            cf_executable = _simulate_counterfactual_executable(cf_bias)
            if exploration_revoked:
                cf_executable = 0.0
            if self._immune_directive.shadow_mode:
                cf_executable = 0.0
            alpha_cf_bias_by_advisor[aid] = cf_bias
            alpha_cf_target_by_advisor[aid] = cf_alpha_target
            alpha_cf_exposure_by_advisor[aid] = float(cf_executable)

        pred_mean, pred_std = self._predict_world(self._obs, executable, chosen.urgency)
        self._pred_return_mean = pred_mean
        self._pred_return_std = pred_std

        decision_eval = (
            increase_eval if exploration_used and increase_eval is not None else chosen_eval
        )
        alternative_tail = [
            ev.expected_tail_loss
            for ev in allocation.evaluations
            if ev.action_name != (ActionName.INCREASE if exploration_used else allocation.chosen_action)
        ]
        best_alt_tail = min(alternative_tail) if alternative_tail else decision_eval.expected_tail_loss
        regret = float(max(0.0, decision_eval.expected_tail_loss - best_alt_tail))

        best_alt_prob = min(
            [
                ev.probability_drawdown
                for ev in allocation.evaluations
                if ev.action_name != (ActionName.INCREASE if exploration_used else allocation.chosen_action)
            ]
            or [decision_eval.probability_drawdown]
        )

        uncertainty_override = bool(
            allocation.uncertainty_vetoed
            and (ActionName.INCREASE if exploration_used else allocation.chosen_action)
            in {ActionName.REDUCE, ActionName.FLATTEN}
        )
        immune_intervention = self._immune_triggered()
        self._alpha_learning_safe = bool(
            self.cfg.alpha_maturation_enabled
            and str(self._immune_directive.drawdown_state).upper() == "NORMAL"
            and not bool(self._immune_directive.shadow_mode)
            and not bool(immune_intervention)
            and not bool(self._recovery_directive.recovery_active)
            and float(recovery_uncertainty) < float(self.cfg.no_increase_uncertainty)
        )
        alpha_update_every, alpha_window = self.alpha_advisor.maturation_schedule()

        if decision_eval.failure_mode_probs:
            chosen_failure_mode = max(
                decision_eval.failure_mode_probs.items(),
                key=lambda kv: kv[1],
            )[0]
        else:
            chosen_failure_mode = self._inferred_mode
        chosen_failure_mode = canonicalize_mode(chosen_failure_mode)
        try:
            self._last_predicted_failure_mode = FailureModeLabel(chosen_failure_mode)
        except ValueError:
            self._last_predicted_failure_mode = FailureModeLabel.UNKNOWN

        memory_adjustments = self.memory.memory_prior_adjustments(
            regime_id=self._regime_state.regime_id,
            action=allocation.chosen_action,
        )
        memory_adjustments["mode_context"] = self._inferred_mode_probs

        self._proposal = ActionProposal(
            target_exposure=executable,
            urgency=chosen.urgency,
            posture=posture,
            uncertainty=recovery_uncertainty,
            rationale=(
                f"regime={self._regime_state.regime_id};chosen="
                f"{'exploration_budget_increase' if exploration_used else allocation.chosen_action.value};"
                f"mode={allocation.mode};explore={int(exploration_used)};revoked={int(exploration_revoked)}"
            ),
        )

        self._immune_signal = self._immune_signal.model_copy(
            update={"irreversibility_probability": float(decision_eval.irreversibility_probability)}
        )

        self._last_chosen_action = ActionName.INCREASE if exploration_used else allocation.chosen_action
        self._last_irreversibility_probability = float(decision_eval.irreversibility_probability)
        self._last_decision_context = {
            "chosen_action": "exploration_budget_increase" if exploration_used else allocation.chosen_action.value,
            "rejected_actions": [a.value for a in allocation.rejected_actions],
            "candidate_actions_considered": [
                {
                    "action": ev.action_name.value,
                    "target_exposure": ev.proposal.target_exposure,
                    "urgency": ev.proposal.urgency,
                    "objective": ev.objective,
                    "blocked_reason": ev.blocked_reason,
                    "learning_value": ev.learning_value,
                    "learning_value_safe_gate": ev.learning_value_safe_gate,
                    "epistemic_uncertainty": ev.epistemic_uncertainty,
                    "aleatoric_uncertainty": ev.aleatoric_uncertainty,
                    "opportunity_cost": ev.opportunity_cost,
                }
                for ev in allocation.evaluations
            ],
            "future_simulation_summary": allocation.summary_stats,
            "failure_modes_considered": {
                ev.action_name.value: ev.failure_mode_probs for ev in allocation.evaluations
            },
            "allocator_risk_budget": float(allocation.risk_budget),
            "allocator_allowed_postures": [p.value for p in allocation.allowed_postures],
            "uncertainty_vetoed": allocation.uncertainty_vetoed,
            "counterfactual_regret": regret,
            "alpha_enabled": bool(self.cfg.alpha_enabled),
            "alpha_base_target_exposure": float(decayed_target),
            "alpha_adjusted_target_exposure": float(alpha_adjusted_target),
            "alpha_bias": float(alpha_bias),
            "alpha_trend_bias": float(self._alpha_snapshot.trend_bias),
            "alpha_carry_bias": float(self._alpha_snapshot.carry_bias),
            "alpha_mean_reversion_bias": float(self._alpha_snapshot.mean_reversion_bias),
            "alpha_downside_volatility_bias": float(
                self._alpha_snapshot.downside_volatility_bias
            ),
            "alpha_skew_asymmetry_bias": float(
                self._alpha_snapshot.skew_asymmetry_bias
            ),
            "alpha_vol_risk_premia_bias": float(
                self._alpha_snapshot.vol_risk_premia_bias
            ),
            "alpha_funding_pressure_bias": float(
                self._alpha_snapshot.funding_pressure_bias
            ),
            "alpha_vol_filter": float(self._alpha_snapshot.vol_filter),
            "alpha_chop_confidence": float(self._alpha_snapshot.chop_confidence),
            "alpha_downside_volatility_confidence": float(
                self._alpha_snapshot.downside_volatility_confidence
            ),
            "alpha_skew_asymmetry_confidence": float(
                self._alpha_snapshot.skew_asymmetry_confidence
            ),
            "alpha_vol_risk_premia_confidence": float(
                self._alpha_snapshot.vol_risk_premia_confidence
            ),
            "alpha_funding_pressure_confidence": float(
                self._alpha_snapshot.funding_pressure_confidence
            ),
            "alpha_advisor_signals": dict(self._alpha_snapshot.advisor_signals),
            "alpha_advisor_confidences": dict(self._alpha_snapshot.advisor_confidences),
            "alpha_advisor_contributions": dict(alpha_contrib_by_advisor),
            "alpha_advisor_ids": self.alpha_advisor.advisor_ids(),
            "alpha_advisor_contribution_keys": sorted(alpha_contrib_by_advisor.keys()),
            "alpha_weights": dict(self._alpha_snapshot.alpha_weights),
            "alpha_usefulness_scores": dict(self._alpha_snapshot.usefulness_scores),
            "alpha_usefulness_keys": sorted(self._alpha_snapshot.usefulness_scores.keys()),
            "alpha_mean_delta_pnl_scores": dict(self._alpha_snapshot.mean_delta_pnl_scores),
            "alpha_counterfactual_bias_by_advisor": dict(alpha_cf_bias_by_advisor),
            "alpha_counterfactual_alpha_target_by_advisor": dict(alpha_cf_target_by_advisor),
            "alpha_counterfactual_exposure_by_advisor": dict(alpha_cf_exposure_by_advisor),
            "alpha_counterfactual_delta_pnl_last": dict(self._last_counterfactual_delta_pnl),
            "alpha_counterfactual_delta_pnl_keys": sorted(
                self._last_counterfactual_delta_pnl.keys()
            ),
            "alpha_maturation_enabled": bool(self.cfg.alpha_maturation_enabled),
            "alpha_maturation_updated": bool(self._alpha_snapshot.maturation_updated),
            "alpha_maturation_update_reason": str(self._alpha_snapshot.maturation_update_reason),
            "alpha_maturation_update_step": int(self._alpha_snapshot.maturation_step),
            "alpha_maturation_K_steps": int(alpha_update_every),
            "alpha_maturation_N_steps": int(alpha_window),
            "alpha_learning_safe": bool(self._alpha_learning_safe),
            "chosen_tail_probability": decision_eval.probability_drawdown,
            "best_alternative_tail_probability": float(best_alt_prob),
            "uncertainty_override": uncertainty_override,
            "immune_intervention": immune_intervention,
            "capital_preservation_triggered": bool(
                self._immune_directive.capital_preservation_triggered
            ),
            "capital_preservation_metric": float(
                self._immune_directive.capital_preservation_metric
            ),
            "capital_preservation_threshold": float(
                self._immune_directive.capital_preservation_threshold
            ),
            "capital_preservation_throttle_applied": float(
                self._immune_directive.capital_preservation_throttle_applied
            ),
            "cp_predicate_expr": str(self._immune_directive.cp_predicate_expr),
            "cp_predicate_value": bool(self._immune_directive.cp_predicate_value),
            "cp_metric_used_name": str(self._immune_directive.cp_metric_used_name),
            "drawdown_state": str(self._immune_directive.drawdown_state),
            "recovery_transition": str(self._immune_directive.recovery_transition),
            "recovery_event": bool(self._immune_directive.recovery_event),
            "recovery_exploration_scale": float(self._immune_directive.recovery_exploration_scale),
            "recovery_uncertainty_multiplier": float(
                self._immune_directive.recovery_uncertainty_multiplier
            ),
            "recovery_active": bool(self._recovery_directive.recovery_active),
            "recovery_reason_code": str(self._recovery_directive.reason_code),
            "recovery_target_exposure_cap": float(self._recovery_directive.target_exposure_cap),
            "recovery_ramp_rate": float(self._recovery_directive.ramp_rate),
            "recovery_learning_reenabled": bool(self._recovery_directive.learning_reenabled),
            "recovery_enabled": bool(self._recovery_diag.get("recovery_enabled", False)),
            "recovery_safe_streak": int(self._recovery_diag.get("recovery_safe_streak", 0)),
            "recovery_cooldown_remaining": int(
                self._recovery_diag.get("recovery_cooldown_remaining", 0)
            ),
            "peak_equity": float(self._recovery_diag.get("peak_equity", self._internal.peak_equity)),
            "drawdown_from_peak": float(
                self._recovery_diag.get("drawdown_from_peak", self._internal.drawdown)
            ),
            "time_since_last_drawdown": int(
                self._recovery_diag.get("time_since_last_drawdown", 0)
            ),
            "time_since_last_immune": int(
                self._recovery_diag.get("time_since_last_immune", 0)
            ),
            "uncertainty_effective": float(recovery_uncertainty),
            "memory_penalty": decision_eval.memory_penalty,
            "near_miss_learning_gain": decision_eval.near_miss_gain,
            "irreversibility_probability": decision_eval.irreversibility_probability,
            "expected_reversibility": decision_eval.expected_reversibility,
            "predicted_failure_mode": self._last_predicted_failure_mode.value,
            "inferred_mode": self._inferred_mode,
            "inferred_mode_confidence": float(self._inferred_mode_confidence),
            "inferred_mode_probs": self._inferred_mode_probs,
            "regime_state": self._regime_state.model_dump(mode="json"),
            "memory_prior_adjustments": memory_adjustments,
            "memory_retrieval_enabled": bool(self.cfg.v4_enable_memory_retrieval_priors),
            "memory_scar_profile": scar_profile_payload,
            "memory_prior_meta": allocation.memory_prior_meta,
            "self_repair_enabled": bool(self.cfg.v4_enable_self_repair),
            "self_repair_package_path": str(self.cfg.self_repair_package_path or ""),
            "self_repair_calibration_applied": bool(
                self.cfg.v4_enable_self_repair and self._self_repair_calibration is not None
            ),
            "self_repair_calibration_quality": float(self._self_repair_calibration_quality),
            "immune_directive": self._immune_directive.model_dump(mode="json"),
            "learning_directive": self._learning_directive.model_dump(mode="json"),
            "learning_response": self._learning_response,
            "learning_quarantine": self._learning_quarantine,
            "hierarchy_trajectory_enabled": bool(self.cfg.v4_enable_hierarchy_trajectory),
            "tactician_trajectory": trajectory,
            "tactician_cadence": int(cadence),
            "executor_trace": executor_trace,
            "exploration_budget_enabled": bool(self.cfg.exploration_budget_enabled),
            "exploration_budget_used": bool(exploration_used),
            "exploration_budget_active": bool(self._exploration_active),
            "exploration_budget_revoked": bool(exploration_revoked),
            "exploration_budget_revoked_reason": exploration_revoked_reason,
            "exploration_budget_cap": float(exploration_cap),
            "exploration_budget_u_low": float(self.cfg.exploration_u_low),
            "exploration_budget_min_regime_confidence": float(self.cfg.exploration_min_regime_confidence),
            "exploration_budget_max_irreversibility": float(self.cfg.exploration_max_irreversibility),
            "exploration_budget_irreversibility_increase": float(increase_irreversible),
            "exploration_budget_conditions": exploration_conditions,
            "learning_value_enabled": bool(allocation.learning_value_enabled),
            "learning_value_safe_gate": bool(decision_eval.learning_value_safe_gate),
            "learning_value_selected": float(decision_eval.learning_value),
            "learning_value_by_action": {
                ev.action_name.value: float(ev.learning_value) for ev in allocation.evaluations
            },
            "epistemic_uncertainty_selected": float(decision_eval.epistemic_uncertainty),
            "aleatoric_uncertainty_selected": float(decision_eval.aleatoric_uncertainty),
            "opportunity_cost": float(allocation.opportunity_cost),
            "opportunity_cost_selected": float(decision_eval.opportunity_cost),
            "opportunity_cost_enabled": bool(
                self.cfg.v5_enable_opportunity_cost and not self.cfg.v5_disable_opportunity_cost
            ),
            "scar_decay_enabled": bool(self.cfg.v5_enable_scar_decay and not self.cfg.v5_disable_scar_decay),
            "scar_weight_summary": (allocation.memory_prior_meta or {}).get("scar_weight_summary", {}),
            "v5_failure_mode_differentiation_enabled": bool(
                self.cfg.v5_enable_failure_mode_differentiation and not self.cfg.v5_disable_failure_modes
            ),
        }
        eps = 1e-9
        attempted_increase = bool(
            exploration_used
            or abs(float(alpha_adjusted_target)) > abs(float(self._internal.exposure)) + eps
        )
        blocked_increase = bool(
            attempted_increase and abs(float(executable)) <= abs(float(self._internal.exposure)) + eps
        )
        if bool(self._immune_directive.shadow_mode):
            self._last_binding_gate = "IMMUNE_SHADOW"
        elif immune_intervention and blocked_increase:
            self._last_binding_gate = "IMMUNE_THROTTLE"
        elif bool(allocation.uncertainty_vetoed):
            self._last_binding_gate = "UNCERTAINTY_VETO"
        elif float(decision_eval.irreversibility_probability) >= float(self.cfg.max_irreversible_prob):
            self._last_binding_gate = "IRREVERSIBILITY_CAP"
        else:
            self._last_binding_gate = "NONE"
        self._last_executed_exposure = float(executable)
        self._last_alpha_adjusted_target = float(alpha_adjusted_target)
        self._last_counterfactual_alpha_targets = dict(alpha_cf_target_by_advisor)
        self._last_counterfactual_exposures = dict(alpha_cf_exposure_by_advisor)
        return self._proposal

    def update(self, outcome: Outcome) -> None:
        self._recent_outcomes.append(outcome)
        advisor_ids = self.alpha_advisor.advisor_ids()
        realized_return = float(outcome.return_next)
        advisor_delta_pnl: dict[str, float] = {}
        if self._last_counterfactual_alpha_targets:
            for aid in advisor_ids:
                cf_target = float(
                    self._last_counterfactual_alpha_targets.get(
                        aid,
                        self._last_alpha_adjusted_target,
                    )
                )
                advisor_delta_pnl[aid] = float(
                    (float(self._last_alpha_adjusted_target) - cf_target) * realized_return
                )
        elif self._last_counterfactual_exposures:
            for aid in advisor_ids:
                cf_exp = float(
                    self._last_counterfactual_exposures.get(
                        aid,
                        self._last_executed_exposure,
                    )
                )
                advisor_delta_pnl[aid] = float(
                    (float(self._last_executed_exposure) - cf_exp) * realized_return
                )
        else:
            advisor_delta_pnl = {aid: 0.0 for aid in advisor_ids}
        self._last_counterfactual_delta_pnl = dict(advisor_delta_pnl)
        self.alpha_advisor.on_outcome(
            realized_return=realized_return,
            advisor_delta_pnl=advisor_delta_pnl,
            safe_for_learning=bool(self._alpha_learning_safe),
            drawdown_state=str(self._immune_directive.drawdown_state),
            uncertainty=float(self._proposal.uncertainty),
            uncertainty_threshold=float(self.cfg.no_increase_uncertainty),
        )

        if not self._learning_quarantine:
            self.calibration.update(
                predicted_mean=self._pred_return_mean,
                predicted_std=self._pred_return_std,
                realized=outcome.return_next,
            )
            if self._obs is not None:
                self.memory.update(
                    observation=self._obs,
                    action=self._last_chosen_action,
                    uncertainty=self._uncertainty,
                    outcome=outcome,
                    regime_state=self._regime_state,
                    chosen_failure_mode=self._last_predicted_failure_mode,
                )

    def latent_state(self) -> list[float] | None:
        return self._latent

    def immune_signal(self) -> ImmuneSignal:
        return self._immune_signal

    def regime_state(self) -> RegimeState:
        return self._regime_state

    def decision_context(self) -> dict[str, Any]:
        return self._last_decision_context

    def export_runtime_state(self) -> dict[str, Any]:
        return {
            "step_index": int(self._step_index),
            "last_binding_gate": str(self._last_binding_gate),
            "last_executed_exposure": float(self._last_executed_exposure),
            "last_alpha_adjusted_target": float(self._last_alpha_adjusted_target),
            "last_counterfactual_exposures": {
                k: float(v) for k, v in self._last_counterfactual_exposures.items()
            },
            "last_counterfactual_alpha_targets": {
                k: float(v) for k, v in self._last_counterfactual_alpha_targets.items()
            },
            "last_counterfactual_delta_pnl": {
                k: float(v) for k, v in self._last_counterfactual_delta_pnl.items()
            },
            "alpha_learning_safe": bool(self._alpha_learning_safe),
            "latent": [float(x) for x in self._latent],
            "uncertainty": float(self._uncertainty),
            "proposal": self._proposal.model_dump(mode="json"),
            "pred_return_mean": float(self._pred_return_mean),
            "pred_return_std": float(self._pred_return_std),
            "regime_state": self._regime_state.model_dump(mode="json"),
            "immune_directive": self._immune_directive.model_dump(mode="json"),
            "immune_signal": self._immune_signal.model_dump(mode="json"),
            "recovery_directive": {
                "recovery_active": bool(self._recovery_directive.recovery_active),
                "target_exposure_cap": float(self._recovery_directive.target_exposure_cap),
                "ramp_rate": float(self._recovery_directive.ramp_rate),
                "learning_reenabled": bool(self._recovery_directive.learning_reenabled),
                "reason_code": str(self._recovery_directive.reason_code),
            },
            "recovery_diag": {k: float(v) if isinstance(v, (int, float)) else v for k, v in self._recovery_diag.items()},
            "equity_curve": [float(x) for x in self._equity_curve],
            "recent_outcomes": [
                out.model_dump(mode="json") for out in self._recent_outcomes
            ],
            "learning_directive": self._learning_directive.model_dump(mode="json"),
            "learning_response": self._learning_response,
            "learning_quarantine": bool(self._learning_quarantine),
            "last_chosen_action": str(self._last_chosen_action.value),
            "last_predicted_failure_mode": str(self._last_predicted_failure_mode.value),
            "inferred_mode_probs": {k: float(v) for k, v in self._inferred_mode_probs.items()},
            "inferred_mode": str(self._inferred_mode),
            "inferred_mode_confidence": float(self._inferred_mode_confidence),
            "last_decision_context": self._last_decision_context,
            "exploration_active": bool(self._exploration_active),
            "exploration_revoked": bool(self._exploration_revoked),
            "last_irreversibility_probability": float(self._last_irreversibility_probability),
            "recovery_controller": self.recovery_controller.state_dict(),
            "immune_system": self.immune_system.state_dict(),
            "regime_inferencer": self.regime_inferencer.state_dict(),
            "novelty": self.novelty.state_dict(),
            "calibration": self.calibration.state_dict(),
            "memory": self.memory.state_dict(),
            "alpha_advisor": self.alpha_advisor.state_dict(),
            "executor": self.executor.state_dict(),
            "drawdown_state": str(self._immune_directive.drawdown_state),
            "last_immune_step": int(self._recovery_diag.get("last_immune_step", -1)),
        }

    def load_runtime_state(self, payload: dict[str, Any] | None) -> None:
        if not payload:
            return
        self._step_index = int(payload.get("step_index", self._step_index))
        self._last_binding_gate = str(payload.get("last_binding_gate", self._last_binding_gate))
        self._last_executed_exposure = float(
            payload.get("last_executed_exposure", self._last_executed_exposure)
        )
        self._last_alpha_adjusted_target = float(
            payload.get("last_alpha_adjusted_target", self._last_alpha_adjusted_target)
        )
        self._last_counterfactual_exposures = {
            str(k): float(v)
            for k, v in (payload.get("last_counterfactual_exposures", {}) or {}).items()
        }
        self._last_counterfactual_alpha_targets = {
            str(k): float(v)
            for k, v in (payload.get("last_counterfactual_alpha_targets", {}) or {}).items()
        }
        self._last_counterfactual_delta_pnl = {
            str(k): float(v)
            for k, v in (payload.get("last_counterfactual_delta_pnl", {}) or {}).items()
        }
        self._alpha_learning_safe = bool(payload.get("alpha_learning_safe", self._alpha_learning_safe))
        raw_latent = payload.get("latent", self._latent)
        if isinstance(raw_latent, list):
            self._latent = [float(x) for x in raw_latent]
        self._uncertainty = float(payload.get("uncertainty", self._uncertainty))
        raw_proposal = payload.get("proposal")
        if isinstance(raw_proposal, dict):
            try:
                self._proposal = ActionProposal.model_validate(raw_proposal)
            except Exception:
                pass
        self._pred_return_mean = float(payload.get("pred_return_mean", self._pred_return_mean))
        self._pred_return_std = float(payload.get("pred_return_std", self._pred_return_std))
        raw_regime = payload.get("regime_state")
        if isinstance(raw_regime, dict):
            try:
                self._regime_state = RegimeState.model_validate(raw_regime)
            except Exception:
                pass
        raw_immune_directive = payload.get("immune_directive")
        if isinstance(raw_immune_directive, dict):
            try:
                self._immune_directive = ImmuneDirective.model_validate(raw_immune_directive)
            except Exception:
                pass
        raw_immune_signal = payload.get("immune_signal")
        if isinstance(raw_immune_signal, dict):
            try:
                self._immune_signal = ImmuneSignal.model_validate(raw_immune_signal)
            except Exception:
                pass
        raw_recovery_directive = payload.get("recovery_directive")
        if isinstance(raw_recovery_directive, dict):
            try:
                self._recovery_directive = RecoveryDirective(
                    recovery_active=bool(raw_recovery_directive.get("recovery_active", False)),
                    target_exposure_cap=float(
                        raw_recovery_directive.get("target_exposure_cap", 0.0)
                    ),
                    ramp_rate=float(raw_recovery_directive.get("ramp_rate", self.cfg.recovery_ramp_rate)),
                    learning_reenabled=bool(
                        raw_recovery_directive.get("learning_reenabled", False)
                    ),
                    reason_code=str(raw_recovery_directive.get("reason_code", "RECOVERY_INIT")),
                )
            except Exception:
                pass
        raw_recovery_diag = payload.get("recovery_diag")
        if isinstance(raw_recovery_diag, dict):
            self._recovery_diag = dict(raw_recovery_diag)
        raw_equity = payload.get("equity_curve", [])
        if isinstance(raw_equity, list):
            self._equity_curve = deque((float(x) for x in raw_equity), maxlen=20_000)
        raw_recent = payload.get("recent_outcomes", [])
        if isinstance(raw_recent, list):
            out: list[Outcome] = []
            for item in raw_recent:
                if not isinstance(item, dict):
                    continue
                try:
                    out.append(Outcome.model_validate(item))
                except Exception:
                    continue
            self._recent_outcomes = deque(out, maxlen=max(256, self.cfg.repeated_tail_window))
        raw_learning_directive = payload.get("learning_directive")
        if isinstance(raw_learning_directive, dict):
            try:
                self._learning_directive = LearningDirective.model_validate(raw_learning_directive)
            except Exception:
                pass
        raw_learning_response = payload.get("learning_response")
        if isinstance(raw_learning_response, dict):
            self._learning_response = dict(raw_learning_response)
        self._learning_quarantine = bool(payload.get("learning_quarantine", self._learning_quarantine))
        raw_last_action = payload.get("last_chosen_action")
        if raw_last_action is not None:
            try:
                self._last_chosen_action = ActionName(str(raw_last_action))
            except Exception:
                pass
        raw_last_mode = payload.get("last_predicted_failure_mode")
        if raw_last_mode is not None:
            try:
                self._last_predicted_failure_mode = FailureModeLabel(str(raw_last_mode))
            except Exception:
                self._last_predicted_failure_mode = FailureModeLabel.UNKNOWN
        raw_mode_probs = payload.get("inferred_mode_probs")
        if isinstance(raw_mode_probs, dict):
            self._inferred_mode_probs = {str(k): float(v) for k, v in raw_mode_probs.items()}
        self._inferred_mode = str(payload.get("inferred_mode", self._inferred_mode))
        self._inferred_mode_confidence = float(
            payload.get("inferred_mode_confidence", self._inferred_mode_confidence)
        )
        raw_decision_context = payload.get("last_decision_context")
        if isinstance(raw_decision_context, dict):
            self._last_decision_context = dict(raw_decision_context)
        self._exploration_active = bool(payload.get("exploration_active", self._exploration_active))
        self._exploration_revoked = bool(payload.get("exploration_revoked", self._exploration_revoked))
        self._last_irreversibility_probability = float(
            payload.get("last_irreversibility_probability", self._last_irreversibility_probability)
        )
        self.recovery_controller.load_state_dict(payload.get("recovery_controller", {}))
        self.immune_system.load_state_dict(payload.get("immune_system", {}))
        self.regime_inferencer.load_state_dict(payload.get("regime_inferencer"))
        self.novelty.load_state_dict(payload.get("novelty"))
        self.calibration.load_state_dict(payload.get("calibration"))
        self.memory.load_state_dict(payload.get("memory"))
        self.alpha_advisor.load_state_dict(payload.get("alpha_advisor"))
        self.executor.load_state_dict(payload.get("executor"))
