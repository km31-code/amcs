"""Counterfactual allocator with uncertainty veto, failure-mode risk, and immune authority."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amcs.common.math import safe_clip
from amcs.common.types import (
    ActionName,
    ActionProposal,
    FailureModeLabel,
    ImmuneDirective,
    InternalState,
    Observation,
    Posture,
    RegimeState,
)
from amcs.learning_plane.control.hierarchical.memory import ScarTissueMemory
from amcs.learning_plane.control.learning_value import LearningValueConfig, learning_value_score
from amcs.learning_plane.control.opportunity_cost import OpportunityCostConfig, opportunity_cost_score
from amcs.learning_plane.memory.priors import PriorShapingConfig, shape_allocator_summary
from amcs.learning_plane.memory.scar_profiles import ScarProfile
from amcs.learning_plane.world_model.simulation import CounterfactualWorldModel
from amcs.learning_plane.world_model.uncertainty import split_epistemic_aleatoric
from amcs.types.failure_modes import canonicalize_mode


@dataclass
class ActionEvaluation:
    action_name: ActionName
    proposal: ActionProposal
    probability_drawdown: float
    expected_tail_loss: float
    expected_return: float
    uncertainty_adjusted_return: float
    uncertainty_score: float
    memory_penalty: float
    near_miss_gain: float
    irreversibility_probability: float
    expected_reversibility: float
    failure_mode_probs: dict[str, float]
    objective: float
    epistemic_uncertainty: float = 0.0
    aleatoric_uncertainty: float = 0.0
    learning_value: float = 0.0
    opportunity_cost: float = 0.0
    learning_value_safe_gate: bool = False
    blocked_reason: str | None = None


@dataclass
class AllocationDecision:
    risk_budget: float
    allowed_postures: list[Posture]
    mode: str
    chosen_action: ActionName
    chosen_proposal: ActionProposal
    rejected_actions: list[ActionName]
    evaluations: list[ActionEvaluation]
    summary_stats: dict[str, dict[str, float | dict[str, float] | list[float]]]
    uncertainty_vetoed: bool
    memory_prior_meta: dict[str, float | dict[str, float]]
    learning_value_enabled: bool = False
    opportunity_cost: float = 0.0
    mode_context: dict[str, float] | None = None


class Allocator:
    """Chooses action via sampled counterfactual futures under governance constraints."""

    def __init__(
        self,
        min_budget: float = 0.0,
        tail_risk_weight: float = 1.0,
        uncertainty_weight: float = 0.8,
        opportunity_weight: float = 0.35,
        irreversibility_weight: float = 1.2,
        irreversible_prob_threshold: float = 0.35,
        reversibility_floor: float = 0.4,
        failure_mode_weights: dict[str, float] | None = None,
        u_critical: float = 0.85,
        min_confidence_to_increase: float = 0.6,
        # v5 controls (disabled by default for backward compatibility)
        v5_enable_failure_mode_differentiation: bool = False,
        v5_enable_learning_value: bool = False,
        v5_enable_opportunity_cost: bool = False,
        v5_disable_failure_modes: bool = False,
        v5_disable_learning_value: bool = False,
        v5_disable_opportunity_cost: bool = False,
        learning_value_beta: float = 0.12,
        learning_value_safe_u: float = 0.45,
        learning_value_safe_irreversibility: float = 0.15,
        opportunity_cost_weight: float = 0.18,
        calm_horizon_multiplier: int = 3,
    ) -> None:
        self.min_budget = min_budget
        self.tail_risk_weight = tail_risk_weight
        self.uncertainty_weight = uncertainty_weight
        self.opportunity_weight = opportunity_weight
        self.irreversibility_weight = irreversibility_weight
        self.irreversible_prob_threshold = irreversible_prob_threshold
        self.reversibility_floor = reversibility_floor
        self.u_critical = u_critical
        self.min_confidence_to_increase = min_confidence_to_increase

        self.v5_enable_failure_mode_differentiation = bool(v5_enable_failure_mode_differentiation)
        self.v5_enable_learning_value = bool(v5_enable_learning_value)
        self.v5_enable_opportunity_cost = bool(v5_enable_opportunity_cost)
        self.v5_disable_failure_modes = bool(v5_disable_failure_modes)
        self.v5_disable_learning_value = bool(v5_disable_learning_value)
        self.v5_disable_opportunity_cost = bool(v5_disable_opportunity_cost)

        self.learning_value_beta = float(max(0.0, learning_value_beta))
        self.learning_value_safe_u = float(np.clip(learning_value_safe_u, 0.0, 1.0))
        self.learning_value_safe_irreversibility = float(np.clip(learning_value_safe_irreversibility, 0.0, 1.0))
        self.opportunity_cost_weight = float(max(0.0, opportunity_cost_weight))
        self.calm_horizon_multiplier = int(max(1, calm_horizon_multiplier))

        self.learning_value_cfg = LearningValueConfig(beta=self.learning_value_beta)
        self.opportunity_cost_cfg = OpportunityCostConfig()

        self.failure_mode_weights = {
            FailureModeLabel.SLOW_BLEED.value: 0.4,
            FailureModeLabel.GRINDDOWN.value: 0.45,
            FailureModeLabel.WHIPSAW.value: 0.3,
            FailureModeLabel.LIQUIDITY_CLIFF.value: 1.0,
            FailureModeLabel.LIQUIDITY_CASCADE.value: 1.1,
            FailureModeLabel.VOL_SPIKE.value: 0.5,
            FailureModeLabel.VOL_SHOCK.value: 0.55,
            FailureModeLabel.FUNDING_SQUEEZE.value: 0.75,
            FailureModeLabel.STRUCTURE_BREAK.value: 0.65,
            FailureModeLabel.CASCADE.value: 1.2,
            FailureModeLabel.UNKNOWN.value: 0.2,
        }
        if failure_mode_weights:
            self.failure_mode_weights.update({canonicalize_mode(k): float(v) for k, v in failure_mode_weights.items()})

    def _risk_budget(self, uncertainty: float, internal: InternalState, immune: ImmuneDirective) -> float:
        base = (1.0 - uncertainty) * (1.0 - internal.drawdown)
        budget = max(self.min_budget, min(1.0, base * immune.risk_budget_multiplier))
        return float(budget)

    def _direction(self, preferred_target: float, observation: Observation, internal: InternalState) -> float:
        if abs(preferred_target) > 1e-8:
            return float(np.sign(preferred_target))
        if abs(observation.trend_proxy) > 1e-8:
            return float(np.sign(observation.trend_proxy))
        if abs(internal.exposure) > 1e-8:
            return float(np.sign(internal.exposure))
        return 1.0

    def _candidate_actions(
        self,
        uncertainty: float,
        internal: InternalState,
        observation: Observation,
        immune: ImmuneDirective,
        preferred_target: float,
        preferred_urgency: float,
        risk_budget: float,
    ) -> dict[ActionName, ActionProposal]:
        current = float(internal.exposure)
        max_exposure = float(min(1.0, immune.max_exposure))
        direction = self._direction(preferred_target, observation, internal)

        step = max(0.05, 0.35 * risk_budget)
        increase_target = safe_clip(current + direction * step, -max_exposure, max_exposure)
        maintain_target = safe_clip(current, -max_exposure, max_exposure)
        reduce_target = safe_clip(current * 0.5, -max_exposure, max_exposure)
        flatten_target = 0.0

        return {
            ActionName.INCREASE: ActionProposal(
                target_exposure=increase_target,
                urgency=safe_clip(max(preferred_urgency, 0.55), 0.0, 1.0),
                posture=Posture.RISK_ON,
                uncertainty=uncertainty,
                rationale="allocator_counterfactual_increase",
            ),
            ActionName.MAINTAIN: ActionProposal(
                target_exposure=maintain_target,
                urgency=safe_clip(0.2 + 0.2 * preferred_urgency, 0.0, 1.0),
                posture=Posture.CAUTIOUS,
                uncertainty=uncertainty,
                rationale="allocator_counterfactual_maintain",
            ),
            ActionName.REDUCE: ActionProposal(
                target_exposure=reduce_target,
                urgency=safe_clip(max(preferred_urgency, 0.45), 0.0, 1.0),
                posture=Posture.RISK_OFF,
                uncertainty=uncertainty,
                rationale="allocator_counterfactual_reduce",
            ),
            ActionName.FLATTEN: ActionProposal(
                target_exposure=flatten_target,
                urgency=safe_clip(max(preferred_urgency, 0.7), 0.0, 1.0),
                posture=Posture.CAPITAL_PRESERVATION,
                uncertainty=uncertainty,
                rationale="allocator_counterfactual_flatten",
            ),
        }

    def _failure_mode_probabilities(self, futures) -> dict[str, float]:
        if not futures:
            return {m.value: 0.0 for m in FailureModeLabel}

        counts: dict[str, float] = {m.value: 0.0 for m in FailureModeLabel}
        total = 0.0
        for f in futures:
            mix = getattr(f, "failure_mode_mixture", None) or {}
            if mix:
                for k, v in mix.items():
                    ck = canonicalize_mode(k)
                    counts[ck] = counts.get(ck, 0.0) + float(v)
                    total += float(v)
            else:
                k = canonicalize_mode(f.failure_mode_label.value)
                counts[k] = counts.get(k, 0.0) + 1.0
                total += 1.0

        if total <= 1e-12:
            return {k: 0.0 for k in counts}
        out = {k: float(v / total) for k, v in counts.items()}
        s = float(sum(out.values()))
        return {k: float(v / max(s, 1e-12)) for k, v in out.items()}

    def _opportunity_cost(
        self,
        world_model: CounterfactualWorldModel,
        latent: list[float],
        candidates: dict[ActionName, ActionProposal],
        mode_bias: dict[str, float],
        transition_entropy: float,
        horizon: int,
        num_samples: int,
    ) -> float:
        if self.v5_disable_opportunity_cost or not self.v5_enable_opportunity_cost:
            return 0.0

        h = int(max(2, horizon * self.calm_horizon_multiplier))

        flat = candidates[ActionName.FLATTEN]
        inc = candidates[ActionName.INCREASE].model_copy(deep=True)
        # keep imagination bounded to small reversible risk
        inc.target_exposure = float(np.clip(inc.target_exposure, -0.1, 0.1))

        flat_futures = world_model.sample_futures(
            z_t=latent,
            action=flat,
            horizon=h,
            num_samples=max(4, num_samples // 2),
            failure_mode_bias=mode_bias,
            regime_transition_entropy=min(0.2, transition_entropy),
        )
        exp_futures = world_model.sample_futures(
            z_t=latent,
            action=inc,
            horizon=h,
            num_samples=max(4, num_samples // 2),
            failure_mode_bias=mode_bias,
            regime_transition_entropy=min(0.2, transition_entropy),
        )
        return opportunity_cost_score(
            flat_futures,
            exp_futures,
            cfg=self.opportunity_cost_cfg,
            flat_exposure=float(flat.target_exposure),
            exposed_exposure=float(inc.target_exposure),
        )

    def allocate(
        self,
        latent: list[float],
        uncertainty: float,
        internal: InternalState,
        observation: Observation,
        immune: ImmuneDirective,
        world_model: CounterfactualWorldModel,
        memory: ScarTissueMemory,
        preferred_target: float,
        preferred_urgency: float,
        horizon: int,
        num_samples: int,
        regime_state: RegimeState | None = None,
        scar_profile: ScarProfile | None = None,
        prior_cfg: PriorShapingConfig | None = None,
        mode_context: dict[str, float] | None = None,
    ) -> AllocationDecision:
        risk_budget = self._risk_budget(uncertainty, internal, immune)
        candidates = self._candidate_actions(
            uncertainty=uncertainty,
            internal=internal,
            observation=observation,
            immune=immune,
            preferred_target=preferred_target,
            preferred_urgency=preferred_urgency,
            risk_budget=risk_budget,
        )

        allowed = {a.value for a in immune.allowed_actions}
        uncertainty_vetoed = uncertainty >= self.u_critical
        confidence = 1.0 - uncertainty

        regime_id = regime_state.regime_id if regime_state is not None else memory.regime_key(observation)
        regime_transition = regime_state.transition_entropy if regime_state is not None else 0.0
        memory_transition_prior = memory.transition_entropy_prior(regime_id)
        transition_entropy = float(np.clip(0.7 * regime_transition + 0.3 * memory_transition_prior, 0.0, 1.0))

        mode_bias = memory.failure_mode_bias(regime_id)
        mode_context = {canonicalize_mode(k): float(v) for k, v in (mode_context or {}).items()}
        if mode_context and self.v5_enable_failure_mode_differentiation and not self.v5_disable_failure_modes:
            for k, v in mode_context.items():
                mode_bias[k] = mode_bias.get(k, 0.0) + 0.25 * float(v)
            s = sum(max(0.0, float(v)) for v in mode_bias.values())
            mode_bias = {k: float(max(0.0, v) / max(s, 1e-12)) for k, v in mode_bias.items()}

        global_safe_gate = bool(
            (immune.explanation_code in {"NOMINAL", "NONE", "BASELINE"})
            and (not immune.shadow_mode)
            and (not immune.block_increase)
            and (uncertainty <= self.learning_value_safe_u)
        )

        opportunity_cost = 0.0
        if global_safe_gate:
            opportunity_cost = self._opportunity_cost(
                world_model=world_model,
                latent=latent,
                candidates=candidates,
                mode_bias=mode_bias,
                transition_entropy=transition_entropy,
                horizon=horizon,
                num_samples=num_samples,
            )

        evaluations: list[ActionEvaluation] = []
        structural_stats: dict[str, dict[str, float | list[float] | dict[str, float]]] = {}

        for action_name, proposal in candidates.items():
            blocked_reason: str | None = None
            if action_name.value not in allowed:
                blocked_reason = "immune_allowed_actions"
            if action_name == ActionName.INCREASE and immune.block_increase:
                blocked_reason = "immune_block_increase"
            if action_name == ActionName.INCREASE and uncertainty_vetoed:
                blocked_reason = "uncertainty_critical"
            if action_name == ActionName.INCREASE and confidence < self.min_confidence_to_increase:
                blocked_reason = "min_confidence_for_increase"

            futures = world_model.sample_futures(
                z_t=latent,
                action=proposal,
                horizon=horizon,
                num_samples=num_samples,
                failure_mode_bias=mode_bias,
                regime_transition_entropy=transition_entropy,
            )

            dd = np.array([f.terminal_drawdown for f in futures], dtype=float)
            pnl_like = np.array([sum(f.returns_path) * proposal.target_exposure for f in futures], dtype=float)
            reversibility = np.array([f.reversibility_score for f in futures], dtype=float)
            time_to_failure = np.array(
                [
                    float(f.time_to_failure)
                    for f in futures
                    if f.time_to_failure is not None and f.time_to_failure >= 0
                ],
                dtype=float,
            )
            irreversibility_paths = [np.array(f.irreversibility_path, dtype=float) for f in futures if f.irreversibility_path]
            if irreversibility_paths:
                max_len = max(len(p) for p in irreversibility_paths)
                padded = np.zeros((len(irreversibility_paths), max_len), dtype=float)
                for i, p in enumerate(irreversibility_paths):
                    padded[i, : len(p)] = p
                    if len(p) < max_len:
                        padded[i, len(p) :] = p[-1]
                irreversibility_path_mean = padded.mean(axis=0).tolist()
            else:
                irreversibility_path_mean = []

            failure_mode_probs = self._failure_mode_probabilities(futures)
            if self.v5_disable_failure_modes:
                failure_mode_probs = {FailureModeLabel.UNKNOWN.value: 1.0}

            prob_dd = float(np.mean(dd >= world_model.tail_drawdown_threshold))
            expected_tail_loss = float(np.mean(np.where(dd >= world_model.tail_drawdown_threshold, dd, 0.0)))
            expected_return = float(np.mean(pnl_like))
            uncertainty_score = float(np.clip(uncertainty + np.std(dd) + 0.4 * transition_entropy, 0.0, 3.0))
            unc_adj_return = expected_return * (1.0 - uncertainty)

            exposure_scale = float(
                np.clip(abs(float(proposal.target_exposure)) / max(0.1, float(immune.max_exposure)), 0.0, 1.0)
            )
            irreversible_scores: list[float] = []
            for f in futures:
                path_peak = float(max(f.irreversibility_path) if f.irreversibility_path else 0.0)
                rev_loss = float(np.clip(1.0 - f.reversibility_score, 0.0, 1.0))
                mode_bonus = 0.0
                if f.failure_mode_label in {
                    FailureModeLabel.CASCADE,
                    FailureModeLabel.LIQUIDITY_CLIFF,
                    FailureModeLabel.LIQUIDITY_CASCADE,
                }:
                    mode_bonus = 0.12
                structural_score = float(np.clip(0.55 * rev_loss + 0.35 * path_peak + mode_bonus, 0.0, 1.0))
                irreversible_scores.append(float(np.clip(exposure_scale * structural_score, 0.0, 1.0)))
            irreversible_prob = float(np.mean(np.array(irreversible_scores, dtype=float))) if irreversible_scores else 0.0
            expected_reversibility = float(np.mean(reversibility)) if len(reversibility) else 1.0

            epi_u, alea_u = split_epistemic_aleatoric(futures)
            learning_gate = bool(
                global_safe_gate
                and (irreversible_prob <= self.learning_value_safe_irreversibility)
                and (not self.v5_disable_learning_value)
                and self.v5_enable_learning_value
            )
            learning_val = learning_value_score(
                futures=futures,
                epistemic_uncertainty=epi_u,
                aleatoric_uncertainty=alea_u,
                cfg=self.learning_value_cfg,
            ) if learning_gate else 0.0

            weighted_failure_risk = float(
                sum(self.failure_mode_weights.get(canonicalize_mode(k), 0.0) * v for k, v in failure_mode_probs.items())
            )
            if mode_context and self.v5_enable_failure_mode_differentiation and not self.v5_disable_failure_modes:
                align = float(
                    sum(
                        float(mode_context.get(canonicalize_mode(k), 0.0)) * float(v)
                        for k, v in failure_mode_probs.items()
                    )
                )
                weighted_failure_risk *= float(1.0 + 0.45 * align)

            memory_penalty = memory.action_penalty(regime_id, action_name, mode_context=mode_context)
            near_miss_gain = memory.near_miss_learning_gain(regime_id, action_name, prob_dd)

            objective = (
                self.irreversibility_weight * irreversible_prob
                + weighted_failure_risk
                + self.tail_risk_weight * expected_tail_loss
                + self.uncertainty_weight * uncertainty_score
                - self.opportunity_weight * unc_adj_return
                + memory_penalty
            )

            # v5 learning value is additive only inside safe gate.
            if learning_gate:
                objective -= self.learning_value_beta * learning_val

            # v5 opportunity-cost imagination only when calm safe gate is active.
            if global_safe_gate and (not self.v5_disable_opportunity_cost) and self.v5_enable_opportunity_cost:
                if opportunity_cost > 0.0 and action_name in {ActionName.INCREASE, ActionName.MAINTAIN}:
                    objective -= self.opportunity_cost_weight * opportunity_cost
                elif opportunity_cost > 0.0 and action_name == ActionName.FLATTEN:
                    objective += self.opportunity_cost_weight * opportunity_cost

            if irreversible_prob > self.irreversible_prob_threshold:
                blocked_reason = "irreversible_probability_guard"

            if blocked_reason is not None:
                objective += 1_000.0

            if uncertainty_vetoed and action_name in {ActionName.MAINTAIN, ActionName.INCREASE}:
                objective += 5.0
            if uncertainty > 0.65 and action_name == ActionName.FLATTEN:
                objective -= 0.2
            if uncertainty > 0.65 and action_name == ActionName.REDUCE:
                objective -= 0.1

            structural_stats[action_name.value] = {
                "time_to_failure_mean": float(time_to_failure.mean()) if len(time_to_failure) else -1.0,
                "time_to_failure_p50": float(np.median(time_to_failure)) if len(time_to_failure) else -1.0,
                "irreversibility_path_mean": irreversibility_path_mean,
                "failure_mode_mixture": failure_mode_probs,
                "epistemic_uncertainty": float(epi_u),
                "aleatoric_uncertainty": float(alea_u),
                "learning_value": float(learning_val),
                "learning_value_safe_gate": float(learning_gate),
                "opportunity_cost": float(opportunity_cost),
            }

            evaluations.append(
                ActionEvaluation(
                    action_name=action_name,
                    proposal=proposal,
                    probability_drawdown=prob_dd,
                    expected_tail_loss=expected_tail_loss,
                    expected_return=expected_return,
                    uncertainty_adjusted_return=unc_adj_return,
                    uncertainty_score=uncertainty_score,
                    memory_penalty=memory_penalty,
                    near_miss_gain=near_miss_gain,
                    irreversibility_probability=irreversible_prob,
                    expected_reversibility=expected_reversibility,
                    failure_mode_probs=failure_mode_probs,
                    objective=float(objective),
                    epistemic_uncertainty=float(epi_u),
                    aleatoric_uncertainty=float(alea_u),
                    learning_value=float(learning_val),
                    opportunity_cost=float(opportunity_cost),
                    learning_value_safe_gate=bool(learning_gate),
                    blocked_reason=blocked_reason,
                )
            )

        raw_summary_stats = {
            ev.action_name.value: {
                "probability_drawdown": ev.probability_drawdown,
                "expected_tail_loss": ev.expected_tail_loss,
                "expected_return": ev.expected_return,
                "uncertainty_adjusted_return": ev.uncertainty_adjusted_return,
                "uncertainty_score": ev.uncertainty_score,
                "memory_penalty": ev.memory_penalty,
                "near_miss_gain": ev.near_miss_gain,
                "irreversibility_probability": ev.irreversibility_probability,
                "expected_reversibility": ev.expected_reversibility,
                "failure_mode_probs": ev.failure_mode_probs,
                "objective": ev.objective,
                "blocked": float(ev.blocked_reason is not None),
                "time_to_failure_mean": float(
                    structural_stats.get(ev.action_name.value, {}).get("time_to_failure_mean", -1.0)
                ),
                "time_to_failure_p50": float(
                    structural_stats.get(ev.action_name.value, {}).get("time_to_failure_p50", -1.0)
                ),
                "irreversibility_path_mean": structural_stats.get(ev.action_name.value, {}).get(
                    "irreversibility_path_mean", []
                ),
                "failure_mode_mixture": structural_stats.get(ev.action_name.value, {}).get(
                    "failure_mode_mixture", ev.failure_mode_probs
                ),
                "epistemic_uncertainty": float(
                    structural_stats.get(ev.action_name.value, {}).get("epistemic_uncertainty", ev.epistemic_uncertainty)
                ),
                "aleatoric_uncertainty": float(
                    structural_stats.get(ev.action_name.value, {}).get("aleatoric_uncertainty", ev.aleatoric_uncertainty)
                ),
                "learning_value": float(
                    structural_stats.get(ev.action_name.value, {}).get("learning_value", ev.learning_value)
                ),
                "learning_value_safe_gate": float(
                    structural_stats.get(ev.action_name.value, {}).get("learning_value_safe_gate", ev.learning_value_safe_gate)
                ),
                "opportunity_cost": float(
                    structural_stats.get(ev.action_name.value, {}).get("opportunity_cost", ev.opportunity_cost)
                ),
            }
            for ev in evaluations
        }

        summary_stats = raw_summary_stats
        memory_prior_meta: dict[str, float | dict[str, float]] = {
            "memory_prior_applied": False,
            "u_eff": float(uncertainty),
            "similarity": 0.0,
        }
        if scar_profile is not None:
            summary_stats, memory_prior_meta = shape_allocator_summary(
                summary_stats=raw_summary_stats,
                scar_profile=scar_profile,
                u_t=uncertainty,
                cfg=prior_cfg or PriorShapingConfig(),
                mode_context=mode_context,
            )
            by_action = {ev.action_name.value: ev for ev in evaluations}
            for action, row in summary_stats.items():
                ev = by_action.get(action)
                if ev is None:
                    continue
                ev.expected_tail_loss = float(row.get("expected_tail_loss", ev.expected_tail_loss))
                ev.irreversibility_probability = float(
                    row.get("irreversibility_probability", ev.irreversibility_probability)
                )
                ev.failure_mode_probs = {
                    str(k): float(v)
                    for k, v in (row.get("failure_mode_probs", ev.failure_mode_probs) or {}).items()
                }
                ev.uncertainty_score = float(row.get("uncertainty_score", ev.uncertainty_score))
                ev.objective = float(row.get("objective", ev.objective))

        chosen_eval = min(evaluations, key=lambda x: x.objective)
        chosen_action = chosen_eval.action_name

        rejected = [ev.action_name for ev in evaluations if ev.action_name != chosen_action]

        if uncertainty_vetoed and chosen_action == ActionName.INCREASE:
            # Force conservative behavior if veto triggered and objective still points to increase.
            fallback = [ev for ev in evaluations if ev.action_name in {ActionName.REDUCE, ActionName.FLATTEN}]
            if fallback:
                chosen_eval = min(fallback, key=lambda x: x.objective)
                chosen_action = chosen_eval.action_name

        allowed_postures = sorted({ev.proposal.posture for ev in evaluations}, key=lambda x: x.value)

        return AllocationDecision(
            risk_budget=float(risk_budget),
            allowed_postures=allowed_postures,
            mode=regime_id,
            chosen_action=chosen_action,
            chosen_proposal=chosen_eval.proposal,
            rejected_actions=rejected,
            evaluations=evaluations,
            summary_stats=summary_stats,
            uncertainty_vetoed=bool(uncertainty_vetoed),
            memory_prior_meta=memory_prior_meta,
            learning_value_enabled=bool(self.v5_enable_learning_value and not self.v5_disable_learning_value),
            opportunity_cost=float(opportunity_cost),
            mode_context=mode_context,
        )
