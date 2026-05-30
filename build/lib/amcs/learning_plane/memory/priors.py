"""Prior-shaping utilities driven by scar profiles."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from amcs.learning_plane.memory.scar_profiles import ScarProfile
from amcs.types.failure_modes import canonicalize_mode


@dataclass
class PriorShapingConfig:
    similarity_threshold: float = 0.55
    failure_mode_blend: float = 0.5
    action_tail_penalty_scale: float = 0.45
    action_irreversibility_scale: float = 0.7
    uncertainty_alpha: float = 0.5
    mode_context_weight: float = 0.35
    scar_decay_weight_scale: float = 0.25


def _normalize_mode_probs(mode_probs: dict[str, float]) -> dict[str, float]:
    if not mode_probs:
        return {}
    clipped = {canonicalize_mode(k): max(0.0, float(v)) for k, v in mode_probs.items()}
    s = float(sum(clipped.values()))
    if s <= 1e-12:
        n = max(1, len(clipped))
        return {k: 1.0 / n for k in clipped}
    return {k: float(v / s) for k, v in clipped.items()}


def _blend_mode_probs(base: dict[str, float], scar: dict[str, float], blend: float) -> dict[str, float]:
    keys = sorted(set(base.keys()) | set(scar.keys()))
    out: dict[str, float] = {}
    for k in keys:
        out[k] = (1.0 - blend) * float(base.get(k, 0.0)) + blend * float(scar.get(k, 0.0))
    return _normalize_mode_probs(out)


def _mode_conditioned_freq(
    action: str,
    mode_context: dict[str, float],
    mode_action_freq: dict[str, dict[str, float]],
) -> float:
    if not mode_context or not mode_action_freq:
        return 0.0
    total_w = 0.0
    score = 0.0
    for mode, prob in mode_context.items():
        p = float(max(0.0, prob))
        row = mode_action_freq.get(canonicalize_mode(mode), {})
        if action in row:
            score += p * float(row[action])
            total_w += p
    if total_w <= 1e-12:
        return 0.0
    return float(score / total_w)


def shape_allocator_summary(
    summary_stats: dict[str, dict[str, float | dict[str, float]]],
    scar_profile: ScarProfile | None,
    u_t: float,
    cfg: PriorShapingConfig,
    mode_context: dict[str, float] | None = None,
) -> tuple[dict[str, dict[str, float | dict[str, float]]], dict[str, Any]]:
    mode_context = _normalize_mode_probs(mode_context or {})
    if scar_profile is None or scar_profile.similarity < cfg.similarity_threshold:
        return summary_stats, {
            "memory_prior_applied": False,
            "u_eff": float(u_t),
            "similarity": float(scar_profile.similarity if scar_profile else 0.0),
            "scar_weight_summary": (scar_profile.scar_weight_summary if scar_profile else {}),
        }

    adjusted: dict[str, dict[str, float | dict[str, float]]] = {}

    unc_mult = 1.0 + cfg.uncertainty_alpha * max(0.0, scar_profile.uncertainty_loss_correlation)
    unc_mult *= 1.0 + cfg.scar_decay_weight_scale * float(scar_profile.decay_weight_mean)
    u_eff = float(np.clip(u_t * unc_mult, 0.0, 1.0))

    for action, stats in summary_stats.items():
        row = dict(stats)
        base_tail = float(row.get("expected_tail_loss", 0.0))
        base_irr = float(row.get("irreversibility_probability", 0.0))
        base_unc = float(row.get("uncertainty_score", 0.0))
        base_obj = float(row.get("objective", 0.0))
        mode_probs = _normalize_mode_probs(row.get("failure_mode_probs", {}) or {})

        tail_freq = float(scar_profile.action_tail_loss_frequency.get(action, 0.0))
        irr_freq = float(scar_profile.action_irreversibility_frequency.get(action, 0.0))

        mode_tail_freq = _mode_conditioned_freq(
            action=action,
            mode_context=mode_context,
            mode_action_freq=scar_profile.mode_action_tail_loss_frequency,
        )
        mode_irr_freq = _mode_conditioned_freq(
            action=action,
            mode_context=mode_context,
            mode_action_freq=scar_profile.mode_action_irreversibility_frequency,
        )

        tail_penalty = tail_freq + cfg.mode_context_weight * mode_tail_freq
        irr_penalty = irr_freq + cfg.mode_context_weight * mode_irr_freq

        tail_adj = base_tail * (1.0 + cfg.action_tail_penalty_scale * tail_penalty)
        irr_adj = float(np.clip(base_irr * (1.0 + cfg.action_irreversibility_scale * irr_penalty), 0.0, 1.0))
        mode_adj = _blend_mode_probs(mode_probs, scar_profile.failure_mode_mix, cfg.failure_mode_blend)

        obj_penalty = (
            cfg.action_tail_penalty_scale * tail_penalty
            + cfg.action_irreversibility_scale * irr_penalty
            + 0.25 * max(0.0, scar_profile.uncertainty_loss_correlation)
        )
        obj_penalty *= 1.0 + cfg.scar_decay_weight_scale * float(scar_profile.decay_weight_mean)

        row["expected_tail_loss"] = float(tail_adj)
        row["irreversibility_probability"] = float(irr_adj)
        row["failure_mode_probs"] = mode_adj
        row["uncertainty_score"] = float(np.clip(base_unc + (u_eff - u_t), 0.0, 3.0))
        row["objective"] = float(base_obj + obj_penalty)
        row["memory_prior_penalty"] = float(obj_penalty)
        adjusted[action] = row

    meta = {
        "memory_prior_applied": True,
        "similarity": scar_profile.similarity,
        "sample_count": scar_profile.sample_count,
        "u_eff": u_eff,
        "uncertainty_multiplier": unc_mult,
        "failure_mode_mix": scar_profile.failure_mode_mix,
        "action_tail_loss_frequency": scar_profile.action_tail_loss_frequency,
        "action_irreversibility_frequency": scar_profile.action_irreversibility_frequency,
        "mode_action_tail_loss_frequency": scar_profile.mode_action_tail_loss_frequency,
        "mode_action_irreversibility_frequency": scar_profile.mode_action_irreversibility_frequency,
        "scar_weight_summary": scar_profile.scar_weight_summary,
    }
    return adjusted, meta
