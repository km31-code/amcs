"""Build scar profiles from retrieved memory episodes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from amcs.learning_plane.memory.retrieval_index import RetrievedEpisode
from amcs.types.failure_modes import HIGH_IRREVERSIBILITY_MODES, canonicalize_mode


@dataclass
class ScarProfile:
    similarity: float
    sample_count: int
    action_tail_loss_frequency: dict[str, float]
    action_irreversibility_frequency: dict[str, float]
    mode_action_tail_loss_frequency: dict[str, dict[str, float]]
    mode_action_irreversibility_frequency: dict[str, dict[str, float]]
    uncertainty_loss_correlation: float
    time_to_failure_distribution: dict[str, dict[str, float]]
    immune_intervention_rate: float
    failure_mode_mix: dict[str, float]
    decay_weight_mean: float
    safe_encounters_mean: float
    scar_weight_summary: dict[str, float]


def _weighted_mode_mix(items: list[tuple[float, dict[str, float]]]) -> dict[str, float]:
    modes: dict[str, float] = {}
    total = 0.0
    for w, mix in items:
        if w <= 0.0:
            continue
        for k, v in mix.items():
            ck = canonicalize_mode(k)
            modes[ck] = modes.get(ck, 0.0) + w * float(v)
        total += w
    if total <= 1e-12:
        return {}
    out = {k: float(v / total) for k, v in modes.items()}
    s = float(sum(out.values()))
    if s <= 1e-12:
        return out
    return {k: float(v / s) for k, v in out.items()}


def _weighted_ttf(items: list[tuple[float, dict[str, dict[str, float]]]]) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    weight_sum: dict[str, float] = {}
    for w, dist in items:
        if w <= 0.0:
            continue
        for mode, stats in dist.items():
            cm = canonicalize_mode(mode)
            cur = out.setdefault(cm, {"mean": 0.0, "p50": 0.0})
            cur["mean"] += w * float(stats.get("mean", 0.0))
            cur["p50"] += w * float(stats.get("p50", 0.0))
            weight_sum[cm] = weight_sum.get(cm, 0.0) + w
    for mode, ws in weight_sum.items():
        if ws > 1e-12:
            out[mode]["mean"] = float(out[mode]["mean"] / ws)
            out[mode]["p50"] = float(out[mode]["p50"] / ws)
    return out


def _merge_mode_action(
    num: dict[str, dict[str, float]],
    den: dict[str, dict[str, float]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    for mode, acts in den.items():
        row: dict[str, float] = {}
        for action, dv in acts.items():
            nv = float((num.get(mode, {}) or {}).get(action, 0.0))
            row[action] = float(nv / max(float(dv), 1e-12))
        out[mode] = row
    return out


def _scar_decay_weight(
    similarity: float,
    age_days: float,
    safe_encounters: float,
    decay_lambda_time: float,
    decay_lambda_heal: float,
    min_weight: float,
    mode_mix: dict[str, float],
    calibration_quality: float,
    disable_decay: bool,
) -> float:
    if disable_decay:
        return float(similarity)

    cal_boost = float(np.clip(calibration_quality, 0.0, 1.0))
    time_term = np.exp(-decay_lambda_time * max(0.0, age_days))
    heal_term = np.exp(-decay_lambda_heal * (1.0 + cal_boost) * max(0.0, safe_encounters))
    w = float(similarity) * float(time_term) * float(heal_term)

    # High-irreversibility mode scars attenuate but never vanish.
    hi_mix = float(sum(float(v) for k, v in mode_mix.items() if canonicalize_mode(k) in HIGH_IRREVERSIBILITY_MODES))
    floor = float(min_weight + 0.5 * min_weight * hi_mix)
    return float(max(floor, w))


def build_scar_profile(
    retrieved: list[RetrievedEpisode],
    similarity_threshold: float = 0.55,
    decay_lambda_time: float = 0.04,
    decay_lambda_heal: float = 0.25,
    min_weight: float = 0.08,
    calibration_quality: float = 0.0,
    disable_decay: bool = False,
) -> ScarProfile | None:
    filtered = [x for x in retrieved if x.similarity >= similarity_threshold]
    if not filtered:
        return None

    action_tail_num: dict[str, float] = {}
    action_tail_den: dict[str, float] = {}
    action_irr_num: dict[str, float] = {}
    action_irr_den: dict[str, float] = {}

    mode_action_tail_num: dict[str, dict[str, float]] = {}
    mode_action_tail_den: dict[str, dict[str, float]] = {}
    mode_action_irr_num: dict[str, dict[str, float]] = {}
    mode_action_irr_den: dict[str, dict[str, float]] = {}

    uncorr_vals: list[float] = []
    uncorr_w: list[float] = []

    immune_vals: list[float] = []
    immune_w: list[float] = []

    mode_mix_items: list[tuple[float, dict[str, float]]] = []
    ttf_items: list[tuple[float, dict[str, dict[str, float]]]] = []
    decay_weights: list[float] = []
    safe_encounters_vals: list[float] = []

    for item in filtered:
        stats = item.episode.stats
        counts = stats.get("action_counts", {}) or {}
        tail_counts = stats.get("action_tail_counts", {}) or {}
        irr_counts = stats.get("action_irreversibility_counts", {}) or {}
        mode_mix = stats.get("failure_mode_mix", {}) or {}

        w = _scar_decay_weight(
            similarity=float(item.similarity),
            age_days=float(item.age_days),
            safe_encounters=float(item.safe_encounters),
            decay_lambda_time=float(decay_lambda_time),
            decay_lambda_heal=float(decay_lambda_heal),
            min_weight=float(min_weight),
            mode_mix=mode_mix,
            calibration_quality=float(calibration_quality),
            disable_decay=bool(disable_decay),
        )
        decay_weights.append(float(w))
        safe_encounters_vals.append(float(item.safe_encounters))

        for action, count in counts.items():
            c = float(count)
            if c <= 0.0:
                continue
            action_tail_num[action] = action_tail_num.get(action, 0.0) + w * float(tail_counts.get(action, 0.0))
            action_tail_den[action] = action_tail_den.get(action, 0.0) + w * c
            action_irr_num[action] = action_irr_num.get(action, 0.0) + w * float(irr_counts.get(action, 0.0))
            action_irr_den[action] = action_irr_den.get(action, 0.0) + w * c

        mode_counts = stats.get("mode_action_counts", {}) or {}
        mode_tail = stats.get("mode_action_tail_counts", {}) or {}
        mode_irr = stats.get("mode_action_irreversibility_counts", {}) or {}
        for mode, acts in mode_counts.items():
            cm = canonicalize_mode(mode)
            for action, den in (acts or {}).items():
                d = float(den)
                if d <= 0.0:
                    continue
                mode_action_tail_den.setdefault(cm, {})[action] = mode_action_tail_den.setdefault(cm, {}).get(action, 0.0) + w * d
                mode_action_irr_den.setdefault(cm, {})[action] = mode_action_irr_den.setdefault(cm, {}).get(action, 0.0) + w * d
                mode_action_tail_num.setdefault(cm, {})[action] = mode_action_tail_num.setdefault(cm, {}).get(action, 0.0) + w * float((mode_tail.get(mode, {}) or {}).get(action, 0.0))
                mode_action_irr_num.setdefault(cm, {})[action] = mode_action_irr_num.setdefault(cm, {}).get(action, 0.0) + w * float((mode_irr.get(mode, {}) or {}).get(action, 0.0))

        uncorr_vals.append(float(stats.get("uncertainty_loss_correlation", 0.0)))
        uncorr_w.append(w)

        immune_vals.append(float(stats.get("immune_intervention_rate", 0.0)))
        immune_w.append(w)

        mode_mix_items.append((w, mode_mix))
        ttf_items.append((w, stats.get("time_to_failure_by_mode", {}) or {}))

    tail_freq = {
        a: float(action_tail_num.get(a, 0.0) / max(action_tail_den.get(a, 1e-12), 1e-12))
        for a in sorted(action_tail_den.keys())
    }
    irr_freq = {
        a: float(action_irr_num.get(a, 0.0) / max(action_irr_den.get(a, 1e-12), 1e-12))
        for a in sorted(action_irr_den.keys())
    }

    uncorr = (
        float(np.average(np.array(uncorr_vals, dtype=float), weights=np.array(uncorr_w, dtype=float)))
        if uncorr_vals
        else 0.0
    )
    immune_rate = (
        float(np.average(np.array(immune_vals, dtype=float), weights=np.array(immune_w, dtype=float)))
        if immune_vals
        else 0.0
    )

    return ScarProfile(
        similarity=float(np.mean([x.similarity for x in filtered])),
        sample_count=len(filtered),
        action_tail_loss_frequency=tail_freq,
        action_irreversibility_frequency=irr_freq,
        mode_action_tail_loss_frequency=_merge_mode_action(mode_action_tail_num, mode_action_tail_den),
        mode_action_irreversibility_frequency=_merge_mode_action(mode_action_irr_num, mode_action_irr_den),
        uncertainty_loss_correlation=float(np.clip(uncorr, -1.0, 1.0)),
        time_to_failure_distribution=_weighted_ttf(ttf_items),
        immune_intervention_rate=float(np.clip(immune_rate, 0.0, 1.0)),
        failure_mode_mix=_weighted_mode_mix(mode_mix_items),
        decay_weight_mean=float(np.mean(np.array(decay_weights, dtype=float))) if decay_weights else 0.0,
        safe_encounters_mean=float(np.mean(np.array(safe_encounters_vals, dtype=float))) if safe_encounters_vals else 0.0,
        scar_weight_summary={
            "mean": float(np.mean(np.array(decay_weights, dtype=float))) if decay_weights else 0.0,
            "min": float(np.min(np.array(decay_weights, dtype=float))) if decay_weights else 0.0,
            "max": float(np.max(np.array(decay_weights, dtype=float))) if decay_weights else 0.0,
            "calibration_quality": float(np.clip(calibration_quality, 0.0, 1.0)),
        },
    )


def scar_profile_to_dict(profile: ScarProfile | None) -> dict[str, Any]:
    if profile is None:
        return {}
    return {
        "similarity": profile.similarity,
        "sample_count": profile.sample_count,
        "action_tail_loss_frequency": profile.action_tail_loss_frequency,
        "action_irreversibility_frequency": profile.action_irreversibility_frequency,
        "mode_action_tail_loss_frequency": profile.mode_action_tail_loss_frequency,
        "mode_action_irreversibility_frequency": profile.mode_action_irreversibility_frequency,
        "uncertainty_loss_correlation": profile.uncertainty_loss_correlation,
        "time_to_failure_distribution": profile.time_to_failure_distribution,
        "immune_intervention_rate": profile.immune_intervention_rate,
        "failure_mode_mix": profile.failure_mode_mix,
        "decay_weight_mean": profile.decay_weight_mean,
        "safe_encounters_mean": profile.safe_encounters_mean,
        "scar_weight_summary": profile.scar_weight_summary,
    }
