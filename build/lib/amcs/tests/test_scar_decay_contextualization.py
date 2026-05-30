from __future__ import annotations

from amcs.learning_plane.memory.retrieval_index import RetrievedEpisode, RetrievalEpisode
from amcs.learning_plane.memory.scar_profiles import build_scar_profile


def _episode(ep_id: str, dominant_mode: str) -> RetrievalEpisode:
    return RetrievalEpisode(
        episode_id=ep_id,
        start_ts="2024-01-01 00:00:00+00:00",
        end_ts="2024-01-01 12:00:00+00:00",
        regime_id="R0",
        embedding=[0.01, 0.2, 0.002, 0.2, 0.8, 0.02],
        vol_bucket="mid",
        liq_bucket="tight",
        trend_bucket="up",
        stats={
            "action_counts": {"increase": 10, "maintain": 10, "reduce": 5, "flatten": 5},
            "action_tail_counts": {"increase": 3, "maintain": 1, "reduce": 0, "flatten": 0},
            "action_irreversibility_counts": {"increase": 2, "maintain": 1, "reduce": 0, "flatten": 0},
            "mode_action_counts": {dominant_mode: {"increase": 10, "maintain": 10}},
            "mode_action_tail_counts": {dominant_mode: {"increase": 3, "maintain": 1}},
            "mode_action_irreversibility_counts": {dominant_mode: {"increase": 2, "maintain": 1}},
            "uncertainty_loss_correlation": 0.4,
            "immune_intervention_rate": 0.2,
            "failure_mode_mix": {dominant_mode: 1.0},
            "time_to_failure_by_mode": {dominant_mode: {"mean": 5.0, "p50": 4.0}},
            "safe_encounters": 0,
            "dominant_mode": dominant_mode,
        },
    )


def test_scar_decay_healing_and_guardrail():
    recent = RetrievedEpisode(
        similarity=0.9,
        episode=_episode("ep_recent", "LIQUIDITY_CASCADE"),
        age_days=1.0,
        safe_encounters=0.0,
    )
    healed = RetrievedEpisode(
        similarity=0.9,
        episode=_episode("ep_old", "LIQUIDITY_CASCADE"),
        age_days=120.0,
        safe_encounters=6.0,
    )

    prof_decay = build_scar_profile(
        [recent, healed],
        similarity_threshold=0.5,
        decay_lambda_time=0.03,
        decay_lambda_heal=0.25,
        min_weight=0.10,
        calibration_quality=0.5,
        disable_decay=False,
    )
    assert prof_decay is not None
    assert prof_decay.decay_weight_mean < 0.9
    # High-irreversibility modes retain non-trivial floor.
    assert prof_decay.scar_weight_summary["min"] >= 0.10

    prof_no_decay = build_scar_profile(
        [recent, healed],
        similarity_threshold=0.5,
        decay_lambda_time=0.03,
        decay_lambda_heal=0.25,
        min_weight=0.10,
        calibration_quality=0.5,
        disable_decay=True,
    )
    assert prof_no_decay is not None
    assert prof_no_decay.decay_weight_mean >= prof_decay.decay_weight_mean
