from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from amcs.common.types import InternalState, Observation, Outcome
from amcs.learning_plane.control.hierarchical.agent import CandidateAMCSAgent, CandidateRuntimeConfig
from amcs.learning_plane.control.hierarchical.alpha import AlphaAdvisor, AlphaAdvisorConfig


def _obs(
    ts: datetime,
    close: float = 100.0,
    funding_rate: float = 0.0,
    realized_vol: float = 0.01,
    returns_1: float = 0.0005,
) -> Observation:
    return Observation(
        timestamp=ts,
        open=close,
        high=close * 1.001,
        low=close * 0.999,
        close=close,
        volume=1_000.0,
        funding_rate=funding_rate,
        bid_ask_spread=0.001,
        returns_1=returns_1,
        returns_3=0.0010,
        returns_12=0.0020,
        realized_vol=realized_vol,
        vol_of_vol=0.002,
        liquidity_proxy=0.25,
        trend_proxy=0.02,
    )


def _base_cfg(**overrides: object) -> CandidateRuntimeConfig:
    cfg = CandidateRuntimeConfig(
        seed=7,
        latent_dim=16,
        counterfactual_horizon=6,
        counterfactual_samples=8,
        memory_lineage_glob=None,
        recovery_wounded_threshold=0.08,
        recovery_watermark=0.05,
        recovery_probation_delay_time=2,
        recovery_clean_time=2,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


def test_alpha_disabled_does_not_change_proposal() -> None:
    ts = datetime(2025, 1, 1, tzinfo=timezone.utc)
    obs = _obs(ts=ts, close=100.0, funding_rate=0.0002, realized_vol=0.015)
    internal = InternalState(exposure=0.15, drawdown=0.01, equity=0.99, peak_equity=1.0)

    a = CandidateAMCSAgent(_base_cfg(alpha_enabled=False))
    b = CandidateAMCSAgent(
        _base_cfg(
            alpha_enabled=False,
            alpha_trend_ema_slow_steps=96,
            alpha_trend_smoothing=0.9,
            alpha_carry_smoothing=0.9,
            alpha_vol_median_window_steps=96,
            alpha_vol_rise_lookback_steps=4,
            alpha_vol_filter_floor=0.05,
            alpha_trend_weight=0.1,
            alpha_carry_weight=0.1,
            alpha_vol_weight=0.8,
        )
    )

    a.observe(obs, internal)
    b.observe(obs, internal)
    pa = a.propose_action()
    pb = b.propose_action()
    cta = a.decision_context()
    ctb = b.decision_context()

    assert pa.target_exposure == pytest.approx(pb.target_exposure)
    assert pa.urgency == pytest.approx(pb.urgency)
    assert pa.uncertainty == pytest.approx(pb.uncertainty)
    assert pa.posture == pb.posture
    assert cta["alpha_enabled"] is False
    assert ctb["alpha_enabled"] is False
    assert cta["alpha_bias"] == pytest.approx(1.0)
    assert ctb["alpha_bias"] == pytest.approx(1.0)
    assert cta["alpha_adjusted_target_exposure"] == pytest.approx(cta["alpha_base_target_exposure"])
    assert ctb["alpha_adjusted_target_exposure"] == pytest.approx(ctb["alpha_base_target_exposure"])


def test_alpha_components_are_present_when_enabled() -> None:
    ts = datetime(2025, 1, 1, tzinfo=timezone.utc)
    agent = CandidateAMCSAgent(_base_cfg(alpha_enabled=True))
    internal = InternalState(exposure=0.0, drawdown=0.0)

    for i in range(6):
        obs = _obs(
            ts=ts + timedelta(minutes=5 * i),
            close=100.0 + i,
            funding_rate=-0.0003 if i % 2 == 0 else 0.0002,
            realized_vol=0.01 + 0.001 * i,
        )
        agent.observe(obs, internal)
        proposal = agent.propose_action()
        ctx = agent.decision_context()
        assert -1.0 <= float(ctx["alpha_trend_bias"]) <= 1.0
        assert -1.0 <= float(ctx["alpha_carry_bias"]) <= 1.0
        assert -1.0 <= float(ctx["alpha_mean_reversion_bias"]) <= 1.0
        assert -1.0 <= float(ctx["alpha_downside_volatility_bias"]) <= 1.0
        assert -1.0 <= float(ctx["alpha_skew_asymmetry_bias"]) <= 1.0
        assert 0.0 <= float(ctx["alpha_vol_filter"]) <= 1.0
        assert 0.0 <= float(ctx["alpha_chop_confidence"]) <= 1.0
        assert 0.0 <= float(ctx["alpha_downside_volatility_confidence"]) <= 1.0
        assert 0.0 <= float(ctx["alpha_skew_asymmetry_confidence"]) <= 1.0
        assert -1.0 <= float(ctx["alpha_bias"]) <= 1.0
        signals = dict(ctx["alpha_advisor_signals"])
        confidences = dict(ctx["alpha_advisor_confidences"])
        for aid in (
            "trend",
            "carry",
            "vol",
            "mean_reversion",
            "chop_detector",
            "downside_volatility",
            "skew_asymmetry",
            "vol_risk_premia",
            "funding_pressure",
        ):
            assert aid in signals
            assert aid in confidences
        assert float(confidences["trend"]) <= float(confidences["chop_detector"]) + 1e-12
        assert proposal.target_exposure == pytest.approx(float(ctx["alpha_adjusted_target_exposure"]))


def test_counterfactual_path_matches_when_contribution_zero() -> None:
    ts = datetime(2025, 1, 1, tzinfo=timezone.utc)
    agent = CandidateAMCSAgent(
        _base_cfg(
            alpha_enabled=True,
            alpha_maturation_enabled=False,
            alpha_mean_reversion_weight=0.0,
            alpha_chop_weight=0.0,
            alpha_downside_volatility_weight=0.0,
        )
    )
    internal = InternalState(exposure=0.1, drawdown=0.0, equity=1.0, peak_equity=1.0)
    obs = _obs(ts=ts, close=101.0, returns_1=0.001, realized_vol=0.01)
    agent.observe(obs, internal)
    proposal = agent.propose_action()
    ctx = agent.decision_context()
    cf_exposure = (ctx.get("alpha_counterfactual_exposure_by_advisor", {}) or {}).get(
        "mean_reversion", 0.0
    )
    contrib = (ctx.get("alpha_advisor_contributions", {}) or {}).get("mean_reversion", 0.0)
    assert float(contrib) == pytest.approx(0.0, abs=1e-12)
    assert float(cf_exposure) == pytest.approx(float(proposal.target_exposure), abs=1e-9)


def test_downside_volatility_advisor_synthetic_sequences() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        downside_window_steps=32,
        downside_confidence_power=1.5,
    )

    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)

    up = AlphaAdvisor(cfg)
    snap_up = None
    for i in range(64):
        r_up = -0.0002 if (i % 16 == 0) else 0.0015
        snap_up = up.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 + i * 0.2,
                returns_1=r_up,
                realized_vol=0.01,
            )
        )
    assert snap_up is not None
    assert float(snap_up.downside_volatility_bias) > 0.0
    assert 0.0 <= float(snap_up.downside_volatility_confidence) <= 1.0

    down = AlphaAdvisor(cfg)
    snap_down = None
    for i in range(64):
        r_down = 0.0002 if (i % 16 == 0) else -0.0020
        snap_down = down.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 - i * 0.2,
                returns_1=r_down,
                realized_vol=0.02,
            )
        )
    assert snap_down is not None
    assert float(snap_down.downside_volatility_bias) < 0.0
    assert 0.0 <= float(snap_down.downside_volatility_confidence) <= 1.0

    flat = AlphaAdvisor(cfg)
    snap_flat = None
    for i in range(64):
        snap_flat = flat.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0,
                returns_1=0.0,
                realized_vol=0.005,
            )
        )
    assert snap_flat is not None
    assert abs(float(snap_flat.downside_volatility_bias)) < 1e-6


def test_downside_confidence_increases_when_downside_dominates() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        downside_window_steps=32,
        downside_confidence_power=1.5,
    )
    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)

    mixed = AlphaAdvisor(cfg)
    snap_mixed = None
    for i in range(64):
        r = 0.001 if i % 2 == 0 else -0.001
        snap_mixed = mixed.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 + i * 0.01,
                returns_1=r,
                realized_vol=0.01,
            )
        )

    downside = AlphaAdvisor(cfg)
    snap_downside = None
    for i in range(64):
        snap_downside = downside.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 - i * 0.05,
                returns_1=-0.003,
                realized_vol=0.02,
            )
        )

    assert snap_mixed is not None
    assert snap_downside is not None
    assert float(snap_downside.downside_volatility_confidence) > float(
        snap_mixed.downside_volatility_confidence
    )


def test_vol_risk_premia_signal_rises_on_spike_decay() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        vol_risk_short_window_steps=32,
        vol_risk_long_window_steps=96,
    )
    advisor = AlphaAdvisor(cfg)
    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)

    snap = None
    max_bias = 0.0
    max_conf = 0.0
    # Build low-vol baseline first.
    for i in range(120):
        r = 0.001 if i % 2 == 0 else -0.001
        snap = advisor.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 + (0.2 if i % 2 == 0 else -0.2),
                returns_1=r,
                realized_vol=0.006,
                funding_rate=0.0,
            )
        )
    # Inject a volatility spike.
    for i in range(120, 150):
        r = 0.009 if i % 2 == 0 else -0.009
        snap = advisor.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=101.0 + (0.3 if i % 2 == 0 else -0.3),
                returns_1=r,
                realized_vol=0.03,
                funding_rate=0.0,
            )
        )
    assert snap is not None

    # Then feed decaying volatility while funding remains benign.
    for i in range(150, 190):
        r = 0.006 if i % 2 == 0 else -0.006
        snap = advisor.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=102.0 + (0.05 if i % 2 == 0 else -0.05),
                returns_1=r,
                realized_vol=0.02,
                funding_rate=0.0,
            )
        )
        max_bias = max(max_bias, float(snap.vol_risk_premia_bias))
        max_conf = max(max_conf, float(snap.vol_risk_premia_confidence))
    assert snap is not None
    assert max_bias > 0.0
    assert 0.0 <= max_conf <= 1.0


def test_vol_risk_premia_confidence_reduced_by_uncertainty() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        vol_risk_short_window_steps=24,
        vol_risk_long_window_steps=96,
    )
    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)

    low_u = AlphaAdvisor(cfg)
    high_u = AlphaAdvisor(cfg)
    snap_low = None
    snap_high = None
    for i in range(140):
        # high->lower realized volatility path to trigger decay logic.
        amp = 0.007 if i < 100 else 0.002
        r = amp if i % 2 == 0 else -amp
        obs = _obs(
            ts=ts0 + timedelta(minutes=5 * i),
            close=100.0 + (0.1 if i % 2 == 0 else -0.1),
            returns_1=r,
            realized_vol=0.02 if i < 100 else 0.01,
            funding_rate=0.0,
        )
        snap_low = low_u.update(obs, uncertainty=0.1)
        snap_high = high_u.update(obs, uncertainty=0.9)
    assert snap_low is not None
    assert snap_high is not None
    assert float(snap_low.vol_risk_premia_confidence) >= float(
        snap_high.vol_risk_premia_confidence
    )


def test_vol_risk_premia_suppressed_by_adverse_funding() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        vol_risk_short_window_steps=24,
        vol_risk_long_window_steps=96,
    )
    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    benign = AlphaAdvisor(cfg)
    adverse = AlphaAdvisor(cfg)

    snap_benign = None
    snap_adverse = None
    for i in range(160):
        amp = 0.006 if i < 120 else 0.002
        r = amp if i % 2 == 0 else -amp
        obs_benign = _obs(
            ts=ts0 + timedelta(minutes=5 * i),
            close=100.0 + (0.08 if i % 2 == 0 else -0.08),
            returns_1=r,
            realized_vol=0.02 if i < 120 else 0.01,
            funding_rate=0.0,
        )
        obs_adverse = obs_benign.model_copy(update={"funding_rate": 0.0015})
        snap_benign = benign.update(obs_benign, uncertainty=0.1)
        snap_adverse = adverse.update(obs_adverse, uncertainty=0.1)

    assert snap_benign is not None
    assert snap_adverse is not None
    assert float(snap_benign.vol_risk_premia_bias) >= float(
        snap_adverse.vol_risk_premia_bias
    )


def test_skew_asymmetry_signal_negative_when_downside_dominates() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        skew_window_steps=64,
    )
    advisor = AlphaAdvisor(cfg)
    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)

    snap = None
    for i in range(160):
        r = -0.003 if i % 2 == 0 else 0.0005
        snap = advisor.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 - i * 0.03,
                returns_1=r,
                realized_vol=0.02,
            ),
            uncertainty=0.1,
        )
    assert snap is not None
    assert float(snap.skew_asymmetry_bias) < 0.0


def test_skew_asymmetry_signal_positive_when_upside_dominates() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        skew_window_steps=64,
    )
    advisor = AlphaAdvisor(cfg)
    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)

    snap = None
    for i in range(160):
        r = 0.003 if i % 2 == 0 else -0.0005
        snap = advisor.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 + i * 0.03,
                returns_1=r,
                realized_vol=0.02,
            ),
            uncertainty=0.1,
        )
    assert snap is not None
    assert float(snap.skew_asymmetry_bias) > 0.0


def test_skew_asymmetry_confidence_increases_with_persistence() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        skew_window_steps=64,
    )
    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)

    alternating = AlphaAdvisor(cfg)
    snap_alt = None
    for i in range(180):
        # Flip asymmetry sign frequently to lower persistence.
        if i % 2 == 0:
            r = 0.003
        else:
            r = -0.003
        snap_alt = alternating.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 + (0.1 if i % 2 == 0 else -0.1),
                returns_1=r,
                realized_vol=0.02,
            ),
            uncertainty=0.1,
        )

    persistent = AlphaAdvisor(cfg)
    snap_persistent = None
    for i in range(180):
        r = -0.003 if i % 2 == 0 else 0.0005
        snap_persistent = persistent.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 - i * 0.02,
                returns_1=r,
                realized_vol=0.02,
            ),
            uncertainty=0.1,
        )

    assert snap_alt is not None
    assert snap_persistent is not None
    assert float(snap_persistent.skew_asymmetry_confidence) > float(
        snap_alt.skew_asymmetry_confidence
    )


def test_skew_asymmetry_confidence_reduced_by_uncertainty() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        skew_window_steps=64,
    )
    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    low_u = AlphaAdvisor(cfg)
    high_u = AlphaAdvisor(cfg)

    snap_low = None
    snap_high = None
    for i in range(160):
        r = -0.003 if i % 2 == 0 else 0.0005
        obs = _obs(
            ts=ts0 + timedelta(minutes=5 * i),
            close=100.0 - i * 0.02,
            returns_1=r,
            realized_vol=0.02,
        )
        snap_low = low_u.update(obs, uncertainty=0.1)
        snap_high = high_u.update(obs, uncertainty=0.9)

    assert snap_low is not None
    assert snap_high is not None
    assert float(snap_low.skew_asymmetry_confidence) > float(
        snap_high.skew_asymmetry_confidence
    )


def test_funding_pressure_signal_negative_when_funding_z_positive() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        funding_pressure_window_steps=64,
        funding_pressure_persistence_steps=32,
    )
    advisor = AlphaAdvisor(cfg)
    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)

    snap = None
    for i in range(160):
        funding = 0.0 if i < 120 else 0.003
        snap = advisor.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 + 0.01 * i,
                returns_1=0.0005,
                realized_vol=0.01,
                funding_rate=funding,
            ),
            uncertainty=0.1,
        )
    assert snap is not None
    assert float(snap.funding_pressure_bias) < 0.0


def test_funding_pressure_signal_positive_when_funding_z_negative() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        funding_pressure_window_steps=64,
        funding_pressure_persistence_steps=32,
    )
    advisor = AlphaAdvisor(cfg)
    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)

    snap = None
    for i in range(160):
        funding = 0.0 if i < 120 else -0.003
        snap = advisor.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 - 0.01 * i,
                returns_1=-0.0005,
                realized_vol=0.01,
                funding_rate=funding,
            ),
            uncertainty=0.1,
        )
    assert snap is not None
    assert float(snap.funding_pressure_bias) > 0.0


def test_funding_pressure_confidence_increases_with_persistence_and_magnitude() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        funding_pressure_window_steps=64,
        funding_pressure_persistence_steps=32,
    )
    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)

    weak = AlphaAdvisor(cfg)
    weak_snap = None
    for i in range(160):
        funding = 0.0 if i < 120 else 0.0006
        weak_snap = weak.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 + 0.01 * i,
                returns_1=0.0005,
                realized_vol=0.01,
                funding_rate=funding,
            ),
            uncertainty=0.1,
        )

    strong = AlphaAdvisor(cfg)
    strong_snap = None
    for i in range(160):
        funding = 0.0 if i < 120 else 0.003
        strong_snap = strong.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 + 0.01 * i,
                returns_1=0.0005,
                realized_vol=0.01,
                funding_rate=funding,
            ),
            uncertainty=0.1,
        )

    assert weak_snap is not None
    assert strong_snap is not None
    assert float(strong_snap.funding_pressure_confidence) > float(
        weak_snap.funding_pressure_confidence
    )


def test_funding_pressure_confidence_reduced_by_uncertainty() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        funding_pressure_window_steps=64,
        funding_pressure_persistence_steps=32,
    )
    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)

    low_u = AlphaAdvisor(cfg)
    high_u = AlphaAdvisor(cfg)
    snap_low = None
    snap_high = None
    for i in range(160):
        funding = 0.0 if i < 120 else 0.003
        obs = _obs(
            ts=ts0 + timedelta(minutes=5 * i),
            close=100.0 + 0.01 * i,
            returns_1=0.0005,
            realized_vol=0.01,
            funding_rate=funding,
        )
        snap_low = low_u.update(obs, uncertainty=0.1)
        snap_high = high_u.update(obs, uncertainty=0.9)

    assert snap_low is not None
    assert snap_high is not None
    assert float(snap_low.funding_pressure_confidence) > float(
        snap_high.funding_pressure_confidence
    )


def test_structural_advisor_does_not_override_governance() -> None:
    ts = datetime(2025, 1, 1, tzinfo=timezone.utc)
    agent = CandidateAMCSAgent(
        _base_cfg(
            alpha_enabled=True,
            shadow_mode_uncertainty=0.0,
            no_increase_uncertainty=0.0,
        )
    )
    internal = InternalState(exposure=0.8, drawdown=0.0, equity=1.0, peak_equity=1.0)
    obs = _obs(ts=ts, close=100.0, returns_1=-0.003, realized_vol=0.03)
    agent.observe(obs, internal)
    proposal = agent.propose_action()
    ctx = agent.decision_context()
    assert bool((ctx.get("immune_directive", {}) or {}).get("shadow_mode", False))
    assert float(proposal.target_exposure) == pytest.approx(0.0)


def test_probation_exit_still_occurs_with_alpha_enabled() -> None:
    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    agent = CandidateAMCSAgent(
        _base_cfg(
            alpha_enabled=True,
            no_increase_uncertainty=1.0,
            shadow_mode_uncertainty=1.0,
            low_regime_confidence_threshold=0.0,
            repeated_tail_count=99,
        )
    )

    transitions: list[str] = []
    drawdowns = [0.02, 0.09, 0.07, 0.07, 0.04, 0.03, 0.03]
    internal = InternalState(exposure=0.0, drawdown=drawdowns[0], equity=1.0 - drawdowns[0], peak_equity=1.0)

    for i, dd in enumerate(drawdowns):
        ts = ts0 + timedelta(minutes=5 * i)
        internal = internal.model_copy(
            update={
                "timestamp": ts,
                "drawdown": dd,
                "equity": 1.0 - dd,
                "peak_equity": 1.0,
            }
        )
        obs = _obs(ts=ts, close=100.0 + 0.1 * i, funding_rate=(-1) ** i * 0.0001, realized_vol=0.01)
        agent.observe(obs, internal)
        proposal = agent.propose_action()
        ctx = agent.decision_context()
        transition = str(ctx.get("recovery_transition", ""))
        if transition:
            transitions.append(transition)
        outcome = Outcome(
            timestamp=ts + timedelta(minutes=5),
            return_next=0.0,
            pnl_delta=0.0,
            cost_proxy=0.0,
            equity=1.0 - dd,
            drawdown=dd,
        )
        agent.update(outcome)
        internal = internal.model_copy(update={"exposure": float(proposal.target_exposure)})

    assert "WOUNDED->PROBATION" in transitions
    assert "PROBATION->NORMAL" in transitions
