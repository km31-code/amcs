from __future__ import annotations

from amcs.common.config import ConstitutionConfig
from amcs.common.types import ActionProposal, ImmuneSignal, InternalState, Observation, Posture
from amcs.live_plane.constitution.constraints import ConstitutionLayer


def _obs() -> Observation:
    return Observation(
        timestamp="2022-01-01T00:00:00Z",
        open=100,
        high=101,
        low=99,
        close=100,
        volume=1000,
        funding_rate=0.0,
        bid_ask_spread=0.001,
        returns_1=0.0,
        returns_3=0.0,
        returns_12=0.0,
        realized_vol=0.1,
        vol_of_vol=0.02,
        liquidity_proxy=0.2,
        trend_proxy=0.1,
    )


def _cfg() -> ConstitutionConfig:
    return ConstitutionConfig(
        max_abs_exposure=1.0,
        max_daily_loss_pct=0.03,
        max_drawdown_pct=0.2,
        max_irreversible_prob=0.35,
        drawdown_velocity_limit=0.03,
        liquidity_danger_threshold=0.9,
        novelty_emergency_threshold=0.85,
        drift_emergency_threshold=0.8,
        emergency_drawdown_rising_threshold=0.005,
        shadow_mode_novelty_threshold=0.95,
    )


def test_exposure_clamped():
    layer = ConstitutionLayer(_cfg())
    decision = layer.apply(
        proposal=ActionProposal(target_exposure=2.0, urgency=0.2, posture=Posture.RISK_ON, uncertainty=0.2),
        observation=_obs(),
        internal=InternalState(),
        immune_signal=ImmuneSignal(novelty_score=0.1, calibration_drift=0.0, throttle=1.0),
        drawdown_velocity=0.0,
        daily_loss_pct=0.0,
    )
    assert -1.0 <= decision.final_target_exposure <= 1.0
    assert "MAX_ABS_EXPOSURE" in decision.reason_codes


def test_kill_switch_flattens_exposure():
    layer = ConstitutionLayer(_cfg())
    internal = InternalState(drawdown=0.25)
    decision = layer.apply(
        proposal=ActionProposal(target_exposure=0.8, urgency=0.2, posture=Posture.RISK_ON, uncertainty=0.2),
        observation=_obs(),
        internal=internal,
        immune_signal=ImmuneSignal(novelty_score=0.1, calibration_drift=0.0, throttle=1.0),
        drawdown_velocity=0.0,
        daily_loss_pct=0.0,
    )
    assert decision.final_target_exposure == 0.0
    assert decision.kill_switch_engaged


def test_shadow_mode_override():
    layer = ConstitutionLayer(_cfg())
    decision = layer.apply(
        proposal=ActionProposal(target_exposure=0.8, urgency=0.2, posture=Posture.RISK_ON, uncertainty=0.2),
        observation=_obs(),
        internal=InternalState(),
        immune_signal=ImmuneSignal(novelty_score=0.97, calibration_drift=0.0, throttle=1.0, shadow_mode=False),
        drawdown_velocity=0.0,
        daily_loss_pct=0.0,
    )
    assert decision.final_target_exposure == 0.0
    assert decision.shadow_mode
    assert decision.final_posture == Posture.SHADOW


def test_immune_blocks_exposure_increase():
    layer = ConstitutionLayer(_cfg())
    decision = layer.apply(
        proposal=ActionProposal(target_exposure=0.9, urgency=0.2, posture=Posture.RISK_ON, uncertainty=0.2),
        observation=_obs(),
        internal=InternalState(exposure=0.25),
        immune_signal=ImmuneSignal(
            novelty_score=0.1,
            calibration_drift=0.0,
            throttle=1.0,
            allowed_actions=["maintain", "reduce", "flatten"],
            block_increase=True,
        ),
        drawdown_velocity=0.0,
        daily_loss_pct=0.0,
    )
    assert decision.final_target_exposure <= 0.25
    assert "IMMUNE_NO_INCREASE" in decision.reason_codes or "IMMUNE_ACTION_SET" in decision.reason_codes


def test_immune_posture_and_max_exposure_override():
    layer = ConstitutionLayer(_cfg())
    decision = layer.apply(
        proposal=ActionProposal(target_exposure=0.6, urgency=0.2, posture=Posture.RISK_ON, uncertainty=0.2),
        observation=_obs(),
        internal=InternalState(exposure=0.2),
        immune_signal=ImmuneSignal(
            novelty_score=0.1,
            calibration_drift=0.0,
            throttle=1.0,
            max_exposure=0.1,
            posture_override=Posture.CAPITAL_PRESERVATION,
        ),
        drawdown_velocity=0.0,
        daily_loss_pct=0.0,
    )
    assert abs(decision.final_target_exposure) <= 0.1
    assert decision.final_posture == Posture.CAPITAL_PRESERVATION


def test_irreversible_state_avoidance_override():
    layer = ConstitutionLayer(_cfg())
    decision = layer.apply(
        proposal=ActionProposal(target_exposure=0.8, urgency=0.2, posture=Posture.RISK_ON, uncertainty=0.2),
        observation=_obs(),
        internal=InternalState(exposure=0.8),
        immune_signal=ImmuneSignal(
            novelty_score=0.1,
            calibration_drift=0.0,
            throttle=1.0,
            irreversibility_probability=0.9,
        ),
        drawdown_velocity=0.0,
        daily_loss_pct=0.0,
    )
    assert abs(decision.final_target_exposure) < 0.8
    assert "IRREVERSIBLE_STATE_AVOIDANCE" in decision.reason_codes
