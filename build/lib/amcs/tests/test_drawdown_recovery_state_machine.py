from __future__ import annotations

from collections import deque
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import numpy as np

from amcs.common.types import ActionName, Outcome, RegimeState
from amcs.learning_plane.control.hierarchical.recovery import RecoveryController
from amcs.learning_plane.immune_system.reflexive import ReflexiveImmuneConfig, ReflexiveImmuneSystem


def _benign_outcome(ts: datetime, drawdown: float) -> Outcome:
    return Outcome(
        timestamp=ts,
        return_next=0.0005,
        pnl_delta=0.0005,
        cost_proxy=0.0,
        equity=1.0 - drawdown,
        drawdown=drawdown,
    )


def test_drawdown_recovery_state_machine() -> None:
    cfg = ReflexiveImmuneConfig(
        no_increase_uncertainty=0.75,
        shadow_mode_uncertainty=0.96,
        wounded_threshold=0.08,
        recovery_watermark=0.05,
        probation_delay_time=2,
        recovery_clean_time=2,
        probation_exposure_scale=0.5,
        kill_drawdown_pct=0.2,
        irreversibility_breach_threshold=0.35,
    )
    immune = ReflexiveImmuneSystem(cfg)
    regime = RegimeState(regime_id="R0", regime_embedding=[1.0], confidence=0.9, transition_entropy=0.1)

    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    outcomes = [_benign_outcome(t0, drawdown=0.01)]

    d0 = immune.evaluate(
        z_t=[0.0] * 16,
        u_t=0.2,
        regime_state=regime,
        recent_outcomes=outcomes,
        world_model_calibration=0.05,
        current_drawdown=0.02,
        recent_irreversibility=0.1,
    )
    assert d0.drawdown_state == "NORMAL"
    assert d0.recovery_transition == ""

    d1 = immune.evaluate(
        z_t=[0.0] * 16,
        u_t=0.2,
        regime_state=regime,
        recent_outcomes=outcomes,
        world_model_calibration=0.05,
        current_drawdown=0.09,
        recent_irreversibility=0.1,
    )
    assert d1.drawdown_state == "WOUNDED"
    assert d1.recovery_transition == "NORMAL->WOUNDED"
    assert d1.recovery_event
    assert d1.recovery_exploration_scale <= 0.5
    assert d1.recovery_uncertainty_multiplier > 1.0

    outcomes.append(_benign_outcome(t0 + timedelta(minutes=5), drawdown=0.09))
    d2 = immune.evaluate(
        z_t=[0.0] * 16,
        u_t=0.2,
        regime_state=regime,
        recent_outcomes=outcomes,
        world_model_calibration=0.05,
        current_drawdown=0.07,
        recent_irreversibility=0.1,
    )
    assert d2.drawdown_state == "WOUNDED"

    outcomes.append(_benign_outcome(t0 + timedelta(minutes=10), drawdown=0.07))
    d3 = immune.evaluate(
        z_t=[0.0] * 16,
        u_t=0.2,
        regime_state=regime,
        recent_outcomes=outcomes,
        world_model_calibration=0.05,
        current_drawdown=0.07,
        recent_irreversibility=0.1,
    )
    assert d3.drawdown_state == "PROBATION"
    assert d3.recovery_transition == "WOUNDED->PROBATION"
    assert d3.recovery_exploration_scale >= 0.5

    outcomes.append(_benign_outcome(t0 + timedelta(minutes=15), drawdown=0.04))
    d4 = immune.evaluate(
        z_t=[0.0] * 16,
        u_t=0.2,
        regime_state=regime,
        recent_outcomes=outcomes,
        world_model_calibration=0.05,
        current_drawdown=0.04,
        recent_irreversibility=0.1,
    )
    assert d4.drawdown_state == "PROBATION"

    outcomes.append(_benign_outcome(t0 + timedelta(minutes=20), drawdown=0.03))
    d5 = immune.evaluate(
        z_t=[0.0] * 16,
        u_t=0.2,
        regime_state=regime,
        recent_outcomes=outcomes,
        world_model_calibration=0.05,
        current_drawdown=0.03,
        recent_irreversibility=0.1,
    )
    assert d5.drawdown_state == "NORMAL"
    assert d5.recovery_transition == "PROBATION->NORMAL"

    d6 = immune.evaluate(
        z_t=[0.0] * 16,
        u_t=0.4,
        regime_state=regime,
        recent_outcomes=outcomes,
        world_model_calibration=0.05,
        current_drawdown=0.25,
        recent_irreversibility=0.2,
    )
    assert d6.drawdown_state == "KILLED"
    assert d6.max_exposure == 0.0
    assert d6.allowed_actions == [ActionName.FLATTEN]
    assert d6.risk_budget_multiplier == 0.0

    # Recovery state machine must remain within constitution-like bounds.
    assert 0.0 <= d6.recovery_exploration_scale <= 1.0
    assert d6.recovery_uncertainty_multiplier >= 1.0


def test_post_damage_recovery_controller_activation() -> None:
    cfg = SimpleNamespace(
        enabled=True,
        max_drawdown_recovery_threshold=0.12,
        max_uncertainty=0.20,
        max_irreversibility=0.05,
        min_regime_confidence=0.60,
        cooldown_steps=2,
        target_exposure_cap=0.06,
        ramp_rate=0.01,
    )
    rc = RecoveryController(cfg)

    # Start in deep drawdown and recent immune throttle: recovery must stay inactive.
    eq = [1.0, 0.85]
    d0 = rc.evaluate(
        equity_curve=eq,
        exposure=0.0,
        uncertainty=0.18,
        regime_confidence=0.7,
        irreversibility_prob=0.04,
        binding_gate="IMMUNE_THROTTLE",
        time_index=0,
    )
    assert not d0.recovery_active

    # Drawdown stabilizes but cooldown still blocks recovery.
    eq.extend([0.90, 0.91])
    d1 = rc.evaluate(
        equity_curve=eq,
        exposure=0.0,
        uncertainty=0.17,
        regime_confidence=0.72,
        irreversibility_prob=0.03,
        binding_gate="NONE",
        time_index=1,
    )
    assert not d1.recovery_active
    assert d1.reason_code == "RECOVERY_BLOCK_COOLDOWN"

    # Cooldown elapsed with calm conditions: recovery activates.
    eq.extend([0.92, 0.93, 0.94])
    d2 = rc.evaluate(
        equity_curve=eq,
        exposure=0.0,
        uncertainty=0.12,
        regime_confidence=0.8,
        irreversibility_prob=0.02,
        binding_gate="NONE",
        time_index=3,
    )
    assert d2.recovery_active
    assert d2.learning_reenabled
    assert 0.0 <= d2.target_exposure_cap <= cfg.target_exposure_cap

    # Safety spike should deactivate recovery.
    eq.extend([0.93, 0.92])
    d3 = rc.evaluate(
        equity_curve=eq,
        exposure=0.01,
        uncertainty=0.35,
        regime_confidence=0.8,
        irreversibility_prob=0.03,
        binding_gate="NONE",
        time_index=4,
    )
    assert not d3.recovery_active
    assert d3.reason_code == "RECOVERY_BLOCK_UNCERTAINTY"


def test_recovery_state_resume_mid_history_exits_probation() -> None:
    cfg = ReflexiveImmuneConfig(
        no_increase_uncertainty=0.75,
        wounded_threshold=0.08,
        recovery_watermark=0.05,
        probation_delay_time=2,
        recovery_clean_time=2,
        probation_exposure_scale=0.5,
        kill_drawdown_pct=0.2,
        irreversibility_breach_threshold=0.35,
    )
    immune = ReflexiveImmuneSystem(cfg)
    immune.load_state_dict(
        {
            "drawdown_state": "PROBATION",
            "wounded_calm_steps": 2,
            "probation_clean_steps": 0,
            "recovery_events": 1,
        }
    )
    regime = RegimeState(regime_id="R0", regime_embedding=[1.0], confidence=0.9, transition_entropy=0.1)
    t0 = datetime(2024, 2, 1, tzinfo=timezone.utc)
    outcomes = [_benign_outcome(t0, drawdown=0.04), _benign_outcome(t0 + timedelta(minutes=5), drawdown=0.04)]

    d0 = immune.evaluate(
        z_t=[0.0] * 16,
        u_t=0.2,
        regime_state=regime,
        recent_outcomes=outcomes,
        world_model_calibration=0.02,
        current_drawdown=0.04,
        recent_irreversibility=0.1,
    )
    assert d0.drawdown_state == "PROBATION"

    outcomes.append(_benign_outcome(t0 + timedelta(minutes=10), drawdown=0.03))
    d1 = immune.evaluate(
        z_t=[0.0] * 16,
        u_t=0.2,
        regime_state=regime,
        recent_outcomes=outcomes,
        world_model_calibration=0.02,
        current_drawdown=0.03,
        recent_irreversibility=0.1,
    )
    assert d1.drawdown_state == "NORMAL"
    assert d1.recovery_transition == "PROBATION->NORMAL"


def test_probation_exits_under_calm_drawdown_plateau() -> None:
    cfg = ReflexiveImmuneConfig(
        no_increase_uncertainty=0.75,
        shadow_mode_uncertainty=0.96,
        wounded_threshold=0.08,
        recovery_watermark=0.05,
        probation_delay_time=96,
        recovery_clean_time=96,
        probation_exposure_scale=0.5,
        kill_drawdown_pct=0.2,
        irreversibility_breach_threshold=0.35,
    )
    immune = ReflexiveImmuneSystem(cfg)
    regime = RegimeState(regime_id="R0", regime_embedding=[1.0], confidence=0.9, transition_entropy=0.1)
    outcomes: deque[Outcome] = deque(maxlen=256)
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)

    entered_probation = 0
    exited_probation = 0
    probation_entry_step: int | None = None
    probation_exit_step: int | None = None
    probation_steps = 0
    recovery_activation_count = 0

    for step in range(60_900):
        if step < 57_533:
            drawdown = 0.02
        else:
            # Reproduce real-run calm plateau where drawdown stays above probation entry
            # by a tiny amount and drifts slowly.
            drawdown = 0.08020 + (step - 57_533) * 1e-8
        ts = t0 + timedelta(minutes=5 * step)
        outcomes.append(_benign_outcome(ts, drawdown=drawdown))
        d = immune.evaluate(
            z_t=[0.0] * 16,
            u_t=0.2,
            regime_state=regime,
            recent_outcomes=list(outcomes),
            world_model_calibration=0.01,
            current_drawdown=drawdown,
            recent_irreversibility=0.01,
        )
        if d.recovery_transition == "WOUNDED->PROBATION":
            entered_probation += 1
            probation_entry_step = step
        if d.drawdown_state == "PROBATION":
            probation_steps += 1
        if d.recovery_transition == "PROBATION->NORMAL":
            exited_probation += 1
            if probation_exit_step is None:
                probation_exit_step = step
        if d.drawdown_state == "PROBATION":
            recovery_activation_count += 1

    assert entered_probation == 1
    assert exited_probation >= 1
    assert exited_probation == 1
    assert probation_entry_step is not None
    assert probation_exit_step is not None
    assert probation_exit_step - probation_entry_step <= 2 * int(cfg.recovery_clean_time)
    assert not (
        probation_steps > 50_000 and recovery_activation_count > 10_000
    )


def test_meaningful_exposure_epsilon_filters_numerical_dust() -> None:
    eps = 1e-4
    exposure = np.array([0.0, 1e-13, -7e-9, 8e-6, 9e-5, 2e-4, -1e-3], dtype=float)
    meaningful = np.abs(exposure) > eps
    nonzero_ratio = float(np.mean(meaningful))
    flatness_ratio = float(np.mean(~meaningful))

    assert meaningful.tolist() == [False, False, False, False, False, True, True]
    assert nonzero_ratio == 2.0 / 7.0
    assert flatness_ratio == 5.0 / 7.0


def test_probation_exit_hysteresis_blocks_immediate_reentry_until_new_damage() -> None:
    cfg = ReflexiveImmuneConfig(
        no_increase_uncertainty=0.75,
        shadow_mode_uncertainty=0.96,
        wounded_threshold=0.08,
        recovery_watermark=0.05,
        probation_delay_time=2,
        recovery_clean_time=2,
        probation_exposure_scale=0.5,
        kill_drawdown_pct=0.2,
        irreversibility_breach_threshold=0.35,
        rising_drawdown_threshold=0.01,
    )
    immune = ReflexiveImmuneSystem(cfg)
    regime = RegimeState(regime_id="R0", regime_embedding=[1.0], confidence=0.9, transition_entropy=0.1)
    t0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
    outcomes: list[Outcome] = []

    def eval_step(step: int, drawdown: float) -> str:
        ts = t0 + timedelta(minutes=5 * step)
        outcomes.append(_benign_outcome(ts, drawdown=drawdown))
        d = immune.evaluate(
            z_t=[0.0] * 16,
            u_t=0.2,
            regime_state=regime,
            recent_outcomes=outcomes[-128:],
            world_model_calibration=0.01,
            current_drawdown=drawdown,
            recent_irreversibility=0.01,
        )
        return str(d.recovery_transition)

    # Enter wounded/probation/normal.
    tr0 = eval_step(0, 0.0810)
    tr1 = eval_step(1, 0.0810)
    tr2 = eval_step(2, 0.0811)
    tr3 = eval_step(3, 0.0811)
    tr4 = eval_step(4, 0.0812)
    assert tr0 == "NORMAL->WOUNDED"
    assert tr2 == "WOUNDED->PROBATION"
    assert tr4 == "PROBATION->NORMAL"

    # Mild deterioration after exit (< hysteresis) should not re-enter wounded.
    mild_reentry = []
    for i in range(5, 25):
        mild_reentry.append(eval_step(i, 0.0890))
    assert all(tr != "NORMAL->WOUNDED" for tr in mild_reentry)

    # Materially worse drawdown (> hysteresis) should re-enter wounded.
    tr_bad = eval_step(25, 0.1825)
    assert tr_bad == "NORMAL->WOUNDED"
