from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from amcs.common.types import Observation
from amcs.learning_plane.control.hierarchical.alpha import (
    AlphaAdvisor,
    AlphaAdvisorConfig,
    AlphaMaturationController,
)


def _obs(ts: datetime, close: float, funding_rate: float, realized_vol: float) -> Observation:
    return Observation(
        timestamp=ts,
        open=close,
        high=close * 1.001,
        low=close * 0.999,
        close=close,
        volume=1_000.0,
        funding_rate=funding_rate,
        bid_ask_spread=0.001,
        returns_1=0.0005,
        returns_3=0.001,
        returns_12=0.002,
        realized_vol=realized_vol,
        vol_of_vol=0.002,
        liquidity_proxy=0.25,
        trend_proxy=0.02,
    )


def test_maturation_updates_weights_in_calm() -> None:
    ctrl = AlphaMaturationController(
        advisor_ids=[
            "trend",
            "carry",
            "vol",
            "mean_reversion",
            "chop_detector",
            "downside_volatility",
            "skew_asymmetry",
            "vol_risk_premia",
            "funding_pressure",
        ],
        base_weights={
            "trend": 0.5,
            "carry": 0.3,
            "vol": 0.2,
            "mean_reversion": 0.0,
            "chop_detector": 0.0,
            "downside_volatility": 0.0,
            "skew_asymmetry": 0.0,
            "vol_risk_premia": 0.0,
            "funding_pressure": 0.0,
        },
        enabled=True,
        update_every_steps=4,
        score_window_steps=8,
        ema_alpha=1.0,
        floor_weight=0.01,
    )

    for _ in range(8):
        ctrl.observe_outcome(
            advisor_products={
                "trend": -0.8,
                "carry": 1.0,
                "vol": 0.2,
                "mean_reversion": 0.3,
                "chop_detector": 0.4,
                "downside_volatility": 0.5,
                "skew_asymmetry": 0.6,
                "vol_risk_premia": 0.6,
                "funding_pressure": 0.6,
            },
            realized_return=0.01,
            safe_for_learning=True,
            drawdown_state="NORMAL",
            uncertainty=0.1,
            uncertainty_threshold=0.75,
        )

    w = ctrl.weights()
    updated, reason, _ = ctrl.last_update_meta()
    assert updated
    assert reason == "UPDATED"
    assert w["carry"] > w["trend"]
    assert w["carry"] > w["vol"]
    assert w["carry"] > w["mean_reversion"]
    assert w["carry"] > w["chop_detector"]
    assert w["carry"] > w["downside_volatility"]
    assert w["carry"] > w["skew_asymmetry"]
    assert w["carry"] > w["vol_risk_premia"]
    assert w["carry"] > w["funding_pressure"]


def test_maturation_update_blocked_in_stress_states_and_high_uncertainty() -> None:
    init = {
        "trend": 0.5,
        "carry": 0.3,
        "vol": 0.2,
        "mean_reversion": 0.0,
        "chop_detector": 0.0,
        "downside_volatility": 0.0,
        "skew_asymmetry": 0.0,
        "vol_risk_premia": 0.0,
        "funding_pressure": 0.0,
    }

    ctrl_state_blocked = AlphaMaturationController(
        advisor_ids=[
            "trend",
            "carry",
            "vol",
            "mean_reversion",
            "chop_detector",
            "downside_volatility",
            "skew_asymmetry",
            "vol_risk_premia",
            "funding_pressure",
        ],
        base_weights=init,
        enabled=True,
        update_every_steps=2,
        score_window_steps=6,
        ema_alpha=1.0,
        floor_weight=0.01,
    )
    w0 = ctrl_state_blocked.weights()
    for _ in range(6):
        ctrl_state_blocked.observe_outcome(
            advisor_products={
                "trend": -0.5,
                "carry": 1.0,
                "vol": 0.1,
                "mean_reversion": 0.4,
                "chop_detector": 0.2,
                "downside_volatility": 0.3,
                "skew_asymmetry": 0.1,
                "vol_risk_premia": 0.1,
                "funding_pressure": 0.1,
            },
            realized_return=0.01,
            safe_for_learning=False,
            drawdown_state="PROBATION",
            uncertainty=0.1,
            uncertainty_threshold=0.75,
        )
    w1 = ctrl_state_blocked.weights()
    updated1, reason1, _ = ctrl_state_blocked.last_update_meta()
    assert not updated1
    assert reason1 == "STATE_BLOCKED"
    assert w1 == pytest.approx(w0)

    ctrl_u_blocked = AlphaMaturationController(
        advisor_ids=[
            "trend",
            "carry",
            "vol",
            "mean_reversion",
            "chop_detector",
            "downside_volatility",
            "skew_asymmetry",
            "vol_risk_premia",
            "funding_pressure",
        ],
        base_weights=init,
        enabled=True,
        update_every_steps=2,
        score_window_steps=6,
        ema_alpha=1.0,
        floor_weight=0.01,
    )
    w2 = ctrl_u_blocked.weights()
    for _ in range(6):
        ctrl_u_blocked.observe_outcome(
            advisor_products={
                "trend": -0.5,
                "carry": 1.0,
                "vol": 0.1,
                "mean_reversion": 0.4,
                "chop_detector": 0.2,
                "downside_volatility": 0.3,
                "skew_asymmetry": 0.1,
                "vol_risk_premia": 0.1,
                "funding_pressure": 0.1,
            },
            realized_return=0.01,
            safe_for_learning=True,
            drawdown_state="NORMAL",
            uncertainty=0.9,
            uncertainty_threshold=0.75,
        )
    w3 = ctrl_u_blocked.weights()
    updated2, reason2, _ = ctrl_u_blocked.last_update_meta()
    assert not updated2
    assert reason2 == "UNCERTAINTY_BLOCKED"
    assert w3 == pytest.approx(w2)


def test_counterfactual_usefulness_positive_when_aligned() -> None:
    ctrl = AlphaMaturationController(
        advisor_ids=["a"],
        base_weights={"a": 1.0},
        enabled=True,
        update_every_steps=4,
        score_window_steps=8,
        ema_alpha=1.0,
        floor_weight=0.01,
    )
    for _ in range(8):
        ctrl.observe_outcome(
            advisor_products={"a": 0.0},
            advisor_delta_pnl={"a": 0.02},
            realized_return=0.0,
            safe_for_learning=True,
            drawdown_state="NORMAL",
            uncertainty=0.1,
            uncertainty_threshold=0.75,
        )
    s = ctrl.usefulness_scores()
    m = ctrl.mean_delta_pnl_scores()
    assert float(m["a"]) > 0.0
    assert float(s["a"]) > 0.0


def test_counterfactual_usefulness_negative_when_anti_aligned() -> None:
    ctrl = AlphaMaturationController(
        advisor_ids=["a"],
        base_weights={"a": 1.0},
        enabled=True,
        update_every_steps=4,
        score_window_steps=8,
        ema_alpha=1.0,
        floor_weight=0.01,
    )
    for _ in range(8):
        ctrl.observe_outcome(
            advisor_products={"a": 0.0},
            advisor_delta_pnl={"a": -0.02},
            realized_return=0.0,
            safe_for_learning=True,
            drawdown_state="NORMAL",
            uncertainty=0.1,
            uncertainty_threshold=0.75,
        )
    s = ctrl.usefulness_scores()
    m = ctrl.mean_delta_pnl_scores()
    assert float(m["a"]) < 0.0
    assert float(s["a"]) < 0.0


def test_maturation_disabled_matches_fixed_weight_formula() -> None:
    cfg = AlphaAdvisorConfig(
        enabled=True,
        maturation_enabled=False,
        trend_weight=0.5,
        carry_weight=0.3,
        vol_weight=0.2,
        mean_reversion_weight=0.0,
        chop_weight=0.0,
        downside_volatility_weight=0.0,
        skew_asymmetry_weight=0.0,
        vol_risk_premia_weight=0.0,
        funding_pressure_weight=0.0,
    )
    advisor = AlphaAdvisor(cfg)

    ts0 = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for i in range(6):
        snap = advisor.update(
            _obs(
                ts=ts0 + timedelta(minutes=5 * i),
                close=100.0 + i,
                funding_rate=-0.0002 if i % 2 == 0 else 0.0002,
                realized_vol=0.01 + 0.001 * i,
            )
        )
        expected = (
            float(cfg.trend_weight) * float(snap.trend_bias)
            + float(cfg.carry_weight) * float(snap.carry_bias)
            + float(cfg.vol_weight) * float(2.0 * snap.vol_filter - 1.0)
            + float(cfg.mean_reversion_weight) * float(snap.mean_reversion_bias)
            + float(cfg.chop_weight) * float(np.sign(snap.trend_bias) * snap.chop_confidence)
            + float(cfg.downside_volatility_weight) * float(snap.downside_volatility_bias)
            + float(cfg.skew_asymmetry_weight)
            * float(snap.skew_asymmetry_bias)
            * float(snap.skew_asymmetry_confidence)
            + float(cfg.vol_risk_premia_weight)
            * float(snap.vol_risk_premia_bias)
            * float(snap.vol_risk_premia_confidence)
            + float(cfg.funding_pressure_weight)
            * float(snap.funding_pressure_bias)
            * float(snap.funding_pressure_confidence)
        )
        assert snap.alpha_bias == pytest.approx(max(-1.0, min(1.0, expected)))
