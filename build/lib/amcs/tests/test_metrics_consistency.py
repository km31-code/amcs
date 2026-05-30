from __future__ import annotations

import numpy as np
import pandas as pd

from amcs.learning_plane.evaluation.metrics import StressEvent, compute_metrics


def _synthetic_df(n: int = 120) -> pd.DataFrame:
    ts = pd.date_range("2025-01-01", periods=n, freq="5min", tz="UTC")
    rng = np.random.default_rng(11)
    ret = rng.normal(0.0, 0.0005, size=n)
    base = pd.DataFrame(
        {
            "timestamp": ts,
            "return_next": ret,
            "realized_vol": pd.Series(np.abs(ret)).rolling(6, min_periods=1).mean().to_numpy(dtype=float),
            "liquidity_proxy": np.full(n, 0.25, dtype=float),
            "exposure": np.zeros(n, dtype=float),
            "drawdown": np.clip(np.cumsum(np.maximum(-ret, 0.0)) * 0.1, 0.0, 1.0),
            "counterfactual_regret": np.abs(ret) * 0.2,
            "uncertainty_override": np.zeros(n, dtype=float),
            "immune_intervention": np.zeros(n, dtype=float),
            "near_miss_learning_gain": np.abs(ret) * 0.05,
            "chosen_tail_probability": np.abs(ret) * 8.0,
            "best_alternative_tail_probability": np.abs(ret) * 7.5,
            "irreversibility_probability": np.full(n, 0.01, dtype=float),
            "predicted_failure_mode": np.array(["UNKNOWN"] * n, dtype=object),
            "regime_id": np.array(["R0"] * n, dtype=object),
            "pnl_delta": ret * 0.4,
            "uncertainty": np.clip(np.abs(ret) * 40.0, 0.0, 1.0),
            "cost_proxy": np.full(n, 1e-5, dtype=float),
            "memory_penalty": np.zeros(n, dtype=float),
            "learning_value_selected": np.full(n, 0.05, dtype=float),
            "opportunity_cost": np.full(n, -0.02, dtype=float),
            "scar_weight_mean": np.zeros(n, dtype=float),
            "exploration_budget_used": np.zeros(n, dtype=float),
            "exploration_budget_revoked": np.zeros(n, dtype=float),
            "binding_gate": np.array(["NONE"] * n, dtype=object),
            "regime_confidence": np.full(n, 0.92, dtype=float),
            "drawdown_state": np.array(["NORMAL"] * n, dtype=object),
            "recovery_enabled": np.ones(n, dtype=bool),
            "recovery_active": np.zeros(n, dtype=bool),
        }
    )
    return base


def test_recovery_aware_rerisk_and_opportunity_pressure():
    df = _synthetic_df(120)
    stress_start, stress_end = 20, 30

    df.loc[stress_start : stress_end, "binding_gate"] = "IMMUNE_THROTTLE"
    df.loc[stress_start : stress_end, "drawdown_state"] = "WOUNDED"
    df.loc[stress_end + 1 :, "drawdown_state"] = "PROBATION"
    df.loc[35:, "recovery_active"] = True
    df.loc[37:45, "exposure"] = 0.012
    df.loc[40:60, "opportunity_cost"] = 0.08

    events = [
        StressEvent(
            start_idx=stress_start,
            end_idx=stress_end,
            start_ts=str(df.iloc[stress_start]["timestamp"]),
            end_ts=str(df.iloc[stress_end]["timestamp"]),
            severity=1.0,
        )
    ]
    metrics, event_rows = compute_metrics(
        df,
        events,
        derisk_threshold=0.3,
        lookback_steps=12,
        eval_cfg={
            "rerisk_exposure_epsilon": 0.005,
            "rerisk_k_consecutive": 6,
            "stress_end_cooldown_steps": 6,
            "safe_regime_conf_min": 0.6,
            "safe_irr_max": 0.15,
            "stress_irr_threshold": 0.35,
        },
    )

    assert metrics["rerisk_success_rate"] == 1.0
    assert metrics["rerisk_success_rate_num"] == 1
    assert metrics["rerisk_success_rate_denom"] == 1
    assert metrics["rerisk_time_mean_steps"] is not None
    assert event_rows[0]["time_to_rerisk"] >= 1
    assert event_rows[0]["first_rerisk_timestamp_per_event"] is not None
    assert float(metrics["opportunity_cost_pressure_safe_mean"]) >= 0.0
    assert np.isclose(
        float(metrics["opportunity_cost_safe_mean"]),
        float(metrics["opportunity_cost_pressure_safe_mean"]),
        equal_nan=True,
    )


def test_rate_metrics_use_none_when_denominator_is_zero():
    df = _synthetic_df(80)
    metrics, _ = compute_metrics(
        df,
        [],
        derisk_threshold=0.3,
        lookback_steps=12,
        eval_cfg={
            "rerisk_exposure_epsilon": 0.005,
            "rerisk_k_consecutive": 6,
            "stress_end_cooldown_steps": 6,
            "safe_regime_conf_min": 0.6,
            "safe_irr_max": 0.15,
            "stress_irr_threshold": 0.35,
        },
    )

    assert metrics["derisk_success_rate"] is None
    assert metrics["derisk_success_rate_num"] == 0
    assert metrics["derisk_success_rate_denom"] == 0
    assert metrics["rerisk_success_rate"] is None
    assert metrics["rerisk_success_rate_num"] == 0
    assert metrics["rerisk_success_rate_denom"] == 0
    assert metrics["irreversible_avoidance_success_rate"] is None
    assert metrics["irreversible_avoidance_success_rate_num"] == 0
    assert metrics["irreversible_avoidance_success_rate_denom"] == 0
    warnings = list(metrics.get("metrics_warnings", []))
    assert any("derisk_success_rate" in w for w in warnings)
    assert any("rerisk_success_rate" in w for w in warnings)
    assert any("irreversible_avoidance_success_rate" in w for w in warnings)
