from __future__ import annotations

import numpy as np
import pandas as pd

from amcs.learning_plane.evaluation.metrics import compute_metrics, detect_stress_events


def test_metrics_and_event_detection_sanity():
    ts = pd.date_range("2022-01-01", periods=120, freq="5min", tz="UTC")
    ret = np.random.default_rng(7).normal(0, 0.002, size=len(ts))
    ret[40:50] -= 0.01

    df = pd.DataFrame(
        {
            "timestamp": ts,
            "realized_vol": pd.Series(ret).rolling(10, min_periods=1).std(ddof=0).fillna(0.0),
            "return_next": ret,
            "exposure": np.clip(np.sin(np.linspace(0, 8, len(ts))), -1, 1),
            "drawdown": np.clip(np.maximum.accumulate(np.cumsum(-ret)) / 10.0, 0, 1),
            "uncertainty": np.clip(pd.Series(np.abs(ret)).rolling(5, min_periods=1).mean() * 80, 0, 1),
            "cost_proxy": np.abs(np.diff(np.append([0], np.sin(np.linspace(0, 8, len(ts)))))) * 0.0001,
            "pnl_delta": ret * 0.5,
            "equity": (1 + ret * 0.5).cumprod(),
            "counterfactual_regret": np.clip(np.abs(ret) * 0.2, 0, 1),
            "uncertainty_override": (np.abs(ret) > np.quantile(np.abs(ret), 0.8)).astype(float),
            "immune_intervention": (np.abs(ret) > np.quantile(np.abs(ret), 0.9)).astype(float),
            "near_miss_learning_gain": np.clip(pd.Series(np.abs(ret)).rolling(10, min_periods=1).mean() * 0.2, 0, 1),
            "chosen_tail_probability": np.clip(pd.Series(np.abs(ret)).rolling(6, min_periods=1).mean() * 40, 0, 1),
            "best_alternative_tail_probability": np.clip(
                pd.Series(np.abs(ret)).rolling(6, min_periods=1).mean() * 35, 0, 1
            ),
            "irreversibility_probability": np.clip(
                pd.Series(np.abs(ret)).rolling(4, min_periods=1).mean() * 45, 0, 1
            ),
            "predicted_failure_mode": np.where(
                ret < -0.006,
                "CASCADE",
                np.where(ret < -0.003, "SLOW_BLEED", "UNKNOWN"),
            ),
            "regime_id": np.where(np.arange(len(ts)) < len(ts) // 2, "R1", "R2"),
            "learning_focus_active": (np.arange(len(ts)) % 15 == 0).astype(float),
            "memory_penalty": np.clip(pd.Series(np.abs(ret)).rolling(6, min_periods=1).mean() * 2, 0, 1),
        }
    )

    events = detect_stress_events(df, vol_percentile=0.8, ret_percentile=0.2, drawdown_threshold=0.03)
    assert len(events) >= 1

    metrics, event_rows = compute_metrics(df, events, derisk_threshold=0.3, lookback_steps=12)
    assert metrics["max_drawdown"] >= 0.0
    assert 0.0 <= metrics["uncertainty_stress_auc"] <= 1.0
    assert metrics["stress_event_count"] == float(len(events))
    assert "counterfactual_regret_mean" in metrics
    assert "uncertainty_override_rate" in metrics
    assert "immune_intervention_rate" in metrics
    assert "near_miss_learning_effect" in metrics
    assert "irreversible_avoidance_success_rate" in metrics
    assert "failure_mode_prediction_accuracy" in metrics
    assert "regime_specific_derisk_timing" in metrics
    assert "learning_focus_effectiveness" in metrics
    assert len(event_rows) == len(events)
