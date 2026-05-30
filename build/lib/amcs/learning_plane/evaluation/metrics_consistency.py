"""Canonical evaluation helpers for safe masks, pressure transforms, and rates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EvalMetricThresholds:
    rerisk_exposure_epsilon: float = 0.005
    rerisk_k_consecutive: int = 6
    stress_end_cooldown_steps: int = 6
    safe_regime_conf_min: float = 0.60
    safe_irr_max: float = 0.15
    stress_irr_threshold: float = 0.35


def _cfg_value(cfg: Any, key: str, default: Any) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def resolve_eval_metric_thresholds(eval_cfg: Any | None) -> EvalMetricThresholds:
    eps = float(_cfg_value(eval_cfg, "rerisk_exposure_epsilon", 0.005))
    k = int(_cfg_value(eval_cfg, "rerisk_k_consecutive", 6))
    cooldown = int(_cfg_value(eval_cfg, "stress_end_cooldown_steps", 6))
    safe_conf = float(_cfg_value(eval_cfg, "safe_regime_conf_min", 0.60))
    safe_irr = float(_cfg_value(eval_cfg, "safe_irr_max", 0.15))
    stress_irr = float(_cfg_value(eval_cfg, "stress_irr_threshold", 0.35))
    return EvalMetricThresholds(
        rerisk_exposure_epsilon=max(0.0, eps),
        rerisk_k_consecutive=max(1, k),
        stress_end_cooldown_steps=max(0, cooldown),
        safe_regime_conf_min=min(max(0.0, safe_conf), 1.0),
        safe_irr_max=min(max(0.0, safe_irr), 1.0),
        stress_irr_threshold=min(max(0.0, stress_irr), 1.0),
    )


def opportunity_cost_pressure_series(run_df: pd.DataFrame) -> np.ndarray:
    if "opportunity_cost" not in run_df.columns:
        return np.zeros(len(run_df), dtype=float)
    raw = run_df["opportunity_cost"].astype(float).to_numpy(dtype=float)
    return np.maximum(raw, 0.0)


def build_stress_mask(length: int, windows: list[dict[str, Any]]) -> np.ndarray:
    mask = np.zeros(int(max(0, length)), dtype=bool)
    if len(mask) == 0:
        return mask
    for w in windows:
        s = int(w.get("start_idx", -1))
        e = int(w.get("end_idx", -1))
        if s < 0 or e < s:
            continue
        s_clamped = max(0, min(s, len(mask) - 1))
        e_clamped = max(0, min(e, len(mask) - 1))
        if e_clamped >= s_clamped:
            mask[s_clamped : e_clamped + 1] = True
    return mask


def build_safe_mask(
    run_df: pd.DataFrame,
    *,
    safe_regime_conf_min: float,
    safe_irr_max: float,
    stress_mask: np.ndarray | None = None,
) -> np.ndarray:
    n = len(run_df)
    mask = np.ones(n, dtype=bool)

    if "binding_gate" in run_df.columns:
        gate = run_df["binding_gate"].astype(str).str.upper().fillna("NONE")
        mask &= gate.eq("NONE").to_numpy(dtype=bool)
    if "regime_confidence" in run_df.columns:
        conf = run_df["regime_confidence"].astype(float).to_numpy(dtype=float)
        mask &= conf >= float(safe_regime_conf_min)
    if "irreversibility_probability" in run_df.columns:
        irr = run_df["irreversibility_probability"].astype(float).to_numpy(dtype=float)
        mask &= irr <= float(safe_irr_max)
    if "drawdown_state" in run_df.columns:
        dd_state = run_df["drawdown_state"].astype(str).str.upper().fillna("UNKNOWN")
        mask &= dd_state.ne("WOUNDED").to_numpy(dtype=bool)
    if stress_mask is not None and len(stress_mask) == n:
        mask &= ~stress_mask.astype(bool)
    return mask


def set_rate_metric(
    metrics: dict[str, Any],
    warnings: list[str],
    metric_name: str,
    numerator: int,
    denominator: int,
) -> None:
    num = int(numerator)
    denom = int(denominator)
    metrics[f"{metric_name}_num"] = num
    metrics[f"{metric_name}_denom"] = denom
    if denom <= 0:
        metrics[metric_name] = None
        warnings.append(f"{metric_name}: denominator=0")
    else:
        metrics[metric_name] = float(num / denom)
