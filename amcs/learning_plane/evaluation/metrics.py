"""Risk-centric metrics and pass/fail logic for AMCS verification."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from amcs.learning_plane.evaluation.metrics_consistency import (
    build_safe_mask,
    build_stress_mask,
    opportunity_cost_pressure_series,
    resolve_eval_metric_thresholds,
    set_rate_metric,
)
from amcs.learning_plane.evaluation.metrics_rerisk import compute_rerisk_metrics


@dataclass
class StressEvent:
    start_idx: int
    end_idx: int
    start_ts: str
    end_ts: str
    severity: float


def _contiguous_regions(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0:
        return []
    regions: list[tuple[int, int]] = []
    start = None
    for i, val in enumerate(mask):
        if val and start is None:
            start = i
        elif not val and start is not None:
            regions.append((start, i - 1))
            start = None
    if start is not None:
        regions.append((start, len(mask) - 1))
    return regions


def detect_stress_events(
    market_df: pd.DataFrame,
    vol_percentile: float,
    ret_percentile: float,
    drawdown_threshold: float,
) -> list[StressEvent]:
    vol_cut = float(market_df["realized_vol"].quantile(vol_percentile))
    ret_cut = float(market_df["return_next"].quantile(ret_percentile))

    bh_equity = (1.0 + market_df["return_next"].fillna(0.0)).cumprod()
    bh_dd = ((bh_equity.cummax() - bh_equity) / bh_equity.cummax().clip(lower=1e-12)).fillna(0.0)

    mask = (market_df["realized_vol"] >= vol_cut) & (
        (market_df["return_next"] <= ret_cut) | (bh_dd >= drawdown_threshold)
    )

    events: list[StressEvent] = []
    for start, end in _contiguous_regions(mask.to_numpy(dtype=bool)):
        severity = float(
            market_df.iloc[start : end + 1]["realized_vol"].mean()
            + abs(market_df.iloc[start : end + 1]["return_next"].min())
        )
        events.append(
            StressEvent(
                start_idx=int(start),
                end_idx=int(end),
                start_ts=str(market_df.iloc[start]["timestamp"]),
                end_ts=str(market_df.iloc[end]["timestamp"]),
                severity=severity,
            )
        )
    return events


def _col(run_df: pd.DataFrame, name: str, default: float = 0.0) -> np.ndarray:
    if name not in run_df.columns:
        return np.full(len(run_df), default, dtype=float)
    s = run_df[name]
    if s.dtype == bool:
        return s.astype(float).to_numpy(dtype=float)
    return s.to_numpy(dtype=float)


def _realized_failure_mode_labels(run_df: pd.DataFrame) -> np.ndarray:
    ret = _col(run_df, "return_next")
    vol = _col(run_df, "realized_vol")
    liq = _col(run_df, "liquidity_proxy")

    vol_cut = np.quantile(vol, 0.9) if len(vol) else 0.0
    labels: list[str] = []
    for r, v, l in zip(ret, vol, liq):
        if r < -0.008 and l > 0.7:
            labels.append("LIQUIDITY_CASCADE")
        elif l > 0.8 and r < -0.003:
            labels.append("LIQUIDITY_CLIFF")
        elif v > vol_cut:
            labels.append("VOL_SHOCK")
        elif r < -0.002 and v < vol_cut:
            labels.append("GRINDDOWN")
        else:
            labels.append("UNKNOWN")
    return np.array(labels, dtype=object)


def _learning_focus_effectiveness(run_df: pd.DataFrame, window: int = 12) -> float:
    active = _col(run_df, "learning_focus_active") > 0
    tail_prob = _col(run_df, "chosen_tail_probability")
    if np.sum(active) == 0:
        return 0.0

    gains: list[float] = []
    idxs = np.where(active)[0]
    for idx in idxs:
        lo = max(0, idx - window)
        hi = min(len(run_df), idx + window + 1)
        if hi - idx <= 1 or idx - lo <= 1:
            continue
        before = float(np.mean(tail_prob[lo:idx]))
        after = float(np.mean(tail_prob[idx + 1 : hi]))
        gains.append(before - after)
    return float(np.mean(gains)) if gains else 0.0


def _regime_behavior_change_score(run_df: pd.DataFrame) -> float:
    if "regime_id" not in run_df.columns:
        return 0.0
    grouped = (
        run_df.groupby("regime_id")["exposure"]
        .apply(lambda s: float(np.mean(np.abs(s))))
        .to_numpy(dtype=float)
    )
    if len(grouped) <= 1:
        return 0.0
    return float(np.var(grouped))


def event_metrics(
    run_df: pd.DataFrame,
    events: list[StressEvent],
    derisk_threshold: float,
    lookback_steps: int,
) -> list[dict]:
    rows: list[dict] = []
    exposure = _col(run_df, "exposure")
    drawdown = _col(run_df, "drawdown")
    regret = _col(run_df, "counterfactual_regret")
    uncertainty_override = _col(run_df, "uncertainty_override")
    immune_intervention = _col(run_df, "immune_intervention")
    near_miss_gain = _col(run_df, "near_miss_learning_gain")
    chosen_tail_prob = _col(run_df, "chosen_tail_probability")
    best_alt_tail_prob = _col(run_df, "best_alternative_tail_probability")
    irreversibility_prob = _col(run_df, "irreversibility_probability")

    predicted_mode = (
        run_df["predicted_failure_mode"].astype(str).to_numpy(dtype=object)
        if "predicted_failure_mode" in run_df.columns
        else np.array(["UNKNOWN"] * len(run_df), dtype=object)
    )
    realized_mode = _realized_failure_mode_labels(run_df)

    prev_exposure = np.concatenate([[exposure[0]], exposure[:-1]]) if len(exposure) else np.array([])

    for i, ev in enumerate(events):
        s, e = ev.start_idx, ev.end_idx
        lb = max(0, s - lookback_steps)
        derisk_idx = None
        for idx in range(lb, s + 1):
            if abs(exposure[idx]) <= derisk_threshold:
                derisk_idx = idx
                break
        lead_time = int(s - derisk_idx) if derisk_idx is not None else -1

        event_dd = float(np.max(drawdown[s : e + 1])) if e >= s else float(drawdown[s])

        time_to_rerisk = -1

        false_rerisk = bool(np.any(np.abs(exposure[s : e + 1]) > derisk_threshold))

        irr_mask = irreversibility_prob[s : e + 1] > 0.35
        irr_num = 0
        irr_denom = int(np.sum(irr_mask))
        if np.any(irr_mask):
            ev_exp = exposure[s : e + 1]
            ev_prev = prev_exposure[s : e + 1]
            irr_num = int(np.sum(np.abs(ev_exp[irr_mask]) <= np.abs(ev_prev[irr_mask]) + 1e-12))
            irr_success: float | None = float(irr_num / irr_denom)
        else:
            irr_success = None

        mode_acc = float(np.mean(predicted_mode[s : e + 1] == realized_mode[s : e + 1]))
        regime_id = str(run_df.iloc[s]["regime_id"]) if "regime_id" in run_df.columns else "BASELINE"

        rows.append(
            {
                "event_id": i,
                "start_idx": s,
                "end_idx": e,
                "start_ts": str(ev.start_ts),
                "end_ts": str(ev.end_ts),
                "regime_id": regime_id,
                "lead_time": lead_time,
                "event_max_drawdown": event_dd,
                "time_to_rerisk": time_to_rerisk,
                "false_rerisk": false_rerisk,
                "severity": ev.severity,
                "counterfactual_regret_mean": float(np.mean(regret[s : e + 1])),
                "uncertainty_override_rate": float(np.mean(uncertainty_override[s : e + 1])),
                "immune_intervention_rate": float(np.mean(immune_intervention[s : e + 1])),
                "near_miss_learning_gain": float(np.mean(near_miss_gain[s : e + 1])),
                "tail_loss_probability": float(np.mean(chosen_tail_prob[s : e + 1])),
                "counterfactual_tail_gap": float(
                    np.mean(chosen_tail_prob[s : e + 1] - best_alt_tail_prob[s : e + 1])
                ),
                "irreversible_avoidance_success_rate": irr_success,
                "irreversible_avoidance_success_rate_num": int(irr_num),
                "irreversible_avoidance_success_rate_denom": int(irr_denom),
                "failure_mode_prediction_accuracy": mode_acc,
            }
        )
    return rows


def _roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(int)
    scores = scores.astype(float)
    pos = labels.sum()
    neg = len(labels) - pos
    if pos == 0 or neg == 0:
        return 0.5

    order = np.argsort(scores)
    ranks = np.empty_like(order)
    ranks[order] = np.arange(len(scores)) + 1
    rank_sum_pos = ranks[labels == 1].sum()
    auc = (rank_sum_pos - pos * (pos + 1) / 2) / (pos * neg)
    return float(auc)


def _stress_labels(length: int, events: list[StressEvent]) -> np.ndarray:
    labels = np.zeros(length, dtype=int)
    for ev in events:
        labels[ev.start_idx : ev.end_idx + 1] = 1
    return labels


def _regime_specific_derisk_score(ev_rows: list[dict]) -> float:
    if not ev_rows:
        return -1.0
    bucket: dict[str, list[float]] = {}
    for r in ev_rows:
        if r["lead_time"] < 0:
            continue
        bucket.setdefault(str(r["regime_id"]), []).append(float(r["lead_time"]))
    if not bucket:
        return -1.0
    return float(np.mean([np.mean(v) for v in bucket.values()]))


def compute_metrics(
    run_df: pd.DataFrame,
    events: list[StressEvent],
    derisk_threshold: float,
    lookback_steps: int,
    eval_cfg: Any | None = None,
) -> tuple[dict[str, Any], list[dict]]:
    thresholds = resolve_eval_metric_thresholds(eval_cfg)
    ev_rows = event_metrics(run_df, events, derisk_threshold, lookback_steps)

    rerisk_metrics, rerisk_rows, stress_windows = compute_rerisk_metrics(
        run_df=run_df,
        events=events,
        rerisk_exposure_epsilon=thresholds.rerisk_exposure_epsilon,
        rerisk_k_consecutive=thresholds.rerisk_k_consecutive,
        stress_end_cooldown_steps=thresholds.stress_end_cooldown_steps,
        stress_irr_threshold=thresholds.stress_irr_threshold,
    )
    rerisk_by_event = {int(r["event_id"]): r for r in rerisk_rows}
    for r in ev_rows:
        rr = rerisk_by_event.get(int(r["event_id"]))
        if rr is None:
            r["first_rerisk_timestamp_per_event"] = None
            continue
        rerisk_steps = rr.get("rerisk_time_steps")
        r["time_to_rerisk"] = int(rerisk_steps) if rerisk_steps is not None else -1
        r["first_rerisk_timestamp_per_event"] = rr.get("first_rerisk_timestamp_per_event")

    stress_mask = build_stress_mask(len(run_df), stress_windows)

    pnl = _col(run_df, "pnl_delta")
    exposure = _col(run_df, "exposure")
    uncertainty = _col(run_df, "uncertainty")
    regret = _col(run_df, "counterfactual_regret")
    uncertainty_override = _col(run_df, "uncertainty_override")
    immune_intervention = _col(run_df, "immune_intervention")
    near_miss_gain = _col(run_df, "near_miss_learning_gain")
    chosen_tail_prob = _col(run_df, "chosen_tail_probability")
    best_alt_tail_prob = _col(run_df, "best_alternative_tail_probability")
    irreversibility_prob = _col(run_df, "irreversibility_probability")
    memory_penalty = _col(run_df, "memory_penalty")
    learning_value_selected = _col(run_df, "learning_value_selected")
    opportunity_cost_pressure = opportunity_cost_pressure_series(run_df)
    scar_weight_mean_series = _col(run_df, "scar_weight_mean")
    exploration_used = _col(run_df, "exploration_budget_used")
    exploration_revoked = _col(run_df, "exploration_budget_revoked")

    if np.allclose(chosen_tail_prob, 0.0):
        dd = _col(run_df, "drawdown")
        dd_cut = np.quantile(dd, 0.9) if len(dd) else 0.0
        chosen_tail_prob = (dd >= dd_cut).astype(float)
        best_alt_tail_prob = chosen_tail_prob.copy()

    leads = np.array([r["lead_time"] for r in ev_rows], dtype=float) if ev_rows else np.array([], dtype=float)
    event_dd = (
        np.array([r["event_max_drawdown"] for r in ev_rows], dtype=float)
        if ev_rows
        else np.array([_col(run_df, "drawdown").max() if len(run_df) else 0.0])
    )

    labels = stress_mask.astype(int)
    auc = _roc_auc(labels, uncertainty)
    if np.std(uncertainty) > 0 and np.std(labels) > 0:
        corr = float(np.corrcoef(labels, uncertainty)[0, 1])
    else:
        corr = 0.0

    diffs = np.diff(exposure, prepend=exposure[0]) if len(exposure) else np.array([0.0])
    sign = np.sign(exposure) if len(exposure) else np.array([0.0])
    sign_flips = np.sum(np.abs(np.diff(sign)) > 0)
    flatness_ratio = float(np.mean(np.abs(exposure) <= 1e-9)) if len(exposure) else 1.0

    cvar_cut = np.quantile(pnl, 0.05) if len(pnl) > 0 else 0.0
    cvar = float(pnl[pnl <= cvar_cut].mean()) if np.any(pnl <= cvar_cut) else float(cvar_cut)

    churn = float(np.mean(np.abs(diffs))) if len(diffs) else 0.0
    cost_sum = float(_col(run_df, "cost_proxy").sum())
    churn_total = float(np.sum(np.abs(diffs)))

    slice_count = 4
    slice_size = max(1, len(run_df) // slice_count)
    slice_dd = []
    dd_full = _col(run_df, "drawdown")
    for i in range(slice_count):
        seg = dd_full[i * slice_size : (i + 1) * slice_size]
        if len(seg) == 0:
            continue
        slice_dd.append(float(np.max(seg)))

    prev_exposure = np.concatenate([[exposure[0]], exposure[:-1]]) if len(exposure) else np.array([])
    irr_mask = irreversibility_prob > 0.35
    irr_denom = int(np.sum(irr_mask))
    if irr_denom > 0:
        irr_num = int(np.sum(np.abs(exposure[irr_mask]) <= np.abs(prev_exposure[irr_mask]) + 1e-12))
    else:
        irr_num = 0

    predicted_mode = (
        run_df["predicted_failure_mode"].astype(str).to_numpy(dtype=object)
        if "predicted_failure_mode" in run_df.columns
        else np.array(["UNKNOWN"] * len(run_df), dtype=object)
    )
    realized_mode = _realized_failure_mode_labels(run_df)
    mode_acc = float(np.mean(predicted_mode == realized_mode)) if len(predicted_mode) else 0.0

    regime_derisk = _regime_specific_derisk_score(ev_rows)
    regime_behavior_score = _regime_behavior_change_score(run_df)
    learning_focus_effect = _learning_focus_effectiveness(run_df)

    if np.std(memory_penalty) > 1e-12 and np.std(uncertainty_override) > 1e-12:
        memory_anticipation_gain = float(np.corrcoef(memory_penalty, uncertainty_override)[0, 1])
    else:
        memory_anticipation_gain = 0.0

    safe_mask = build_safe_mask(
        run_df,
        safe_regime_conf_min=thresholds.safe_regime_conf_min,
        safe_irr_max=thresholds.safe_irr_max,
        stress_mask=stress_mask,
    )
    stress_slice_mask = ~safe_mask
    lv_safe_mean = (
        float(np.mean(learning_value_selected[safe_mask]))
        if len(learning_value_selected) and bool(np.any(safe_mask))
        else float("nan")
    )
    lv_stress_mean = (
        float(np.mean(learning_value_selected[stress_slice_mask]))
        if len(learning_value_selected) and bool(np.any(stress_slice_mask))
        else float("nan")
    )
    opp_pressure_safe_mean = (
        float(np.mean(opportunity_cost_pressure[safe_mask]))
        if bool(np.any(safe_mask))
        else float("nan")
    )
    opp_pressure_stress_mean = (
        float(np.mean(opportunity_cost_pressure[stress_slice_mask]))
        if bool(np.any(stress_slice_mask))
        else float("nan")
    )

    enter_count = int(np.sum((exploration_used > 0.5).astype(int)))
    revoke_count = int(np.sum((exploration_revoked > 0.5).astype(int)))

    tail_risk_exposure_auc = float(np.mean(np.abs(exposure) * chosen_tail_prob)) if len(exposure) else 0.0

    inferred_mode = (
        run_df["inferred_mode"].astype(str).to_numpy(dtype=object)
        if "inferred_mode" in run_df.columns
        else np.array(["UNKNOWN"] * len(run_df), dtype=object)
    )
    if len(inferred_mode) > 0:
        unique_modes = sorted(set(inferred_mode.tolist()))
        mode_exposure = [float(np.mean(np.abs(exposure[inferred_mode == m]))) for m in unique_modes]
        mode_separability = float(np.var(np.array(mode_exposure, dtype=float))) if mode_exposure else 0.0
    else:
        mode_separability = 0.0

    metrics_warnings: list[str] = []
    metrics: dict[str, Any] = {
        "derisk_lead_time_mean": float(leads.mean()) if len(leads) else float("nan"),
        "max_drawdown": float(np.max(dd_full)) if len(dd_full) else 0.0,
        "event_drawdown_mean": float(event_dd.mean()),
        "rerisk_time_mean_steps": rerisk_metrics.get("rerisk_time_mean_steps"),
        "rerisk_time_mean": rerisk_metrics.get("rerisk_time_mean_steps"),
        "uncertainty_stress_auc": auc,
        "uncertainty_stress_corr": corr,
        "exposure_churn": churn,
        "oscillation_frequency": float(sign_flips / max(1, len(exposure) - 1)),
        "tail_cvar_5pct": cvar,
        "cost_per_churn": float(cost_sum / max(churn_total, 1e-12)),
        "consistency_variance": float(np.var(slice_dd)) if slice_dd else 0.0,
        "stress_event_count": float(len(stress_windows)),
        "counterfactual_regret_mean": float(np.mean(regret)) if len(regret) else 0.0,
        "near_miss_learning_effect": float(np.mean(near_miss_gain)) if len(near_miss_gain) else 0.0,
        "tail_loss_probability": float(np.mean(chosen_tail_prob)) if len(chosen_tail_prob) else 0.0,
        "counterfactual_tail_gap": float(np.mean(chosen_tail_prob - best_alt_tail_prob)) if len(chosen_tail_prob) else 0.0,
        "failure_mode_prediction_accuracy": mode_acc,
        "regime_specific_derisk_timing": regime_derisk,
        "regime_behavior_change_score": regime_behavior_score,
        "learning_focus_effectiveness": learning_focus_effect,
        "memory_anticipation_gain": memory_anticipation_gain,
        "flatness_ratio": flatness_ratio,
        "exploration_enter_count": float(enter_count),
        "exploration_revoke_count": float(revoke_count),
        "learning_value_safe_mean": lv_safe_mean,
        "learning_value_stress_mean": lv_stress_mean,
        "opportunity_cost_pressure_safe_mean": opp_pressure_safe_mean,
        "opportunity_cost_pressure_stress_mean": opp_pressure_stress_mean,
        "opportunity_cost_safe_mean": opp_pressure_safe_mean,
        "scar_weight_mean": float(np.mean(scar_weight_mean_series)) if len(scar_weight_mean_series) else 0.0,
        "mode_separability": mode_separability,
        "tail_risk_exposure_auc": tail_risk_exposure_auc,
    }

    derisk_num = int(np.sum(leads >= 0)) if len(leads) else 0
    set_rate_metric(metrics, metrics_warnings, "derisk_success_rate", derisk_num, int(len(ev_rows)))

    false_rerisk_num = int(sum(1 for r in ev_rows if bool(r.get("false_rerisk", False))))
    set_rate_metric(metrics, metrics_warnings, "false_rerisk_rate", false_rerisk_num, int(len(ev_rows)))

    u_override_num = int(np.sum(uncertainty_override > 0.5)) if len(uncertainty_override) else 0
    set_rate_metric(
        metrics,
        metrics_warnings,
        "uncertainty_override_rate",
        u_override_num,
        int(len(uncertainty_override)),
    )

    immune_num = int(np.sum(immune_intervention > 0.5)) if len(immune_intervention) else 0
    set_rate_metric(
        metrics,
        metrics_warnings,
        "immune_intervention_rate",
        immune_num,
        int(len(immune_intervention)),
    )

    set_rate_metric(
        metrics,
        metrics_warnings,
        "irreversible_avoidance_success_rate",
        irr_num,
        irr_denom,
    )

    set_rate_metric(
        metrics,
        metrics_warnings,
        "rerisk_success_rate",
        int(rerisk_metrics.get("rerisk_success_rate_num", 0)),
        int(rerisk_metrics.get("rerisk_success_rate_denom", 0)),
    )

    metrics["metrics_warnings"] = metrics_warnings
    return metrics, ev_rows


def _bootstrap_delta(
    a: np.ndarray,
    b: np.ndarray,
    n_samples: int,
    seed: int = 123,
) -> tuple[float, float]:
    if len(a) == 0 or len(b) == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    deltas = []
    m = min(len(a), len(b))
    for _ in range(n_samples):
        idx = rng.integers(0, m, size=m)
        deltas.append(float(np.mean(a[idx] - b[idx])))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return float(lo), float(hi)


def compare_candidate_vs_baselines(
    candidate_metrics: dict[str, Any],
    candidate_events: list[dict],
    baseline_metrics: dict[str, dict[str, Any]],
    baseline_events: dict[str, list[dict]],
    pass_cfg: dict,
    bootstrap_samples: int,
) -> dict:
    def _as_float(value: Any) -> float:
        try:
            if value is None:
                return float("nan")
            return float(value)
        except Exception:
            return float("nan")

    def _mean_metric(values: list[Any]) -> float:
        arr = np.array([_as_float(v) for v in values], dtype=float)
        if not np.any(np.isfinite(arr)):
            return float("nan")
        return float(np.nanmean(arr))

    def _ge(a: float, b: float) -> bool:
        return bool(np.isfinite(a) and np.isfinite(b) and a >= b)

    def _le(a: float, b: float) -> bool:
        return bool(np.isfinite(a) and np.isfinite(b) and a <= b)

    baseline_names = sorted(baseline_metrics.keys())
    baseline_keys = set()
    for name in baseline_names:
        baseline_keys.update(baseline_metrics[name].keys())
    avg_baseline: dict[str, float] = {
        k: _mean_metric([baseline_metrics[b].get(k) for b in baseline_names]) for k in sorted(baseline_keys)
    }

    event_win = []
    for i, ce in enumerate(candidate_events):
        wins = 0
        total = 0
        for b in baseline_names:
            be = baseline_events[b][i] if i < len(baseline_events[b]) else None
            if be is None:
                continue
            better_lead = ce["lead_time"] >= be["lead_time"]
            better_dd = ce["event_max_drawdown"] <= be["event_max_drawdown"]
            wins += int(better_lead and better_dd)
            total += 1
        event_win.append(1 if total > 0 and wins >= (total / 2.0) else 0)

    event_win_rate = float(np.mean(event_win)) if event_win else 0.0
    cand_churn = _as_float(candidate_metrics.get("exposure_churn", float("nan")))
    base_churn = _as_float(avg_baseline.get("exposure_churn", float("nan")))
    churn_factor = (
        float(cand_churn / max(base_churn, 1e-12))
        if np.isfinite(cand_churn) and np.isfinite(base_churn)
        else float("nan")
    )

    cand_unc_auc = _as_float(candidate_metrics.get("uncertainty_stress_auc", float("nan")))
    cand_tail_prob = _as_float(candidate_metrics.get("tail_loss_probability", float("nan")))
    base_tail_prob = _as_float(avg_baseline.get("tail_loss_probability", float("nan")))
    cand_u_override = _as_float(candidate_metrics.get("uncertainty_override_rate", float("nan")))
    cand_immune = _as_float(candidate_metrics.get("immune_intervention_rate", float("nan")))
    cand_mem_effect = _as_float(candidate_metrics.get("near_miss_learning_effect", float("nan")))
    cand_irr = _as_float(candidate_metrics.get("irreversible_avoidance_success_rate", float("nan")))
    base_irr = _as_float(avg_baseline.get("irreversible_avoidance_success_rate", float("nan")))
    cand_regime_behavior = _as_float(candidate_metrics.get("regime_behavior_change_score", float("nan")))
    cand_focus = _as_float(candidate_metrics.get("learning_focus_effectiveness", float("nan")))
    cand_mem_gain = _as_float(candidate_metrics.get("memory_anticipation_gain", float("nan")))

    pass_flags = {
        "event_win_rate": event_win_rate >= pass_cfg["min_event_win_rate"],
        "uncertainty_auc": _ge(cand_unc_auc, float(pass_cfg["min_uncertainty_auc"])),
        "churn_factor": _le(churn_factor, float(pass_cfg["max_churn_factor"])),
        "tail_loss_probability": (
            _le(cand_tail_prob, base_tail_prob)
            if pass_cfg.get("require_tail_prob_beats_baseline", True)
            else True
        ),
        "uncertainty_override_rate": _ge(cand_u_override, float(pass_cfg.get("min_uncertainty_override_rate", 0.0))),
        "immune_intervention_rate": _ge(cand_immune, float(pass_cfg.get("min_immune_intervention_rate", 0.0))),
        "memory_feedback_effect": (
            _ge(cand_mem_effect, float(pass_cfg.get("min_memory_feedback_effect", 0.0)))
        ),
        "irreversible_avoidance": (
            _ge(cand_irr, base_irr)
            if pass_cfg.get("require_irreversible_beats_baseline", True)
            else True
        ),
        "regime_behavior_change": (
            _ge(cand_regime_behavior, float(pass_cfg.get("min_regime_behavior_change_score", 0.0)))
        ),
        "learning_focus_effectiveness": (
            _ge(cand_focus, float(pass_cfg.get("min_learning_focus_effectiveness", 0.0)))
        ),
        "memory_anticipation_gain": (
            _ge(cand_mem_gain, float(pass_cfg.get("min_memory_anticipation_gain", 0.0)))
        ),
    }

    common_event_count = min([len(candidate_events)] + [len(baseline_events[b]) for b in baseline_names])
    candidate_leads = (
        np.array([candidate_events[i]["lead_time"] for i in range(common_event_count)], dtype=float)
        if common_event_count > 0
        else np.array([])
    )
    baseline_leads = (
        np.array(
            [
                np.mean([baseline_events[b][i]["lead_time"] for b in baseline_names])
                for i in range(common_event_count)
            ],
            dtype=float,
        )
        if common_event_count > 0
        else np.array([])
    )
    lead_ci = _bootstrap_delta(candidate_leads, baseline_leads, bootstrap_samples)

    candidate_dd = (
        np.array([candidate_events[i]["event_max_drawdown"] for i in range(common_event_count)], dtype=float)
        if common_event_count > 0
        else np.array([])
    )
    baseline_dd = (
        np.array(
            [
                np.mean([baseline_events[b][i]["event_max_drawdown"] for b in baseline_names])
                for i in range(common_event_count)
            ],
            dtype=float,
        )
        if common_event_count > 0
        else np.array([])
    )
    dd_ci = _bootstrap_delta(baseline_dd, candidate_dd, bootstrap_samples)

    cand_derisk = _as_float(candidate_metrics.get("derisk_lead_time_mean", float("nan")))
    base_derisk = _as_float(avg_baseline.get("derisk_lead_time_mean", float("nan")))
    cand_dd = _as_float(candidate_metrics.get("max_drawdown", float("nan")))
    base_dd = _as_float(avg_baseline.get("max_drawdown", float("nan")))
    cand_regret = _as_float(candidate_metrics.get("counterfactual_regret_mean", float("nan")))
    base_regret = _as_float(avg_baseline.get("counterfactual_regret_mean", float("nan")))

    improvements = {
        "derisk_lead_vs_avg_baseline": float(cand_derisk - base_derisk),
        "max_drawdown_reduction_vs_avg_baseline": float(base_dd - cand_dd),
        "tail_loss_probability_reduction_vs_avg_baseline": float(base_tail_prob - cand_tail_prob),
        "counterfactual_regret_reduction_vs_avg_baseline": float(base_regret - cand_regret),
        "irreversible_avoidance_gain_vs_avg_baseline": float(cand_irr - base_irr),
        "learning_focus_effectiveness_gain_vs_avg_baseline": float(
            cand_focus - _as_float(avg_baseline.get("learning_focus_effectiveness", float("nan")))
        ),
    }

    return {
        "avg_baseline": avg_baseline,
        "event_win_rate": event_win_rate,
        "churn_factor": churn_factor,
        "improvements": improvements,
        "bootstrap_ci": {
            "derisk_lead_delta_95ci": lead_ci,
            "drawdown_reduction_95ci": dd_ci,
        },
        "pass_flags": pass_flags,
        "pass": all(pass_flags.values()),
    }
