"""Deterministic recovery acceptance run for v5 (bounded diagnostic window)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from amcs.config.load import load_config
from amcs.common.utils import to_jsonable
from amcs.learning_plane.evaluation.metrics import detect_stress_events
from amcs.learning_plane.evaluation.metrics_consistency import (
    build_safe_mask,
    build_stress_mask,
    opportunity_cost_pressure_series,
    resolve_eval_metric_thresholds,
)
from amcs.learning_plane.evaluation.metrics_rerisk import compute_rerisk_metrics


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run deterministic v5 recovery acceptance check")
    p.add_argument("--config", default="amcs/config/diagnostic_v5.yaml")
    p.add_argument("--output-root", default="artifacts/v5_recovery_acceptance_3mo")
    p.add_argument("--start-ts", default="2024-08-20T00:00:00Z")
    p.add_argument("--end-ts", default="2024-10-05T00:00:00Z")
    p.add_argument("--chunk-rows", type=int, default=50000)
    p.add_argument("--top-windows", type=int, default=3)
    p.add_argument("--deterministic", action="store_true", default=True)
    p.add_argument("--require-pass", action="store_true", default=True)
    return p.parse_args()


def _timeseries_path(out_root: Path) -> Path:
    return out_root / "results" / "run_full_history" / "base" / "v5_amcs" / "timeseries.csv"


def _first_index(mask: pd.Series) -> int | None:
    if not bool(mask.any()):
        return None
    return int(mask[mask].index[0])


def _write_report(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(to_jsonable(payload), indent=2), encoding="utf-8")


def _build_acceptance_report(cfg: Any, ts: pd.DataFrame) -> dict[str, Any]:
    if ts.empty:
        raise ValueError("Acceptance run produced empty timeseries.")

    ts = ts.copy()
    ts["timestamp"] = pd.to_datetime(ts["timestamp"], utc=True, errors="coerce")
    ts = ts.dropna(subset=["timestamp"]).reset_index(drop=True)
    if ts.empty:
        raise ValueError("Acceptance run has no valid timestamps in timeseries.")

    dd_thr = float(cfg.recovery.max_drawdown_recovery_threshold)
    u_thr = float(cfg.recovery.max_uncertainty)
    max_dd_const = float(cfg.constitution.max_drawdown_pct)
    max_exp_const = float(cfg.constitution.max_abs_exposure)
    eval_thresholds = resolve_eval_metric_thresholds(cfg.evaluation)

    active = ts.get("recovery_active", pd.Series(False, index=ts.index)).astype(bool)
    active_start = active & (~active.shift(fill_value=False))
    stress = (
        ts.get("drawdown", pd.Series(0.0, index=ts.index)).astype(float) > dd_thr
    ) | ts.get("immune_intervention", pd.Series(False, index=ts.index)).astype(bool)
    if {"realized_vol", "return_next"}.issubset(ts.columns):
        stress_events = detect_stress_events(
            ts,
            vol_percentile=float(cfg.evaluation.stress_vol_percentile),
            ret_percentile=float(cfg.evaluation.stress_return_percentile),
            drawdown_threshold=float(cfg.evaluation.stress_drawdown_threshold),
        )
    else:
        stress_events = []
    rerisk_metrics, rerisk_events, rerisk_stress_windows = compute_rerisk_metrics(
        run_df=ts,
        events=stress_events,
        rerisk_exposure_epsilon=eval_thresholds.rerisk_exposure_epsilon,
        rerisk_k_consecutive=eval_thresholds.rerisk_k_consecutive,
        stress_end_cooldown_steps=eval_thresholds.stress_end_cooldown_steps,
        stress_irr_threshold=eval_thresholds.stress_irr_threshold,
    )
    stress_mask = build_stress_mask(len(ts), rerisk_stress_windows)
    safe_mask = build_safe_mask(
        ts,
        safe_regime_conf_min=eval_thresholds.safe_regime_conf_min,
        safe_irr_max=eval_thresholds.safe_irr_max,
        stress_mask=stress_mask,
    )
    opp_pressure = opportunity_cost_pressure_series(ts)
    opp_pressure_positive_safe = bool(np.any(opp_pressure[safe_mask] > 0.0)) if len(ts) else False

    first_stress_idx = _first_index(stress)
    first_activation_idx = _first_index(active_start)
    first_post_recovery_nonzero_idx = None
    first_ramp_breach_idx = None

    if first_activation_idx is not None:
        post = ts.iloc[first_activation_idx + 1 :].copy()
        if not post.empty:
            nz = post["exposure"].astype(float).abs() > 1e-9
            if bool(nz.any()):
                first_post_recovery_nonzero_idx = int(post[nz].index[0])

            delta_abs = post["exposure"].astype(float).abs().diff().fillna(0.0)
            active_now = post["recovery_active"].astype(bool)
            active_prev = active_now.shift(fill_value=False)
            inc = (delta_abs > 1e-12) & active_now & active_prev
            per_row_ramp = post.get(
                "recovery_ramp_rate",
                pd.Series(float(cfg.recovery.ramp_rate), index=post.index),
            ).astype(float)
            ramp_breach = inc & (delta_abs > per_row_ramp + 1e-12)
            if bool(ramp_breach.any()):
                first_ramp_breach_idx = int(post[ramp_breach].index[0])

    deactivates_on_stress = False
    if first_activation_idx is not None:
        post = ts.iloc[first_activation_idx + 1 :].copy()
        if not post.empty:
            high_u = post.get("uncertainty_effective", post.get("uncertainty", pd.Series(1.0, index=post.index))).astype(float) > u_thr
            high_dd = post.get("drawdown", pd.Series(0.0, index=post.index)).astype(float) > dd_thr
            restress = high_u | high_dd
            if bool(restress.any()):
                restress_rows = post[restress]
                deactivates_on_stress = bool((~restress_rows["recovery_active"].astype(bool)).any())

    constitution_ok = bool(
        ts.get("drawdown", pd.Series(0.0, index=ts.index)).astype(float).max() <= max_dd_const + 1e-12
        and ts.get("exposure", pd.Series(0.0, index=ts.index)).astype(float).abs().max()
        <= max_exp_const + 1e-12
    )

    probation = ts.get("drawdown_state", pd.Series("NORMAL", index=ts.index)).astype(str).str.upper() == "PROBATION"
    max_exposure_probation = (
        float(ts.loc[probation, "exposure"].astype(float).abs().max()) if bool(probation.any()) else 0.0
    )

    checks = {
        "recovery_enabled_true": bool(ts.get("recovery_enabled", pd.Series(False, index=ts.index)).astype(bool).any()),
        "recovery_activates_post_stress": bool(
            first_activation_idx is not None
            and first_stress_idx is not None
            and first_activation_idx > first_stress_idx
        ),
        "post_recovery_nonzero_exposure": bool(first_post_recovery_nonzero_idx is not None),
        "ramp_rate_respected_on_exposure_increases": bool(first_ramp_breach_idx is None),
        "recovery_deactivates_on_re_stress": bool(deactivates_on_stress),
        "constitution_limits_preserved": bool(constitution_ok),
    }

    first_recovery_activation_ts = (
        ts.iloc[first_activation_idx]["timestamp"].isoformat() if first_activation_idx is not None else ""
    )
    first_post_recovery_nonzero_exposure_ts = (
        ts.iloc[first_post_recovery_nonzero_idx]["timestamp"].isoformat()
        if first_post_recovery_nonzero_idx is not None
        else ""
    )

    report = {
        "window": {
            "start": ts["timestamp"].min().isoformat(),
            "end": ts["timestamp"].max().isoformat(),
            "rows": int(len(ts)),
        },
        "checks": checks,
        "passed_all": bool(all(checks.values())),
        "timestamps": {
            "first_stress_timestamp": ts.iloc[first_stress_idx]["timestamp"].isoformat()
            if first_stress_idx is not None
            else "",
            "first_recovery_activation_timestamp": first_recovery_activation_ts,
            "first_post_recovery_nonzero_exposure_timestamp": first_post_recovery_nonzero_exposure_ts,
            "first_ramp_breach_timestamp": ts.iloc[first_ramp_breach_idx]["timestamp"].isoformat()
            if first_ramp_breach_idx is not None
            else "",
        },
        "metrics": {
            "max_exposure_during_probation": float(max_exposure_probation),
            "max_drawdown_in_window": float(ts.get("drawdown", pd.Series(0.0, index=ts.index)).astype(float).max()),
            "constitution_max_drawdown_limit": float(max_dd_const),
            "constitution_max_abs_exposure_limit": float(max_exp_const),
            "recovery_activation_count": int(active_start.sum()),
            "mean_recovery_target_exposure_cap": float(
                ts.get("recovery_target_exposure_cap", pd.Series(0.0, index=ts.index)).astype(float).mean()
            ),
            "mean_recovery_ramp_rate": float(
                ts.get("recovery_ramp_rate", pd.Series(0.0, index=ts.index)).astype(float).mean()
            ),
            "mean_safe_streak": float(
                ts.get("recovery_safe_streak", pd.Series(0, index=ts.index)).astype(float).mean()
            ),
            "max_safe_streak": int(
                ts.get("recovery_safe_streak", pd.Series(0, index=ts.index)).astype(int).max()
            ),
            "mean_time_since_last_immune": float(
                ts.get("time_since_last_immune", pd.Series(0, index=ts.index)).astype(float).mean()
            ),
            "opportunity_cost_pressure_safe_mean": (
                float(np.mean(opp_pressure[safe_mask])) if bool(np.any(safe_mask)) else None
            ),
            "opportunity_cost_pressure_stress_mean": (
                float(np.mean(opp_pressure[stress_mask])) if bool(np.any(stress_mask)) else None
            ),
            "opportunity_cost_pressure_positive_in_safe": bool(opp_pressure_positive_safe),
            "rerisk_time_mean_steps": rerisk_metrics.get("rerisk_time_mean_steps"),
            "rerisk_success_rate": rerisk_metrics.get("rerisk_success_rate"),
            "rerisk_success_rate_num": int(rerisk_metrics.get("rerisk_success_rate_num", 0)),
            "rerisk_success_rate_denom": int(rerisk_metrics.get("rerisk_success_rate_denom", 0)),
            "rerisk_detected_after_stress": bool(int(rerisk_metrics.get("rerisk_success_rate_num", 0)) > 0),
            "drawdown_state_counts": {
                str(k): int(v)
                for k, v in ts.get("drawdown_state", pd.Series("NORMAL", index=ts.index))
                .astype(str)
                .value_counts()
                .to_dict()
                .items()
            },
        },
        "rerisk_events": [
            {
                "event_id": int(r.get("event_id", -1)),
                "stress_start_timestamp": r.get("start_timestamp", ""),
                "stress_end_timestamp": r.get("end_timestamp", ""),
                "rerisk_time_steps": r.get("rerisk_time_steps"),
                "first_rerisk_timestamp_per_event": r.get("first_rerisk_timestamp_per_event"),
            }
            for r in rerisk_events
        ],
    }
    return report


def main() -> None:
    args = parse_args()
    loaded = load_config(args.config, require_recovery=True)

    cmd = [
        sys.executable,
        "-m",
        "amcs.cli.run_v5_life_chunks",
        "--config",
        args.config,
        "--output-root",
        args.output_root,
        "--max-rows",
        "0",
        "--chunk-rows",
        str(args.chunk_rows),
        "--top-windows",
        str(args.top_windows),
        "--start-ts",
        args.start_ts,
        "--end-ts",
        args.end_ts,
    ]
    if args.deterministic:
        cmd.append("--deterministic")
    subprocess.check_call(cmd)

    out_root = Path(args.output_root)
    ts_path = _timeseries_path(out_root)
    if not ts_path.exists():
        raise FileNotFoundError(f"timeseries.csv missing: {ts_path}")
    ts = pd.read_csv(ts_path)
    report = _build_acceptance_report(loaded.cfg, ts)
    out_path = out_root / "recovery_acceptance_report.json"
    _write_report(out_path, report)

    if args.require_pass and not bool(report.get("passed_all", False)):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
