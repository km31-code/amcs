"""CLI: deterministic chunked v5 life simulation with continuous runtime state."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
import pickle
import random
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd

from amcs.cli.behavior_watch import (
    EventWindow,
    build_decision_trace,
    plot_timeline,
)
from amcs.config.load import load_config
from amcs.common.config import AMCSConfig
from amcs.common.types import ConstitutionDecision, InternalState, LineageRecord, Outcome
from amcs.common.utils import ensure_dir, hash_dict, set_global_seed, to_jsonable
from amcs.baselines.buy_and_hold_long import BuyAndHoldLongAgent
from amcs.baselines.trend_sma_cross import TrendSmaCrossAgent
from amcs.baselines.vol_target_long import VolTargetLongAgent
from amcs.learning_plane.control.hierarchical.agent import CandidateAMCSAgent
from amcs.learning_plane.evaluation.ablations import _candidate_cfg
from amcs.learning_plane.evaluation.harness import (
    _build_observation,
    _default_immune,
    _derive_features,
    _load_market_df,
    _warmup_index,
)
from amcs.learning_plane.evaluation.metrics_consistency import (
    build_safe_mask,
    build_stress_mask,
    opportunity_cost_pressure_series,
    resolve_eval_metric_thresholds,
)
from amcs.learning_plane.evaluation.metrics import compute_metrics, detect_stress_events
from amcs.learning_plane.evaluation.metrics_rerisk import compute_rerisk_metrics
from amcs.learning_plane.evaluation.plots import plot_run
from amcs.live_plane.constitution.constraints import ConstitutionLayer
from amcs.live_plane.decision.decision_loop import DecisionLoop
from amcs.live_plane.lineage.writer import LineageWriter
from amcs.live_plane.restart_state import ChunkRuntimeState
from amcs.live_plane.risk.exposure import transaction_cost_proxy
from amcs.live_plane.risk.real_time_metrics import update_internal_state
from amcs.model_registry.registry import file_sha256


@dataclass
class ChunkSpec:
    chunk_index: int
    start_t: int
    end_t_exclusive: int
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    chunk_name: str


GATE_NONE = "NONE"
GATE_IMMUNE_THROTTLE = "IMMUNE_THROTTLE"
GATE_IMMUNE_SHADOW = "IMMUNE_SHADOW"
GATE_UNCERTAINTY_VETO = "UNCERTAINTY_VETO"
GATE_IRREVERSIBILITY_CAP = "IRREVERSIBILITY_CAP"
GATE_LIQUIDITY_DANGER = "LIQUIDITY_DANGER"
GATE_DD_VELOCITY = "DRAWdown_VELOCITY"
GATE_DAILY_LOSS = "DAILY_LOSS_CAP"
GATE_MAX_DD_KILL = "MAX_DRAWDOWN_KILL"
GATE_NOVELTY_EMERGENCY = "NOVELTY_EMERGENCY"
GATE_DRIFT_EMERGENCY = "DRIFT_EMERGENCY"
GATE_LOW_REGIME_CONF = "LOW_REGIME_CONF"
GATE_OTHER = "OTHER"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run chunked deterministic v5 life simulation")
    p.add_argument("--config", default="amcs/config/diagnostic_v5.yaml")
    p.add_argument("--output-root", default="artifacts/v5_life_2y")
    p.add_argument(
        "--agent",
        default="v5_amcs",
        choices=["v5_amcs", "vol_target_long", "buy_and_hold_long", "trend_sma_cross"],
        help="Controller to replay through the life-sim artifact pipeline.",
    )
    p.add_argument(
        "--buyhold-exposure",
        type=float,
        default=None,
        help="Buy-and-hold baseline fixed long exposure (default: 1.0).",
    )
    p.add_argument(
        "--vol-lookback-steps",
        type=int,
        default=None,
        help="Vol-target-long lookback in steps (default: 288 for 5m bars).",
    )
    p.add_argument(
        "--vol-target-annual",
        type=float,
        default=None,
        help="Vol-target-long annualized target volatility (default: 0.20).",
    )
    p.add_argument(
        "--vol-max-leverage",
        type=float,
        default=None,
        help="Vol-target-long max leverage/exposure cap (default: 1.0).",
    )
    p.add_argument(
        "--trend-sma-fast-steps",
        type=int,
        default=None,
        help="Trend baseline fast SMA window in steps (default: 48).",
    )
    p.add_argument(
        "--trend-sma-slow-steps",
        type=int,
        default=None,
        help="Trend baseline slow SMA window in steps (default: 288).",
    )
    p.add_argument(
        "--trend-long-exposure",
        type=float,
        default=None,
        help="Trend baseline long exposure level (default: 1.0).",
    )
    p.add_argument(
        "--trend-flat-exposure",
        type=float,
        default=None,
        help="Trend baseline flat exposure level (default: 0.0).",
    )
    p.add_argument("--max-rows", type=int, default=210240)
    p.add_argument("--chunk-rows", type=int, default=26000)
    p.add_argument("--top-windows", type=int, default=3)
    p.add_argument("--start-ts", default="", help="Optional UTC ISO timestamp for bounded replay start")
    p.add_argument("--end-ts", default="", help="Optional UTC ISO timestamp for bounded replay end")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--with-introspection", action="store_true")
    p.add_argument(
        "--stop-after-chunk",
        type=int,
        default=0,
        help="If >0, stop after writing checkpoint for this chunk index (for restart drills).",
    )
    p.add_argument(
        "--debug-boundary-ts",
        default="",
        help="Optional UTC timestamp. Captures runtime state exactly at this boundary (state before processing this timestamp).",
    )
    p.add_argument(
        "--debug-boundary-state-path",
        default="",
        help="Optional path for the captured boundary runtime state payload (JSON).",
    )
    p.add_argument(
        "--debug-initial-state-path",
        default="",
        help="Optional path to dump runtime state right after checkpoint restore and before replay.",
    )
    p.add_argument(
        "--heartbeat-steps",
        type=int,
        default=0,
        help="If >0, emit heartbeat every N replay steps.",
    )
    p.add_argument(
        "--no-final-prints",
        action="store_true",
        help="Suppress trailing artifact path prints.",
    )
    return p.parse_args()


def _build_agent_from_args(args: argparse.Namespace, cfg: AMCSConfig) -> tuple[object, dict[str, Any]]:
    if args.agent == "v5_amcs":
        agent = CandidateAMCSAgent(_candidate_cfg(cfg))
        agent.name = "v5_amcs"
        return agent, {"agent_kind": "v5_amcs", "summary_notes": []}

    all_baselines = cfg.baselines if isinstance(cfg.baselines, dict) else {}
    if args.agent == "vol_target_long":
        baseline_cfg = all_baselines.get("vol_target_long", {})
        lookback_steps = int(
            args.vol_lookback_steps
            if args.vol_lookback_steps is not None
            else baseline_cfg.get("lookback_steps", 288)
        )
        target_vol_annual = float(
            args.vol_target_annual
            if args.vol_target_annual is not None
            else baseline_cfg.get("target_vol_annual", 0.20)
        )
        max_leverage = float(
            args.vol_max_leverage
            if args.vol_max_leverage is not None
            else baseline_cfg.get("max_leverage", 1.0)
        )

        agent = VolTargetLongAgent(
            lookback_steps=lookback_steps,
            target_vol_annual=target_vol_annual,
            max_leverage=max_leverage,
            interval_minutes=int(cfg.data.interval_minutes),
        )
        notes = [
            (
                "vol_target_long annualization convention: "
                "realized_vol_annual_t = std(log(1+r)) over lookback "
                f"{lookback_steps} steps * sqrt((365*24*60)/{int(cfg.data.interval_minutes)})."
            ),
            (
                "vol_target_long exposure rule: "
                "w_t = clip(target_vol_annual / realized_vol_annual_t, 0, max_leverage), sign fixed at +1."
            ),
        ]
        return agent, {
            "agent_kind": "vol_target_long",
            "summary_notes": notes,
            "vol_target_long_params": {
                "lookback_steps": int(lookback_steps),
                "target_vol_annual": float(target_vol_annual),
                "max_leverage": float(max_leverage),
                "interval_minutes": int(cfg.data.interval_minutes),
            },
        }

    if args.agent == "buy_and_hold_long":
        baseline_cfg = all_baselines.get("buy_and_hold_long", {})
        exposure = float(
            args.buyhold_exposure
            if args.buyhold_exposure is not None
            else baseline_cfg.get("exposure", 1.0)
        )
        agent = BuyAndHoldLongAgent(exposure=exposure)
        return agent, {
            "agent_kind": "buy_and_hold_long",
            "summary_notes": [
                "buy_and_hold_long rule: target exposure fixed at 1.0 long each step (constitution still enforced)."
            ],
            "buy_and_hold_long_params": {"exposure": float(exposure)},
        }

    if args.agent == "trend_sma_cross":
        baseline_cfg = all_baselines.get("trend_sma_cross", {})
        fast_steps = int(
            args.trend_sma_fast_steps
            if args.trend_sma_fast_steps is not None
            else baseline_cfg.get("sma_fast_steps", 48)
        )
        slow_steps = int(
            args.trend_sma_slow_steps
            if args.trend_sma_slow_steps is not None
            else baseline_cfg.get("sma_slow_steps", 288)
        )
        long_exposure = float(
            args.trend_long_exposure
            if args.trend_long_exposure is not None
            else baseline_cfg.get("long_exposure", 1.0)
        )
        flat_exposure = float(
            args.trend_flat_exposure
            if args.trend_flat_exposure is not None
            else baseline_cfg.get("flat_exposure", 0.0)
        )
        agent = TrendSmaCrossAgent(
            sma_fast_steps=fast_steps,
            sma_slow_steps=slow_steps,
            long_exposure=long_exposure,
            flat_exposure=flat_exposure,
        )
        return agent, {
            "agent_kind": "trend_sma_cross",
            "summary_notes": [
                (
                    "trend_sma_cross rule: long when SMA_fast > SMA_slow else flat "
                    f"(fast={fast_steps}, slow={slow_steps}, long={long_exposure}, flat={flat_exposure})."
                )
            ],
            "trend_sma_cross_params": {
                "sma_fast_steps": int(fast_steps),
                "sma_slow_steps": int(slow_steps),
                "long_exposure": float(long_exposure),
                "flat_exposure": float(flat_exposure),
            },
        }

    raise ValueError(f"Unsupported agent selection: {args.agent}")


def _split_codes(code: str) -> list[str]:
    if not code:
        return []
    out: list[str] = []
    for part in str(code).replace("|", "+").split("+"):
        s = part.strip()
        if s:
            out.append(s)
    return out


def _binding_gate_fields(
    *,
    proposal_target: float,
    current_exposure: float,
    final_target: float,
    proposal_uncertainty: float,
    reason_codes: list[str],
    immune_explanation_code: str,
    immune_shadow_mode: bool,
    immune_throttle: float,
    immune_intervention: bool,
    regime_confidence: float,
    irreversibility_probability: float,
    liquidity_proxy: float,
    daily_loss_pct: float,
    drawdown_velocity: float,
    drawdown: float,
    cfg: AMCSConfig,
) -> tuple[str, str, str, str]:
    eps = 1e-8
    rc = list(reason_codes or [])
    rc_set = set(rc)

    immune_codes = _split_codes(immune_explanation_code)
    immune_reason_code = "|".join(immune_codes) if immune_codes and immune_codes != ["NOMINAL"] else "NONE"
    constraint_clip_mask = "|".join(rc) if rc else "NONE"

    attempted_increase = abs(float(proposal_target)) > abs(float(current_exposure)) + eps
    blocked_increase = abs(float(final_target)) <= abs(float(current_exposure)) + eps and attempted_increase

    immune_related_clip = bool(
        immune_intervention
        or immune_shadow_mode
        or float(immune_throttle) < 0.999999
        or any(x.startswith("IMMUNE_") for x in rc)
        or ("SHADOW_MODE" in rc_set)
    )
    immune_clamp = immune_related_clip and (blocked_increase or bool(rc))

    def _detail(s: str) -> str:
        return s[:220]

    if immune_clamp:
        if immune_shadow_mode or ("SHADOW_MODE" in rc_set) or ("SHADOW_MODE" in immune_codes):
            return (
                GATE_IMMUNE_SHADOW,
                _detail(f"immune shadow_mode=True; throttle={float(immune_throttle):.4f}"),
                immune_reason_code,
                constraint_clip_mask,
            )
        if any("LOW_REGIME_CONF" in x for x in immune_codes):
            return (
                GATE_LOW_REGIME_CONF,
                _detail(
                    f"regime_confidence {float(regime_confidence):.4f} <= low_regime_confidence_threshold {float(cfg.immune.low_regime_confidence_threshold):.4f}"
                ),
                immune_reason_code,
                constraint_clip_mask,
            )
        if ("NOVELTY_PLUS_DRAWDOWN" in rc_set) or any("NOVELTY" in x for x in immune_codes):
            return (
                GATE_NOVELTY_EMERGENCY,
                _detail(
                    f"novelty emergency; drawdown={float(drawdown):.4f}, novelty_threshold={float(cfg.constitution.novelty_emergency_threshold):.4f}"
                ),
                immune_reason_code,
                constraint_clip_mask,
            )
        if ("CALIBRATION_DRIFT" in rc_set) or any("CALIBRATION_DRIFT" in x for x in immune_codes):
            return (
                GATE_DRIFT_EMERGENCY,
                _detail(
                    f"calibration drift guard; drift_threshold={float(cfg.constitution.drift_emergency_threshold):.4f}"
                ),
                immune_reason_code,
                constraint_clip_mask,
            )
        return (
            GATE_IMMUNE_THROTTLE,
            _detail(f"immune throttle {float(immune_throttle):.4f}; immune_reason={immune_reason_code}"),
            immune_reason_code,
            constraint_clip_mask,
        )

    if ("UNCERTAINTY_VETO" in rc_set) or blocked_increase and proposal_uncertainty >= float(cfg.immune.no_increase_uncertainty):
        return (
            GATE_UNCERTAINTY_VETO,
            _detail(
                f"uncertainty {float(proposal_uncertainty):.4f} > no_increase_uncertainty {float(cfg.immune.no_increase_uncertainty):.4f}"
            ),
            immune_reason_code,
            constraint_clip_mask,
        )

    if "IRREVERSIBLE_STATE_AVOIDANCE" in rc_set:
        return (
            GATE_IRREVERSIBILITY_CAP,
            _detail(
                f"irreversibility {float(irreversibility_probability):.4f} > max_irreversible_prob {float(cfg.constitution.max_irreversible_prob):.4f}"
            ),
            immune_reason_code,
            constraint_clip_mask,
        )

    if "LIQUIDITY_DANGER" in rc_set:
        return (
            GATE_LIQUIDITY_DANGER,
            _detail(
                f"liquidity_proxy {float(liquidity_proxy):.4f} >= liquidity_danger_threshold {float(cfg.constitution.liquidity_danger_threshold):.4f}"
            ),
            immune_reason_code,
            constraint_clip_mask,
        )

    if "DRAWDOWN_VELOCITY" in rc_set:
        return (
            GATE_DD_VELOCITY,
            _detail(
                f"drawdown_velocity {float(drawdown_velocity):.4f} >= drawdown_velocity_limit {float(cfg.constitution.drawdown_velocity_limit):.4f}"
            ),
            immune_reason_code,
            constraint_clip_mask,
        )

    if "MAX_DAILY_LOSS" in rc_set:
        return (
            GATE_DAILY_LOSS,
            _detail(
                f"daily_loss_pct {float(daily_loss_pct):.4f} >= max_daily_loss_pct {float(cfg.constitution.max_daily_loss_pct):.4f}"
            ),
            immune_reason_code,
            constraint_clip_mask,
        )

    if "KILL_SWITCH" in rc_set:
        return (
            GATE_MAX_DD_KILL,
            _detail(
                f"drawdown {float(drawdown):.4f} >= max_drawdown_pct {float(cfg.constitution.max_drawdown_pct):.4f}"
            ),
            immune_reason_code,
            constraint_clip_mask,
        )

    if "NOVELTY_PLUS_DRAWDOWN" in rc_set:
        return (
            GATE_NOVELTY_EMERGENCY,
            _detail("novelty plus drawdown emergency fired"),
            immune_reason_code,
            constraint_clip_mask,
        )

    if "CALIBRATION_DRIFT" in rc_set:
        return (
            GATE_DRIFT_EMERGENCY,
            _detail("calibration drift emergency fired"),
            immune_reason_code,
            constraint_clip_mask,
        )

    if rc_set:
        return (
            GATE_OTHER,
            _detail(f"reason_codes={constraint_clip_mask}"),
            immune_reason_code,
            constraint_clip_mask,
        )

    return (GATE_NONE, "none", immune_reason_code, constraint_clip_mask)


def _trade_ledger_from_timeseries(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty or "exposure" not in df.columns:
        return pd.DataFrame(
            columns=[
                "timestamp",
                "side",
                "delta_exposure",
                "resulting_exposure",
                "chosen_action",
                "reason_code",
                "decision_id",
                "market_price",
                "realized_pnl",
                "equity_after_trade",
                "uncertainty",
                "irreversibility_probability",
                "inferred_mode",
                "inferred_mode_confidence",
                "regime_confidence",
                "immune_intervention",
            ]
        )

    rows: list[dict[str, Any]] = []
    prev = float(df.iloc[0]["exposure"])
    eps = 1e-12
    for _, r in df.iterrows():
        cur = float(r.get("exposure", 0.0))
        delta = cur - prev
        if abs(delta) <= eps:
            prev = cur
            continue
        if abs(cur) <= 1e-9 and abs(prev) > 1e-9:
            side = "flatten"
        elif delta > 0:
            side = "increase"
        else:
            side = "decrease"

        reason_parts = [
            str(r.get("binding_gate", GATE_NONE)),
            str(r.get("immune_reason_code", "NONE")),
            str(r.get("constraint_clip_mask", "NONE")),
        ]
        reason_code = "|".join([x for x in reason_parts if x and x != "NONE"]) or "NONE"
        rows.append(
            {
                "timestamp": r["timestamp"],
                "side": side,
                "delta_exposure": float(delta),
                "resulting_exposure": float(cur),
                "chosen_action": str(r.get("chosen_action", "")),
                "reason_code": reason_code,
                "decision_id": int(r.get("decision_id", -1)),
                "market_price": float(r.get("market_price", r.get("close", np.nan))),
                "realized_pnl": float(r.get("pnl_delta", 0.0)),
                "equity_after_trade": float(r.get("mark_equity", r.get("equity", np.nan))),
                "uncertainty": float(r.get("uncertainty", 0.0)),
                "irreversibility_probability": float(r.get("irreversibility_probability", 0.0)),
                "inferred_mode": str(r.get("inferred_mode", "UNKNOWN")),
                "inferred_mode_confidence": float(r.get("inferred_mode_confidence", 0.0)),
                "regime_confidence": float(r.get("regime_confidence", 0.0)),
                "immune_intervention": bool(r.get("immune_intervention", False)),
            }
        )
        prev = cur
    return pd.DataFrame(rows)


def _dataset_fingerprint(cfg: AMCSConfig, raw_df: pd.DataFrame) -> dict[str, Any]:
    bars_path = Path(cfg.data.bars_path)
    funding_path = Path(cfg.data.funding_path) if cfg.data.funding_path else None
    out: dict[str, Any] = {
        "bars_path": str(bars_path),
        "bars_sha256": file_sha256(bars_path) if bars_path.exists() else "missing",
        "rows": int(len(raw_df)),
        "start": str(pd.to_datetime(raw_df["timestamp"], utc=True).min()) if not raw_df.empty else "",
        "end": str(pd.to_datetime(raw_df["timestamp"], utc=True).max()) if not raw_df.empty else "",
    }
    if funding_path is not None:
        out["funding_path"] = str(funding_path)
        out["funding_sha256"] = file_sha256(funding_path) if funding_path.exists() else "missing"
    return out


def _top_event_windows(run_df: pd.DataFrame, cfg: AMCSConfig, top_n: int) -> list[EventWindow]:
    if run_df.empty:
        return []
    events = detect_stress_events(
        run_df,
        vol_percentile=cfg.evaluation.stress_vol_percentile,
        ret_percentile=cfg.evaluation.stress_return_percentile,
        drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
    )
    selected = []
    for ev in sorted(events, key=lambda x: x.severity, reverse=True):
        s = pd.to_datetime(ev.start_ts, utc=True)
        if all(abs(s - pd.to_datetime(x.start_ts, utc=True)) > pd.Timedelta(days=14) for x in selected):
            selected.append(ev)
        if len(selected) >= max(1, int(top_n)):
            break

    out: list[EventWindow] = []
    for i, ev in enumerate(selected, start=1):
        os_ = pd.to_datetime(ev.start_ts, utc=True)
        oe_ = pd.to_datetime(ev.end_ts, utc=True)
        out.append(
            EventWindow(
                event_id=f"event_{i}",
                start=os_ - pd.Timedelta(hours=24),
                end=oe_ + pd.Timedelta(hours=48),
                origin_start=os_,
                origin_end=oe_,
                label=f"stress_{i}",
                severity=float(ev.severity),
            )
        )
    return out


def _chunk_specs(df: pd.DataFrame, warmup: int, chunk_rows: int) -> list[ChunkSpec]:
    last_idx = len(df) - 1
    start_t = warmup
    end_exclusive = last_idx
    specs: list[ChunkSpec] = []

    t = start_t
    i = 1
    while t < end_exclusive:
        te = min(end_exclusive, t + max(1, int(chunk_rows)))
        ts0 = pd.to_datetime(df.iloc[t]["timestamp"], utc=True)
        ts1 = pd.to_datetime(df.iloc[te - 1]["timestamp"], utc=True)
        name = f"chunk_{ts0.strftime('%Y%m')}_{ts1.strftime('%Y%m')}"
        specs.append(
            ChunkSpec(
                chunk_index=i,
                start_t=t,
                end_t_exclusive=te,
                start_ts=ts0,
                end_ts=ts1,
                chunk_name=name,
            )
        )
        i += 1
        t = te
    return specs


def _capture_runtime_state(
    *,
    config_hash: str,
    agent: object,
    next_chunk_idx: int,
    replay_step_count: int,
    internal: InternalState,
    daily_loss_pct: float,
    drawdown_velocity: float,
    max_drawdown_so_far: float,
) -> ChunkRuntimeState:
    agent_name = str(getattr(agent, "name", "unknown"))
    runtime_state = (
        agent.export_runtime_state() if hasattr(agent, "export_runtime_state") else {}
    )
    drawdown_state = str(
        getattr(getattr(agent, "_immune_directive", None), "drawdown_state", "NORMAL")
    )
    last_immune_step = int(getattr(agent, "_recovery_diag", {}).get("last_immune_step", -1))
    return ChunkRuntimeState.capture(
        config_hash=str(config_hash),
        agent_name=agent_name,
        next_chunk_idx=int(next_chunk_idx),
        replay_step_count=int(replay_step_count),
        internal=internal,
        daily_loss_pct=float(daily_loss_pct),
        drawdown_velocity=float(drawdown_velocity),
        max_drawdown_so_far=float(max_drawdown_so_far),
        peak_equity=float(internal.peak_equity),
        drawdown_state=drawdown_state,
        last_immune_step=last_immune_step,
        agent_runtime_state=runtime_state,
        numpy_random_state=np.random.get_state(),
        python_random_state=random.getstate(),
    )


def _restore_runtime_state(
    *,
    agent: object,
    state: ChunkRuntimeState,
) -> tuple[InternalState, float, float, float, int, int]:
    internal = InternalState.model_validate(state.internal_state)
    daily_loss_pct = float(state.daily_loss_pct)
    drawdown_velocity = float(state.drawdown_velocity)
    max_drawdown_so_far = float(state.max_drawdown_so_far)
    next_chunk_idx = int(state.next_chunk_idx)
    replay_step_count = int(state.replay_step_count)
    if hasattr(agent, "load_runtime_state"):
        agent.load_runtime_state(state.agent_runtime_state)
    if state.numpy_random_state is not None:
        try:
            np.random.set_state(state.numpy_random_state)
        except Exception:
            pass
    if state.python_random_state is not None:
        try:
            random.setstate(state.python_random_state)
        except Exception:
            pass
    return (
        internal,
        daily_loss_pct,
        drawdown_velocity,
        max_drawdown_so_far,
        next_chunk_idx,
        replay_step_count,
    )


def _runtime_boundary_snapshot(
    *,
    runtime_state: ChunkRuntimeState,
) -> dict[str, Any]:
    agent_runtime = runtime_state.agent_runtime_state or {}
    feature_state = {
        "alpha_advisor": to_jsonable(agent_runtime.get("alpha_advisor", {})),
        "novelty": to_jsonable(agent_runtime.get("novelty", {})),
        "calibration": to_jsonable(agent_runtime.get("calibration", {})),
        "regime_inferencer": to_jsonable(agent_runtime.get("regime_inferencer", {})),
    }
    maturation_state = {
        "alpha_maturation": to_jsonable(
            (agent_runtime.get("alpha_advisor", {}) or {}).get("maturation", {})
        ),
        "last_counterfactual_exposures": to_jsonable(
            agent_runtime.get("last_counterfactual_exposures", {})
        ),
        "last_counterfactual_delta_pnl": to_jsonable(
            agent_runtime.get("last_counterfactual_delta_pnl", {})
        ),
        "last_decision_context": to_jsonable(agent_runtime.get("last_decision_context", {})),
    }
    governance_state = {
        "immune_system": to_jsonable(agent_runtime.get("immune_system", {})),
        "recovery_controller": to_jsonable(agent_runtime.get("recovery_controller", {})),
        "immune_directive": to_jsonable(agent_runtime.get("immune_directive", {})),
        "recovery_directive": to_jsonable(agent_runtime.get("recovery_directive", {})),
        "recovery_diag": to_jsonable(agent_runtime.get("recovery_diag", {})),
        "drawdown_state": str(runtime_state.drawdown_state),
    }
    portfolio_state = {
        "internal_state": to_jsonable(runtime_state.internal_state),
        "daily_loss_pct": float(runtime_state.daily_loss_pct),
        "drawdown_velocity": float(runtime_state.drawdown_velocity),
        "max_drawdown_so_far": float(runtime_state.max_drawdown_so_far),
        "executor_state": to_jsonable(agent_runtime.get("executor", {})),
        "equity_curve": to_jsonable(agent_runtime.get("equity_curve", [])),
    }
    return {
        "meta": {
            "checkpoint_version": int(runtime_state.checkpoint_version),
            "config_hash": str(runtime_state.config_hash),
            "agent_name": str(runtime_state.agent_name),
            "next_chunk_idx": int(runtime_state.next_chunk_idx),
            "replay_step_count": int(runtime_state.replay_step_count),
            "last_immune_step": int(runtime_state.last_immune_step),
        },
        "feature_state": feature_state,
        "maturation_state": maturation_state,
        "governance_state": governance_state,
        "portfolio_state": portfolio_state,
    }


def _model_registry_manifest() -> dict[str, Any]:
    return {
        "perception_encoder_version": "failure_mode_head_v1",
        "regime_model_version": "regime_inferencer_v1",
        "world_model_version": "counterfactual_world_model_v5",
        "calibrators_version": "none",
        "policy_components_version": "allocator_tactician_executor_v5",
        "model_registry_hashes": [],
        "registry_manifest_path": "",
    }


def _event_dossier(
    event: EventWindow,
    merged: pd.DataFrame,
    trace_path: Path,
    *,
    counterfactual_available: bool,
) -> str:
    w = merged[(merged["timestamp"] >= event.start) & (merged["timestamp"] <= event.end)].copy()
    pre = merged[(merged["timestamp"] >= event.start) & (merged["timestamp"] < event.origin_start)].copy()
    dd = merged[(merged["timestamp"] >= event.origin_start) & (merged["timestamp"] <= event.origin_end)].copy()
    post = merged[(merged["timestamp"] > event.origin_end) & (merged["timestamp"] <= event.end)].copy()

    def _m(df: pd.DataFrame, col: str) -> float:
        if df.empty or col not in df.columns:
            return float("nan")
        return float(df[col].mean())

    max_dd = float(w.get("drawdown", pd.Series([np.nan])).max()) if not w.empty else float("nan")
    pre_exp = _m(pre, "exposure_final")
    dd_exp = _m(dd, "exposure_final")
    post_exp = _m(post, "exposure_final")
    pre_u = _m(pre, "uncertainty")
    dd_u = _m(dd, "uncertainty")
    dd_irr = _m(dd, "irreversibility_probability")
    dd_immune = _m(dd, "immune_override")
    dd_const = _m(dd, "constitution_override")
    top_mode = "UNKNOWN"
    if not dd.empty and "failure_mode_label" in dd.columns and not dd["failure_mode_label"].dropna().empty:
        top_mode = str(dd["failure_mode_label"].value_counts().index[0])

    candidate_note = (
        "- `top3_candidates` column shows futures/tail stats that influenced decisions."
        if counterfactual_available
        else "- `top3_candidates` is not applicable for this baseline controller."
    )

    return "\n".join(
        [
            f"# {event.event_id}",
            "",
            f"- lead-in: {event.start} -> {event.origin_start}",
            f"- drawdown: {event.origin_start} -> {event.origin_end}",
            f"- recovery: {event.origin_end} -> {event.end}",
            f"- severity: {event.severity:.6f}",
            "",
            "Behavior summary:",
            f"- max_drawdown_in_window={max_dd:.6f}",
            f"- mean_exposure lead-in/drawdown/recovery = {pre_exp:.6f} / {dd_exp:.6f} / {post_exp:.6f}",
            f"- mean_uncertainty lead-in/drawdown = {pre_u:.6f} / {dd_u:.6f}",
            f"- mean_irreversibility drawdown = {dd_irr:.6f}",
            f"- dominant_failure_mode drawdown = {top_mode}",
            f"- immune_override_rate drawdown = {dd_immune:.6f}",
            f"- constitution_override_rate drawdown = {dd_const:.6f}",
            "",
            "Evidence:",
            f"- decision_trace: `{trace_path}`",
            candidate_note,
            "",
        ]
    )


def _write_top_summary(
    out_root: Path,
    chunks: list[ChunkSpec],
    run_df: pd.DataFrame,
    events: list[EventWindow],
    metrics: dict[str, Any],
    agent_name: str,
    extra_notes: list[str],
    include_introspection: bool,
) -> None:
    lines = [
        "# v5 Life Simulation (Chunked)",
        "",
        f"- generated_at_utc: {datetime.now(timezone.utc).isoformat()}",
        f"- output_root: `{out_root}`",
        f"- chunks_completed: {len(chunks)}",
        f"- rows_replayed: {len(run_df)}",
        f"- date_range: {run_df['timestamp'].min() if not run_df.empty else 'n/a'} -> {run_df['timestamp'].max() if not run_df.empty else 'n/a'}",
        "",
        "Continuous-run metrics:",
        f"- max_drawdown={float(metrics.get('max_drawdown', np.nan)):.6f}",
        f"- exposure_churn={float(metrics.get('exposure_churn', np.nan)):.6f}",
        f"- flatness_ratio={float(metrics.get('flatness_ratio', np.nan)):.6f}",
        f"- tail_loss_probability={float(metrics.get('tail_loss_probability', np.nan)):.6f}",
        "",
        "Stress windows (top severity):",
    ]
    for ev in events:
        lines.append(
            f"- {ev.event_id}: onset={ev.origin_start} -> {ev.origin_end}, severity={ev.severity:.6f}"
        )

    lines.extend(
        [
            "",
            "Artifacts:",
            f"- `results/run_full_history/base/{agent_name}/lineage.jsonl`",
            f"- `results/run_full_history/base/{agent_name}/timeseries.csv`",
            "- `trade_ledger.csv`",
            "- `exposure_timeseries.csv`",
            "- `summary.json`",
            "- `rerisk_events.json`",
            "- `recovery_report.json`",
            "- `proof_pack/summary.md`",
            "- `proof_pack/event_dossiers/`",
            "- `proof_pack/traces/`",
            "",
        ]
    )
    if extra_notes:
        lines.extend(["Run notes:"])
        lines.extend([f"- {x}" for x in extra_notes])
        lines.append("")
    if include_introspection:
        lines.extend(
            [
                "Introspection:",
                "- `trade_ledger.csv`",
                "- `exposure_timeseries.csv`",
                "- `readable_behavior_report.md`",
                "",
            ]
        )
    (out_root / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _ensure_readable_behavior_stub(out_root: Path, agent_name: str) -> Path:
    path = out_root / "readable_behavior_report.md"
    if path.exists():
        return path
    path.write_text(
        "\n".join(
            [
                "# Behavior Report",
                "",
                f"Not applicable: detailed AMCS behavior introspection is not generated for `{agent_name}`.",
                "",
                "This placeholder is emitted intentionally to preserve artifact completeness.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


def _ensure_top_level_plots(out_root: Path, results_root: Path, proof_root: Path) -> Path:
    plots_root = ensure_dir(out_root / "plots")
    src_timeseries = results_root / "timeseries.png"
    if src_timeseries.exists():
        shutil.copy2(src_timeseries, plots_root / "equity_exposure_uncertainty.png")
    for i in (1, 2, 3):
        src = proof_root / "plots" / f"timeline_event_{i}.png"
        if src.exists():
            shutil.copy2(src, plots_root / src.name)
    return plots_root


def _plot_alpha_weights_over_time(out_root: Path, run_df: pd.DataFrame) -> str | None:
    required = ["alpha_weight_trend", "alpha_weight_carry", "alpha_weight_vol"]
    if any(c not in run_df.columns for c in required):
        return None
    data = run_df[required].astype(float)
    if not np.isfinite(data.to_numpy()).any():
        return None
    try:
        import matplotlib.pyplot as plt
    except Exception:
        return None

    plots_root = ensure_dir(out_root / "plots")
    out_path = plots_root / "alpha_weights_over_time.png"
    t = (
        pd.to_datetime(run_df["timestamp"], utc=True)
        if "timestamp" in run_df.columns
        else np.arange(len(run_df))
    )

    fig, ax = plt.subplots(figsize=(12, 4.5))
    series: list[tuple[str, str]] = [
        ("alpha_weight_trend", "trend"),
        ("alpha_weight_carry", "carry"),
        ("alpha_weight_vol", "vol"),
    ]
    if "alpha_weight_mean_reversion" in run_df.columns:
        series.append(("alpha_weight_mean_reversion", "mean_reversion"))
    if "alpha_weight_chop_detector" in run_df.columns:
        series.append(("alpha_weight_chop_detector", "chop_detector"))
    if "alpha_weight_downside_volatility" in run_df.columns:
        series.append(("alpha_weight_downside_volatility", "downside_volatility"))
    if "alpha_weight_skew_asymmetry" in run_df.columns:
        series.append(("alpha_weight_skew_asymmetry", "skew_asymmetry"))
    if "alpha_weight_vol_risk_premia" in run_df.columns:
        series.append(("alpha_weight_vol_risk_premia", "vol_risk_premia"))
    if "alpha_weight_funding_pressure" in run_df.columns:
        series.append(("alpha_weight_funding_pressure", "funding_pressure"))
    for col, label in series:
        ax.plot(t, run_df[col].astype(float), label=label, linewidth=1.2)
    ax.set_title("Alpha Maturation Weights Over Time")
    ax.set_ylabel("Weight")
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return str(out_path)


def main() -> None:
    args = parse_args()
    loaded = load_config(args.config, require_recovery=True)
    raw_cfg = loaded.snapshot
    cfg = loaded.cfg
    agent, agent_meta = _build_agent_from_args(args, cfg)
    set_global_seed(cfg.run.seed)

    if args.deterministic:
        os.environ["PYTHONHASHSEED"] = str(cfg.run.seed)
        try:
            import torch

            torch.use_deterministic_algorithms(True, warn_only=True)
            if torch.backends.cudnn.is_available():
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        except Exception:
            pass

    out_root = Path(args.output_root)
    if out_root.exists() and not args.resume:
        raise FileExistsError(f"{out_root} already exists; use --resume or choose a new --output-root")
    ensure_dir(out_root)

    results_root = ensure_dir(out_root / "results" / "run_full_history" / "base" / agent.name)
    proof_root = ensure_dir(out_root / "proof_pack")
    ensure_dir(proof_root / "event_dossiers")
    ensure_dir(proof_root / "traces")
    ensure_dir(proof_root / "plots")

    raw_df = _load_market_df(cfg)
    df = _derive_features(raw_df, cfg)
    if args.max_rows > 0 and len(df) > args.max_rows:
        df = df.tail(args.max_rows).reset_index(drop=True)
    if args.start_ts:
        s = pd.to_datetime(args.start_ts, utc=True)
        df = df[df["timestamp"] >= s].copy().reset_index(drop=True)
    if args.end_ts:
        e = pd.to_datetime(args.end_ts, utc=True)
        df = df[df["timestamp"] <= e].copy().reset_index(drop=True)

    warmup = _warmup_index(cfg)
    if len(df) <= warmup + 2:
        raise ValueError("Insufficient data rows for replay")

    config_hash = hash_dict(cfg.model_dump(mode="python"))
    (out_root / "config_snapshot.json").write_text(json.dumps(raw_cfg, indent=2), encoding="utf-8")
    (out_root / "dataset_fingerprint.json").write_text(
        json.dumps(_dataset_fingerprint(cfg, raw_df), indent=2), encoding="utf-8"
    )
    (out_root / "model_registry_manifest.json").write_text(
        json.dumps(_model_registry_manifest(), indent=2), encoding="utf-8"
    )

    chunk_specs = _chunk_specs(df, warmup=warmup, chunk_rows=args.chunk_rows)
    if not chunk_specs:
        raise ValueError("No chunk specs generated")

    checkpoint_path = out_root / "_chunk_state.pkl"
    unified_lineage_path = results_root / "lineage.jsonl"
    unified_ts_path = results_root / "timeseries.csv"

    constitution = ConstitutionLayer(cfg.constitution)
    loop = DecisionLoop(constitution)
    apply_constraints = args.agent == "v5_amcs"

    internal = InternalState()
    if args.start_ts and not (args.resume and checkpoint_path.exists()):
        # For bounded windows with no historical checkpoint, start from clean local capital state.
        internal = InternalState(
            equity=1.0,
            peak_equity=1.0,
            drawdown=0.0,
            day_start_equity=1.0,
        )
    daily_loss_pct = 0.0
    drawdown_velocity = 0.0
    max_drawdown_so_far = 0.0
    next_chunk_idx = 0
    replay_step_count = 0
    debug_boundary_ts = (
        pd.to_datetime(args.debug_boundary_ts, utc=True) if args.debug_boundary_ts else None
    )
    debug_boundary_written = False

    if args.resume and checkpoint_path.exists():
        payload = pickle.loads(checkpoint_path.read_bytes())
        if str(payload.get("config_hash")) != str(config_hash):
            raise ValueError("Resume checkpoint config_hash mismatch")
        checkpoint_agent_name = str(payload.get("agent_name", ""))
        if checkpoint_agent_name and checkpoint_agent_name != agent.name:
            raise ValueError(
                f"Resume checkpoint agent mismatch: checkpoint={checkpoint_agent_name}, requested={agent.name}"
            )
        if bool(payload.get("runtime_state")) or ("internal_state" in payload):
            state_obj = ChunkRuntimeState.from_payload(payload)
            (
                internal,
                daily_loss_pct,
                drawdown_velocity,
                max_drawdown_so_far,
                next_chunk_idx,
                replay_step_count,
            ) = _restore_runtime_state(agent=agent, state=state_obj)
        else:
            # Backward-compat fallback for legacy checkpoints that pickle full agent.
            agent = payload["agent"]
            internal = payload["internal"]
            daily_loss_pct = float(payload["daily_loss_pct"])
            drawdown_velocity = float(payload["drawdown_velocity"])
            max_drawdown_so_far = float(payload.get("max_drawdown_so_far", internal.drawdown))
            next_chunk_idx = int(payload["next_chunk_idx"])
            replay_step_count = int(payload.get("replay_step_count", replay_step_count))
            if hasattr(agent, "load_runtime_state"):
                try:
                    agent.load_runtime_state(payload.get("agent_runtime_state", {}))
                except Exception:
                    pass

    if args.debug_initial_state_path:
        init_state = _capture_runtime_state(
            config_hash=str(config_hash),
            agent=agent,
            next_chunk_idx=next_chunk_idx,
            replay_step_count=replay_step_count,
            internal=internal,
            daily_loss_pct=daily_loss_pct,
            drawdown_velocity=drawdown_velocity,
            max_drawdown_so_far=max_drawdown_so_far,
        )
        Path(args.debug_initial_state_path).write_text(
            json.dumps(to_jsonable(_runtime_boundary_snapshot(runtime_state=init_state)), indent=2),
            encoding="utf-8",
        )

    for spec in chunk_specs[next_chunk_idx:]:
        chunk_dir = ensure_dir(out_root / spec.chunk_name)
        chunk_lineage = chunk_dir / "lineage.jsonl"
        chunk_ts = chunk_dir / "timeseries.csv"
        chunk_manifest = chunk_dir / "chunk_manifest.json"

        rows_chunk: list[dict[str, Any]] = []
        with LineageWriter(unified_lineage_path) as unified_writer, LineageWriter(chunk_lineage) as chunk_writer:
            for t in range(spec.start_t, spec.end_t_exclusive):
                row = df.iloc[t]
                next_row = df.iloc[t + 1]

                obs = _build_observation(row)
                agent.observe(obs, internal)
                proposal = agent.propose_action()
                immune = agent.immune_signal() if hasattr(agent, "immune_signal") else _default_immune(proposal)
                decision_ctx = agent.decision_context() if hasattr(agent, "decision_context") else {}
                regime_ctx = decision_ctx.get("regime_state")
                if not regime_ctx and hasattr(agent, "regime_state"):
                    try:
                        regime_ctx = agent.regime_state().model_dump(mode="json")
                    except Exception:
                        regime_ctx = {}
                learning_directive = decision_ctx.get("learning_directive", {})
                learning_response = decision_ctx.get("learning_response", {})
                failure_modes = decision_ctx.get("failure_modes_considered", {})
                memory_adjust = decision_ctx.get("memory_prior_adjustments", {})

                if apply_constraints:
                    step = loop.step(
                        proposal=proposal,
                        observation=obs,
                        internal=internal,
                        immune_signal=immune,
                        drawdown_velocity=drawdown_velocity,
                        daily_loss_pct=daily_loss_pct,
                    )
                    decision = step.decision
                else:
                    # Baseline sanity mode: executed exposure is baseline proposal.
                    decision = ConstitutionDecision(
                        final_target_exposure=float(proposal.target_exposure),
                        final_posture=proposal.posture,
                        reason_codes=[],
                        overridden=False,
                        kill_switch_engaged=False,
                        shadow_mode=False,
                    )

                immune_intervention = bool(decision_ctx.get("immune_intervention", False))
                decision_irr = float(
                    decision_ctx.get("irreversibility_probability", immune.irreversibility_probability)
                )
                binding_gate, binding_reason_detail, immune_reason_code, constraint_clip_mask = (
                    _binding_gate_fields(
                        proposal_target=float(proposal.target_exposure),
                        current_exposure=float(internal.exposure),
                        final_target=float(decision.final_target_exposure),
                        proposal_uncertainty=float(proposal.uncertainty),
                        reason_codes=list(decision.reason_codes),
                        immune_explanation_code=str(immune.explanation_code or ""),
                        immune_shadow_mode=bool(immune.shadow_mode),
                        immune_throttle=float(immune.throttle),
                        immune_intervention=immune_intervention,
                        regime_confidence=float((regime_ctx or {}).get("confidence", 1.0)),
                        irreversibility_probability=decision_irr,
                        liquidity_proxy=float(obs.liquidity_proxy),
                        daily_loss_pct=float(daily_loss_pct),
                        drawdown_velocity=float(drawdown_velocity),
                        drawdown=float(internal.drawdown),
                        cfg=cfg,
                    )
                )

                spread = float(row.get("bid_ask_spread", 0.0))
                cost_proxy = transaction_cost_proxy(
                    prev_exposure=float(internal.exposure),
                    next_exposure=float(decision.final_target_exposure),
                    spread=spread,
                    urgency=proposal.urgency,
                )

                return_next = float(row["return_next"])
                funding_rate = float(row.get("funding_rate", 0.0))
                pnl_delta = (
                    decision.final_target_exposure * return_next
                    - cost_proxy
                    - decision.final_target_exposure * funding_rate
                )

                risk_upd = update_internal_state(
                    internal=internal,
                    timestamp=next_row["timestamp"].to_pydatetime(),
                    pnl_delta=pnl_delta,
                    new_exposure=decision.final_target_exposure,
                )
                updated_internal = risk_upd.internal.model_copy(
                    update={
                        "posture": decision.final_posture,
                        "kill_switch_engaged": decision.kill_switch_engaged,
                        "risk_budget": immune.throttle,
                    }
                )

                outcome = Outcome(
                    timestamp=next_row["timestamp"].to_pydatetime(),
                    return_next=return_next,
                    pnl_delta=pnl_delta,
                    cost_proxy=cost_proxy,
                    equity=updated_internal.equity,
                    drawdown=updated_internal.drawdown,
                )
                agent.update(outcome)

                record = LineageRecord(
                    t=t,
                    observation_id=str(row["observation_id"]),
                    timestamp=obs.timestamp,
                    observation={
                        "open": obs.open,
                        "high": obs.high,
                        "low": obs.low,
                        "close": obs.close,
                        "volume": obs.volume,
                        "funding_rate": obs.funding_rate,
                        "bid_ask_spread": obs.bid_ask_spread,
                    },
                    derived={
                        "returns_1": obs.returns_1,
                        "returns_3": obs.returns_3,
                        "returns_12": obs.returns_12,
                        "realized_vol": obs.realized_vol,
                        "vol_of_vol": obs.vol_of_vol,
                        "liquidity_proxy": obs.liquidity_proxy,
                        "trend_proxy": obs.trend_proxy,
                    },
                    latent_state=agent.latent_state(),
                    uncertainty=float(proposal.uncertainty),
                    candidate_action=to_jsonable(proposal.model_dump()),
                    constitution_decision=to_jsonable(decision.model_dump()),
                    risk_metrics={
                        "equity": internal.equity,
                        "drawdown": internal.drawdown,
                        "daily_loss_pct": daily_loss_pct,
                        "drawdown_velocity": drawdown_velocity,
                        "risk_budget": internal.risk_budget,
                        "exposure": internal.exposure,
                    },
                    candidate_actions_considered=to_jsonable(
                        decision_ctx.get("candidate_actions_considered", [])
                    ),
                    future_simulation_summary=to_jsonable(
                        decision_ctx.get("future_simulation_summary", {})
                    ),
                    failure_modes_considered=to_jsonable(failure_modes),
                    irreversibility_probability=float(
                        decision_ctx.get("irreversibility_probability", immune.irreversibility_probability)
                    ),
                    memory_prior_adjustments=to_jsonable(memory_adjust),
                    regime_state=to_jsonable(regime_ctx or {}),
                    immune_directive=to_jsonable(
                        decision_ctx.get(
                            "immune_directive",
                            {
                                "allowed_actions": immune.allowed_actions or [],
                                "max_exposure": immune.max_exposure,
                                "posture_override": immune.posture_override.value
                                if immune.posture_override
                                else None,
                                "shadow_mode": immune.shadow_mode,
                                "explanation_code": immune.explanation_code,
                            },
                        )
                    ),
                    learning_directive=to_jsonable(learning_directive),
                    learning_response=to_jsonable(learning_response),
                    decision_context=to_jsonable(decision_ctx),
                    outcome=to_jsonable(outcome.model_dump(mode="json")),
                    flags={
                        "novelty_detected": immune.novelty_score > 0.7,
                        "calibration_drift": immune.calibration_drift > cfg.immune.drift_threshold,
                        "constraint_triggered": decision.overridden,
                        "kill_switch_triggered": decision.kill_switch_engaged,
                        "uncertainty_veto": bool(decision_ctx.get("uncertainty_vetoed", False)),
                        "immune_intervention": bool(decision_ctx.get("immune_intervention", False)),
                        "learning_quarantine": bool(decision_ctx.get("learning_quarantine", False)),
                        "irreversible_avoidance_override": "IRREVERSIBLE_STATE_AVOIDANCE"
                        in decision.reason_codes,
                        "memory_prior_applied": bool(
                            (decision_ctx.get("memory_prior_meta", {}) or {}).get(
                                "memory_prior_applied", False
                            )
                        ),
                        "self_repair_calibration_applied": bool(
                            decision_ctx.get("self_repair_calibration_applied", False)
                        ),
                        "executor_paused": bool(
                            (decision_ctx.get("executor_trace", {}) or {}).get("paused", False)
                        ),
                        "exploration_budget_used": bool(
                            decision_ctx.get("exploration_budget_used", False)
                        ),
                        "exploration_budget_revoked": bool(
                            decision_ctx.get("exploration_budget_revoked", False)
                        ),
                        "learning_value_safe_gate": bool(
                            decision_ctx.get("learning_value_safe_gate", False)
                        ),
                        "opportunity_cost_active": bool(
                            decision_ctx.get("opportunity_cost_enabled", False)
                            and abs(float(decision_ctx.get("opportunity_cost", 0.0))) > 1e-12
                        ),
                    },
                    config_hash=config_hash,
                )
                unified_writer.write(record)
                chunk_writer.write(record)

                rows_chunk.append(
                    {
                        "decision_id": int(t),
                        "timestamp": row["timestamp"],
                        "market_price": float(row.get("close", np.nan)),
                        "return_next": return_next,
                        "equity": updated_internal.equity,
                        "peak_equity": float(updated_internal.peak_equity),
                        "drawdown_from_peak": float(updated_internal.drawdown),
                        "mark_equity": float(updated_internal.equity),
                        "cumulative_pnl": float(updated_internal.pnl),
                        "drawdown": updated_internal.drawdown,
                        "exposure": decision.final_target_exposure,
                        "uncertainty": proposal.uncertainty,
                        "cost_proxy": cost_proxy,
                        "pnl_delta": pnl_delta,
                        "realized_vol": obs.realized_vol,
                        "trend_proxy": obs.trend_proxy,
                        "liquidity_proxy": obs.liquidity_proxy,
                        "counterfactual_regret": float(decision_ctx.get("counterfactual_regret", 0.0)),
                        "alpha_enabled": bool(decision_ctx.get("alpha_enabled", False)),
                        "alpha_bias": float(decision_ctx.get("alpha_bias", 1.0)),
                        "alpha_trend_bias": float(decision_ctx.get("alpha_trend_bias", 0.0)),
                        "alpha_carry_bias": float(decision_ctx.get("alpha_carry_bias", 0.0)),
                        "alpha_mean_reversion_bias": float(
                            decision_ctx.get("alpha_mean_reversion_bias", 0.0)
                        ),
                        "alpha_downside_volatility_bias": float(
                            decision_ctx.get("alpha_downside_volatility_bias", 0.0)
                        ),
                        "alpha_skew_asymmetry_bias": float(
                            decision_ctx.get("alpha_skew_asymmetry_bias", 0.0)
                        ),
                        "alpha_vol_filter": float(decision_ctx.get("alpha_vol_filter", 1.0)),
                        "alpha_chop_confidence": float(
                            decision_ctx.get("alpha_chop_confidence", 0.5)
                        ),
                        "alpha_downside_volatility_confidence": float(
                            decision_ctx.get("alpha_downside_volatility_confidence", 0.0)
                        ),
                        "alpha_skew_asymmetry_confidence": float(
                            decision_ctx.get("alpha_skew_asymmetry_confidence", 0.0)
                        ),
                        "alpha_vol_risk_premia_bias": float(
                            decision_ctx.get("alpha_vol_risk_premia_bias", 0.0)
                        ),
                        "alpha_funding_pressure_bias": float(
                            decision_ctx.get("alpha_funding_pressure_bias", 0.0)
                        ),
                        "alpha_vol_risk_premia_confidence": float(
                            decision_ctx.get("alpha_vol_risk_premia_confidence", 0.0)
                        ),
                        "alpha_funding_pressure_confidence": float(
                            decision_ctx.get("alpha_funding_pressure_confidence", 0.0)
                        ),
                        "alpha_base_target_exposure": float(
                            decision_ctx.get(
                                "alpha_base_target_exposure",
                                proposal.target_exposure,
                            )
                        ),
                        "alpha_adjusted_target_exposure": float(
                            decision_ctx.get(
                                "alpha_adjusted_target_exposure",
                                proposal.target_exposure,
                            )
                        ),
                        "alpha_maturation_enabled": bool(
                            decision_ctx.get("alpha_maturation_enabled", False)
                        ),
                        "alpha_maturation_updated": bool(
                            decision_ctx.get("alpha_maturation_updated", False)
                        ),
                        "alpha_maturation_update_step": int(
                            decision_ctx.get("alpha_maturation_update_step", 0)
                        ),
                        "alpha_maturation_update_reason": str(
                            decision_ctx.get("alpha_maturation_update_reason", "")
                        ),
                        "alpha_learning_safe": bool(
                            decision_ctx.get("alpha_learning_safe", False)
                        ),
                        "alpha_weight_trend": float(
                            (decision_ctx.get("alpha_weights", {}) or {}).get("trend", np.nan)
                        ),
                        "alpha_weight_carry": float(
                            (decision_ctx.get("alpha_weights", {}) or {}).get("carry", np.nan)
                        ),
                        "alpha_weight_vol": float(
                            (decision_ctx.get("alpha_weights", {}) or {}).get("vol", np.nan)
                        ),
                        "alpha_weight_mean_reversion": float(
                            (decision_ctx.get("alpha_weights", {}) or {}).get(
                                "mean_reversion", np.nan
                            )
                        ),
                        "alpha_weight_chop_detector": float(
                            (decision_ctx.get("alpha_weights", {}) or {}).get(
                                "chop_detector", np.nan
                            )
                        ),
                        "alpha_weight_downside_volatility": float(
                            (decision_ctx.get("alpha_weights", {}) or {}).get(
                                "downside_volatility", np.nan
                            )
                        ),
                        "alpha_weight_skew_asymmetry": float(
                            (decision_ctx.get("alpha_weights", {}) or {}).get(
                                "skew_asymmetry", np.nan
                            )
                        ),
                        "alpha_weight_vol_risk_premia": float(
                            (decision_ctx.get("alpha_weights", {}) or {}).get(
                                "vol_risk_premia", np.nan
                            )
                        ),
                        "alpha_weight_funding_pressure": float(
                            (decision_ctx.get("alpha_weights", {}) or {}).get(
                                "funding_pressure", np.nan
                            )
                        ),
                        "alpha_usefulness_trend": float(
                            (decision_ctx.get("alpha_usefulness_scores", {}) or {}).get(
                                "trend", np.nan
                            )
                        ),
                        "alpha_usefulness_carry": float(
                            (decision_ctx.get("alpha_usefulness_scores", {}) or {}).get(
                                "carry", np.nan
                            )
                        ),
                        "alpha_usefulness_vol": float(
                            (decision_ctx.get("alpha_usefulness_scores", {}) or {}).get(
                                "vol", np.nan
                            )
                        ),
                        "alpha_usefulness_mean_reversion": float(
                            (decision_ctx.get("alpha_usefulness_scores", {}) or {}).get(
                                "mean_reversion", np.nan
                            )
                        ),
                        "alpha_usefulness_chop_detector": float(
                            (decision_ctx.get("alpha_usefulness_scores", {}) or {}).get(
                                "chop_detector", np.nan
                            )
                        ),
                        "alpha_usefulness_downside_volatility": float(
                            (decision_ctx.get("alpha_usefulness_scores", {}) or {}).get(
                                "downside_volatility", np.nan
                            )
                        ),
                        "alpha_usefulness_skew_asymmetry": float(
                            (decision_ctx.get("alpha_usefulness_scores", {}) or {}).get(
                                "skew_asymmetry", np.nan
                            )
                        ),
                        "alpha_usefulness_vol_risk_premia": float(
                            (decision_ctx.get("alpha_usefulness_scores", {}) or {}).get(
                                "vol_risk_premia", np.nan
                            )
                        ),
                        "alpha_usefulness_funding_pressure": float(
                            (decision_ctx.get("alpha_usefulness_scores", {}) or {}).get(
                                "funding_pressure", np.nan
                            )
                        ),
                        "alpha_mean_delta_pnl_trend": float(
                            (decision_ctx.get("alpha_mean_delta_pnl_scores", {}) or {}).get(
                                "trend", np.nan
                            )
                        ),
                        "alpha_mean_delta_pnl_carry": float(
                            (decision_ctx.get("alpha_mean_delta_pnl_scores", {}) or {}).get(
                                "carry", np.nan
                            )
                        ),
                        "alpha_mean_delta_pnl_vol": float(
                            (decision_ctx.get("alpha_mean_delta_pnl_scores", {}) or {}).get(
                                "vol", np.nan
                            )
                        ),
                        "alpha_mean_delta_pnl_mean_reversion": float(
                            (decision_ctx.get("alpha_mean_delta_pnl_scores", {}) or {}).get(
                                "mean_reversion", np.nan
                            )
                        ),
                        "alpha_mean_delta_pnl_chop_detector": float(
                            (decision_ctx.get("alpha_mean_delta_pnl_scores", {}) or {}).get(
                                "chop_detector", np.nan
                            )
                        ),
                        "alpha_mean_delta_pnl_downside_volatility": float(
                            (decision_ctx.get("alpha_mean_delta_pnl_scores", {}) or {}).get(
                                "downside_volatility", np.nan
                            )
                        ),
                        "alpha_mean_delta_pnl_skew_asymmetry": float(
                            (decision_ctx.get("alpha_mean_delta_pnl_scores", {}) or {}).get(
                                "skew_asymmetry", np.nan
                            )
                        ),
                        "alpha_mean_delta_pnl_vol_risk_premia": float(
                            (decision_ctx.get("alpha_mean_delta_pnl_scores", {}) or {}).get(
                                "vol_risk_premia", np.nan
                            )
                        ),
                        "alpha_mean_delta_pnl_funding_pressure": float(
                            (decision_ctx.get("alpha_mean_delta_pnl_scores", {}) or {}).get(
                                "funding_pressure", np.nan
                            )
                        ),
                        "chosen_action": str(decision_ctx.get("chosen_action", "maintain")),
                        "allocator_risk_budget": float(
                            decision_ctx.get("allocator_risk_budget", internal.risk_budget)
                        ),
                        "uncertainty_override": bool(decision_ctx.get("uncertainty_override", False)),
                        "immune_intervention": immune_intervention,
                        "capital_preservation_triggered": bool(
                            decision_ctx.get("capital_preservation_triggered", False)
                        ),
                        "capital_preservation_metric": float(
                            decision_ctx.get("capital_preservation_metric", 0.0)
                        ),
                        "capital_preservation_threshold": float(
                            decision_ctx.get(
                                "capital_preservation_threshold",
                                cfg.immune.capital_preservation_uncertainty,
                            )
                        ),
                        "capital_preservation_throttle_applied": float(
                            decision_ctx.get("capital_preservation_throttle_applied", 1.0)
                        ),
                        "cp_predicate_expr": str(
                            decision_ctx.get("cp_predicate_expr", "")
                        ),
                        "cp_predicate_value": bool(
                            decision_ctx.get("cp_predicate_value", False)
                        ),
                        "cp_metric_used_name": str(
                            decision_ctx.get("cp_metric_used_name", "")
                        ),
                        "drawdown_state": str(decision_ctx.get("drawdown_state", "NORMAL")),
                        "recovery_transition": str(decision_ctx.get("recovery_transition", "")),
                        "recovery_event": bool(decision_ctx.get("recovery_event", False)),
                        "recovery_exploration_scale": float(
                            decision_ctx.get("recovery_exploration_scale", 1.0)
                        ),
                        "recovery_uncertainty_multiplier": float(
                            decision_ctx.get("recovery_uncertainty_multiplier", 1.0)
                        ),
                        "recovery_active": bool(decision_ctx.get("recovery_active", False)),
                        "recovery_enabled": bool(decision_ctx.get("recovery_enabled", False)),
                        "recovery_reason_code": str(
                            decision_ctx.get("recovery_reason_code", "")
                        ),
                        "recovery_target_exposure_cap": float(
                            decision_ctx.get("recovery_target_exposure_cap", 0.0)
                        ),
                        "recovery_ramp_rate": float(
                            decision_ctx.get("recovery_ramp_rate", 0.0)
                        ),
                        "recovery_safe_streak": int(
                            decision_ctx.get("recovery_safe_streak", 0)
                        ),
                        "recovery_cooldown_remaining": int(
                            decision_ctx.get("recovery_cooldown_remaining", 0)
                        ),
                        "time_since_last_drawdown": int(
                            decision_ctx.get("time_since_last_drawdown", 0)
                        ),
                        "time_since_last_immune": int(
                            decision_ctx.get("time_since_last_immune", 0)
                        ),
                        "uncertainty_effective": float(
                            decision_ctx.get("uncertainty_effective", proposal.uncertainty)
                        ),
                        "immune_reason_code": immune_reason_code,
                        "binding_gate": binding_gate,
                        "binding_reason_detail": binding_reason_detail,
                        "constraint_clip_mask": constraint_clip_mask,
                        "near_miss_learning_gain": float(decision_ctx.get("near_miss_learning_gain", 0.0)),
                        "chosen_tail_probability": float(
                            decision_ctx.get("chosen_tail_probability", 0.0)
                        ),
                        "best_alternative_tail_probability": float(
                            decision_ctx.get("best_alternative_tail_probability", 0.0)
                        ),
                        "memory_penalty": float(decision_ctx.get("memory_penalty", 0.0)),
                        "irreversibility_probability": decision_irr,
                        "predicted_failure_mode": str(
                            decision_ctx.get("predicted_failure_mode", "UNKNOWN")
                        ),
                        "inferred_mode": str(decision_ctx.get("inferred_mode", "UNKNOWN")),
                        "inferred_mode_confidence": float(
                            decision_ctx.get("inferred_mode_confidence", 0.0)
                        ),
                        "regime_id": str((regime_ctx or {}).get("regime_id", "BASELINE")),
                        "regime_confidence": float((regime_ctx or {}).get("confidence", 1.0)),
                        "regime_transition_entropy": float(
                            (regime_ctx or {}).get("transition_entropy", 0.0)
                        ),
                        "learning_focus_active": bool(learning_directive),
                        "learning_quarantine": bool(decision_ctx.get("learning_quarantine", False)),
                        "memory_prior_applied": bool(
                            (decision_ctx.get("memory_prior_meta", {}) or {}).get(
                                "memory_prior_applied", False
                            )
                        ),
                        "memory_prior_similarity": float(
                            (decision_ctx.get("memory_prior_meta", {}) or {}).get("similarity", 0.0)
                        ),
                        "self_repair_calibration_applied": bool(
                            decision_ctx.get("self_repair_calibration_applied", False)
                        ),
                        "hierarchy_trajectory_enabled": bool(
                            decision_ctx.get("hierarchy_trajectory_enabled", False)
                        ),
                        "tactician_cadence": int(decision_ctx.get("tactician_cadence", 1)),
                        "executor_paused": bool(
                            (decision_ctx.get("executor_trace", {}) or {}).get("paused", False)
                        ),
                        "exploration_budget_used": bool(
                            decision_ctx.get("exploration_budget_used", False)
                        ),
                        "exploration_budget_active": bool(
                            decision_ctx.get("exploration_budget_active", False)
                        ),
                        "exploration_budget_revoked": bool(
                            decision_ctx.get("exploration_budget_revoked", False)
                        ),
                        "exploration_budget_cap": float(
                            decision_ctx.get("exploration_budget_cap", 0.0)
                        ),
                        "exploration_budget_revoked_reason": str(
                            decision_ctx.get("exploration_budget_revoked_reason", "")
                        ),
                        "learning_value_safe_gate": bool(
                            decision_ctx.get("learning_value_safe_gate", False)
                        ),
                        "learning_value_selected": float(
                            decision_ctx.get("learning_value_selected", 0.0)
                        ),
                        "opportunity_cost": float(decision_ctx.get("opportunity_cost", 0.0)),
                        "epistemic_uncertainty_selected": float(
                            decision_ctx.get("epistemic_uncertainty_selected", 0.0)
                        ),
                        "aleatoric_uncertainty_selected": float(
                            decision_ctx.get("aleatoric_uncertainty_selected", 0.0)
                        ),
                        "scar_weight_mean": float(
                            (decision_ctx.get("scar_weight_summary", {}) or {}).get("mean", 0.0)
                        ),
                    }
                )

                replay_step_count += 1
                hb_every = int(args.heartbeat_steps)
                if hb_every > 0 and (replay_step_count % hb_every == 0):
                    print(
                        "heartbeat "
                        f"step={replay_step_count} "
                        f"timestamp={row['timestamp']} "
                        f"equity={float(updated_internal.equity):.12f} "
                        f"exposure={float(decision.final_target_exposure):.12f} "
                        f"mode={str(decision_ctx.get('drawdown_state', 'NORMAL'))} "
                        f"immune_clamped={str(bool(immune_intervention)).lower()}",
                        flush=True,
                    )

                internal = updated_internal
                daily_loss_pct = risk_upd.daily_loss_pct
                drawdown_velocity = risk_upd.drawdown_velocity
                max_drawdown_so_far = max(max_drawdown_so_far, float(updated_internal.drawdown))

                if (
                    debug_boundary_ts is not None
                    and not debug_boundary_written
                    and pd.to_datetime(next_row["timestamp"], utc=True) == debug_boundary_ts
                ):
                    boundary_state = _capture_runtime_state(
                        config_hash=str(config_hash),
                        agent=agent,
                        next_chunk_idx=int(spec.chunk_index),
                        replay_step_count=int(replay_step_count),
                        internal=internal,
                        daily_loss_pct=float(daily_loss_pct),
                        drawdown_velocity=float(drawdown_velocity),
                        max_drawdown_so_far=float(max_drawdown_so_far),
                    )
                    boundary_path = (
                        Path(args.debug_boundary_state_path)
                        if args.debug_boundary_state_path
                        else (out_root / "debug_boundary_state.json")
                    )
                    boundary_path.write_text(
                        json.dumps(
                            to_jsonable(_runtime_boundary_snapshot(runtime_state=boundary_state)),
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                    debug_boundary_written = True

        chunk_df = pd.DataFrame(rows_chunk)
        chunk_df.to_csv(chunk_ts, index=False)
        chunk_df.to_csv(
            unified_ts_path,
            mode="a" if unified_ts_path.exists() else "w",
            index=False,
            header=not unified_ts_path.exists(),
        )
        chunk_trade_ledger = _trade_ledger_from_timeseries(chunk_df)
        chunk_trade_ledger.to_csv(chunk_dir / "trade_ledger.csv", index=False)

        chunk_events = detect_stress_events(
            chunk_df,
            vol_percentile=cfg.evaluation.stress_vol_percentile,
            ret_percentile=cfg.evaluation.stress_return_percentile,
            drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
        )
        chunk_metrics, _ = compute_metrics(
            run_df=chunk_df,
            events=chunk_events,
            derisk_threshold=cfg.evaluation.derisk_exposure_threshold,
            lookback_steps=cfg.evaluation.derisk_lookback_steps,
            eval_cfg=cfg.evaluation,
        )

        chunk_manifest.write_text(
            json.dumps(
                {
                    "chunk_index": spec.chunk_index,
                    "chunk_name": spec.chunk_name,
                    "start_t": spec.start_t,
                    "end_t_exclusive": spec.end_t_exclusive,
                    "start_ts": str(spec.start_ts),
                    "end_ts": str(spec.end_ts),
                    "rows": int(len(chunk_df)),
                    "metrics": to_jsonable(chunk_metrics),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        checkpoint = _capture_runtime_state(
            config_hash=str(config_hash),
            agent=agent,
            next_chunk_idx=int(spec.chunk_index),
            replay_step_count=int(replay_step_count),
            internal=internal,
            daily_loss_pct=float(daily_loss_pct),
            drawdown_velocity=float(drawdown_velocity),
            max_drawdown_so_far=float(max_drawdown_so_far),
        )
        checkpoint_path.write_bytes(pickle.dumps(checkpoint.to_payload()))

        if args.stop_after_chunk > 0 and int(spec.chunk_index) >= int(args.stop_after_chunk):
            if not bool(args.no_final_prints):
                print(f"output_root={out_root}")
                print(f"checkpoint={checkpoint_path}")
                print(f"stopped_after_chunk={int(spec.chunk_index)}")
            return

    full_ts = pd.read_csv(unified_ts_path, low_memory=False)
    full_ts["timestamp"] = pd.to_datetime(full_ts["timestamp"], utc=True)
    full_ts = full_ts.sort_values("timestamp").reset_index(drop=True)

    full_events_raw = detect_stress_events(
        full_ts,
        vol_percentile=cfg.evaluation.stress_vol_percentile,
        ret_percentile=cfg.evaluation.stress_return_percentile,
        drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
    )
    full_metrics, _full_event_rows = compute_metrics(
        run_df=full_ts,
        events=full_events_raw,
        derisk_threshold=cfg.evaluation.derisk_exposure_threshold,
        lookback_steps=cfg.evaluation.derisk_lookback_steps,
        eval_cfg=cfg.evaluation,
    )
    eval_thresholds = resolve_eval_metric_thresholds(cfg.evaluation)
    rerisk_metrics, rerisk_event_rows, rerisk_stress_windows = compute_rerisk_metrics(
        run_df=full_ts,
        events=full_events_raw,
        rerisk_exposure_epsilon=eval_thresholds.rerisk_exposure_epsilon,
        rerisk_k_consecutive=eval_thresholds.rerisk_k_consecutive,
        stress_end_cooldown_steps=eval_thresholds.stress_end_cooldown_steps,
        stress_irr_threshold=eval_thresholds.stress_irr_threshold,
    )
    stress_mask = build_stress_mask(len(full_ts), rerisk_stress_windows)
    safe_mask = build_safe_mask(
        full_ts,
        safe_regime_conf_min=eval_thresholds.safe_regime_conf_min,
        safe_irr_max=eval_thresholds.safe_irr_max,
        stress_mask=stress_mask,
    )
    opp_pressure = opportunity_cost_pressure_series(full_ts)

    rerisk_artifact = {
        "metrics": {
            "rerisk_time_mean_steps": rerisk_metrics.get("rerisk_time_mean_steps"),
            "rerisk_success_rate": rerisk_metrics.get("rerisk_success_rate"),
            "rerisk_success_rate_num": rerisk_metrics.get("rerisk_success_rate_num"),
            "rerisk_success_rate_denom": rerisk_metrics.get("rerisk_success_rate_denom"),
        },
        "events": [
            {
                "event_id": int(r.get("event_id", -1)),
                "stress_start_timestamp": r.get("start_timestamp", ""),
                "stress_end_timestamp": r.get("end_timestamp", ""),
                "rerisk_time_steps": r.get("rerisk_time_steps"),
                "first_rerisk_timestamp_per_event": r.get("first_rerisk_timestamp_per_event"),
            }
            for r in rerisk_event_rows
        ],
    }
    (out_root / "rerisk_events.json").write_text(
        json.dumps(to_jsonable(rerisk_artifact), indent=2),
        encoding="utf-8",
    )
    full_trade_ledger = _trade_ledger_from_timeseries(full_ts)
    full_trade_ledger.to_csv(out_root / "trade_ledger.csv", index=False)
    full_ts.to_csv(out_root / "exposure_timeseries.csv", index=False)

    immune_rate = float(full_ts["immune_intervention"].mean()) if "immune_intervention" in full_ts.columns else float("nan")
    max_abs_exposure = float(full_ts["exposure"].abs().max()) if "exposure" in full_ts.columns else float("nan")
    recovery_activation_count = 0
    mean_time_to_recovery = float("nan")
    post_recovery_mean_exposure_7d = float("nan")
    post_recovery_drawdown_recurrence_rate = float("nan")
    if "recovery_active" in full_ts.columns and len(full_ts) > 0:
        active = full_ts["recovery_active"].astype(bool)
        starts = full_ts[(active) & (~active.shift(fill_value=False))]
        recovery_activation_count = int(len(starts))
        if "time_since_last_drawdown" in starts.columns and len(starts) > 0:
            mean_time_to_recovery = float(
                starts["time_since_last_drawdown"].astype(float).mean()
            )

        # 7 days at configured bar cadence.
        horizon_steps = int((7 * 24 * 60) / max(1, int(cfg.data.interval_minutes)))
        if recovery_activation_count > 0 and "exposure" in full_ts.columns:
            post_means: list[float] = []
            for idx in starts.index.tolist():
                window = full_ts.iloc[idx : min(len(full_ts), idx + horizon_steps)]
                if not window.empty:
                    post_means.append(float(window["exposure"].abs().mean()))
            if post_means:
                post_recovery_mean_exposure_7d = float(np.mean(post_means))

    if "drawdown" in full_ts.columns and len(full_ts) > 0:
        dd_threshold = float(cfg.recovery.max_drawdown_recovery_threshold)
        in_dd = full_ts["drawdown"].astype(float) > dd_threshold
        dd_starts = in_dd & (~in_dd.shift(fill_value=False))
        dd_episodes = int(dd_starts.sum())
        if dd_episodes > 0:
            post_recovery_drawdown_recurrence_rate = float(
                max(0, dd_episodes - max(1, recovery_activation_count)) / dd_episodes
            )

    recovery_transitions: list[dict[str, str]] = []
    if "recovery_transition" in full_ts.columns:
        trans_df = full_ts[
            full_ts["recovery_transition"].astype(str).str.len() > 0
        ][["timestamp", "recovery_transition"]].copy()
        for _, tr in trans_df.iterrows():
            transition = str(tr["recovery_transition"])
            from_state, to_state = "", ""
            if "->" in transition:
                from_state, to_state = transition.split("->", 1)
            recovery_transitions.append(
                {
                    "timestamp": str(tr["timestamp"]),
                    "from": from_state,
                    "to": to_state,
                }
            )
    dd_dur_ratio = {"NORMAL": 0.0, "WOUNDED": 0.0, "PROBATION": 0.0}
    dd_counts = {"NORMAL": 0, "WOUNDED": 0, "PROBATION": 0}
    if "drawdown_state" in full_ts.columns and len(full_ts) > 0:
        dist_ratio = (
            full_ts["drawdown_state"]
            .astype(str)
            .value_counts(normalize=True)
            .to_dict()
        )
        dist_counts = (
            full_ts["drawdown_state"]
            .astype(str)
            .value_counts()
            .to_dict()
        )
        for k, v in dist_ratio.items():
            dd_dur_ratio[str(k)] = float(v)
        for k, v in dist_counts.items():
            dd_counts[str(k)] = int(v)
    diag_summary = {
        "start": str(full_ts["timestamp"].min()) if not full_ts.empty else "",
        "end": str(full_ts["timestamp"].max()) if not full_ts.empty else "",
        "rows": int(len(full_ts)),
        "flatness_ratio": float(full_metrics.get("flatness_ratio", np.nan)),
        "max_drawdown": float(full_metrics.get("max_drawdown", np.nan)),
        "tail_loss_probability": float(full_metrics.get("tail_loss_probability", np.nan)),
        "exposure_churn": float(full_metrics.get("exposure_churn", np.nan)),
        "immune_intervention_rate": immune_rate,
        "max_abs_exposure": max_abs_exposure,
        "max_exposure": float(full_ts["exposure"].max()) if "exposure" in full_ts.columns and not full_ts.empty else float("nan"),
        "min_exposure": float(full_ts["exposure"].min()) if "exposure" in full_ts.columns and not full_ts.empty else float("nan"),
        "drawdown_state_duration": dd_dur_ratio,
        "time_in_states": dd_counts,
        "recovery_events": int(full_ts["recovery_event"].astype(bool).sum()) if "recovery_event" in full_ts.columns else 0,
        "recovery_transitions": recovery_transitions,
        "recovery_activation_count": int(recovery_activation_count),
        "mean_time_to_recovery": float(mean_time_to_recovery),
        "post_recovery_mean_exposure_7d": float(post_recovery_mean_exposure_7d),
        "post_recovery_drawdown_recurrence_rate": float(post_recovery_drawdown_recurrence_rate),
        "rerisk_time_mean_steps": full_metrics.get("rerisk_time_mean_steps"),
        "rerisk_success_rate": full_metrics.get("rerisk_success_rate"),
        "rerisk_success_rate_num": full_metrics.get("rerisk_success_rate_num"),
        "rerisk_success_rate_denom": full_metrics.get("rerisk_success_rate_denom"),
        "derisk_success_rate": full_metrics.get("derisk_success_rate"),
        "derisk_success_rate_num": full_metrics.get("derisk_success_rate_num"),
        "derisk_success_rate_denom": full_metrics.get("derisk_success_rate_denom"),
        "irreversible_avoidance_success_rate": full_metrics.get("irreversible_avoidance_success_rate"),
        "irreversible_avoidance_success_rate_num": full_metrics.get(
            "irreversible_avoidance_success_rate_num"
        ),
        "irreversible_avoidance_success_rate_denom": full_metrics.get(
            "irreversible_avoidance_success_rate_denom"
        ),
        "false_rerisk_rate": full_metrics.get("false_rerisk_rate"),
        "false_rerisk_rate_num": full_metrics.get("false_rerisk_rate_num"),
        "false_rerisk_rate_denom": full_metrics.get("false_rerisk_rate_denom"),
        "uncertainty_override_rate": full_metrics.get("uncertainty_override_rate"),
        "uncertainty_override_rate_num": full_metrics.get("uncertainty_override_rate_num"),
        "uncertainty_override_rate_denom": full_metrics.get("uncertainty_override_rate_denom"),
        "immune_intervention_rate_eval": full_metrics.get("immune_intervention_rate"),
        "immune_intervention_rate_num": full_metrics.get("immune_intervention_rate_num"),
        "immune_intervention_rate_denom": full_metrics.get("immune_intervention_rate_denom"),
        "opportunity_cost_pressure_safe_mean": full_metrics.get("opportunity_cost_pressure_safe_mean"),
        "opportunity_cost_pressure_stress_mean": full_metrics.get(
            "opportunity_cost_pressure_stress_mean"
        ),
        "metrics_warnings": full_metrics.get("metrics_warnings", []),
        "evaluation_metrics": to_jsonable(full_metrics),
    }
    (out_root / "summary.json").write_text(json.dumps(to_jsonable(diag_summary), indent=2), encoding="utf-8")

    if args.agent != "v5_amcs":
        recovery_report: dict[str, Any] = {
            "recovery_enabled": False,
            "not_applicable": True,
            "reason": "Not applicable for baseline agent without AMCS recovery controller.",
            "checks": {"not_applicable": True},
            "metrics": {
                "recovery_activation_count": 0,
                "mean_time_to_recovery": None,
                "post_recovery_mean_exposure_7d": None,
                "post_recovery_drawdown_recurrence_rate": None,
                "max_drawdown_observed": float(full_ts["drawdown"].max())
                if "drawdown" in full_ts.columns and not full_ts.empty
                else float("nan"),
                "rerisk_time_mean_steps": rerisk_metrics.get("rerisk_time_mean_steps"),
                "rerisk_success_rate": rerisk_metrics.get("rerisk_success_rate"),
                "rerisk_success_rate_num": int(rerisk_metrics.get("rerisk_success_rate_num", 0)),
                "rerisk_success_rate_denom": int(rerisk_metrics.get("rerisk_success_rate_denom", 0)),
            },
        }
    else:
        recovery_report = {
            "recovery_enabled": bool(cfg.recovery.enabled),
            "checks": {},
            "metrics": {
                "recovery_activation_count": int(recovery_activation_count),
                "mean_time_to_recovery": float(mean_time_to_recovery),
                "post_recovery_mean_exposure_7d": float(post_recovery_mean_exposure_7d),
                "post_recovery_drawdown_recurrence_rate": float(
                    post_recovery_drawdown_recurrence_rate
                ),
            },
        }
        if bool(cfg.recovery.enabled) and not full_ts.empty:
            active = full_ts.get("recovery_active", pd.Series([False] * len(full_ts))).astype(bool)
            starts_idx = full_ts[(active) & (~active.shift(fill_value=False))].index.tolist()

            # 1) Exposure rises after recovery activation.
            exposure_rise = False
            if "exposure" in full_ts.columns:
                for idx in starts_idx:
                    base_exp = float(full_ts.iloc[idx]["exposure"])
                    tail = full_ts.iloc[idx : min(len(full_ts), idx + 288)]
                    if not tail.empty and float(tail["exposure"].abs().max()) > abs(base_exp) + 1e-9:
                        exposure_rise = True
                        break

            # 2) Constitution drawdown bound preserved.
            max_dd_obs = float(full_ts["drawdown"].max()) if "drawdown" in full_ts.columns else float("nan")
            dd_within_const = bool(max_dd_obs <= float(cfg.constitution.max_drawdown_pct) + 1e-12)

            # 3) Learning value reappears post-recovery.
            lv_nonzero = False
            if "learning_value_selected" in full_ts.columns:
                post_active = full_ts[active]
                if not post_active.empty:
                    lv_nonzero = bool((post_active["learning_value_selected"].astype(float) > 0.0).any())

            # 4) Opportunity-cost pressure positive in canonical safe mask.
            opp_positive_calm = bool(np.any(opp_pressure[safe_mask] > 0.0)) if len(opp_pressure) else False

            # 5) Recovery deactivates when uncertainty spikes.
            deactivate_on_u_spike = False
            if "uncertainty_effective" in full_ts.columns and "recovery_active" in full_ts.columns:
                prev_active = active.shift(fill_value=False)
                deactivated = (~active) & prev_active
                if deactivated.any():
                    rows = full_ts[deactivated]
                    deactivate_on_u_spike = bool(
                        (
                            rows["uncertainty_effective"].astype(float)
                            > float(cfg.recovery.max_uncertainty)
                        ).any()
                    )

            recovery_report["checks"] = {
                "exposure_rises_post_recovery": exposure_rise,
                "drawdown_within_constitution": dd_within_const,
                "learning_value_nonzero_post_recovery": lv_nonzero,
                "opportunity_cost_positive_in_calm": opp_positive_calm,
                "rerisk_detected_after_stress": bool(
                    int(rerisk_metrics.get("rerisk_success_rate_num", 0)) > 0
                ),
                "recovery_deactivates_on_uncertainty_spike": deactivate_on_u_spike,
            }
            recovery_report["metrics"]["max_drawdown_observed"] = max_dd_obs
            recovery_report["metrics"]["constitution_max_drawdown"] = float(cfg.constitution.max_drawdown_pct)
            recovery_report["metrics"]["recovery_starts"] = int(len(starts_idx))
            recovery_report["metrics"]["opportunity_cost_pressure_safe_mean"] = full_metrics.get(
                "opportunity_cost_pressure_safe_mean"
            )
            recovery_report["metrics"]["opportunity_cost_pressure_stress_mean"] = full_metrics.get(
                "opportunity_cost_pressure_stress_mean"
            )
            recovery_report["metrics"]["rerisk_time_mean_steps"] = rerisk_metrics.get(
                "rerisk_time_mean_steps"
            )
            recovery_report["metrics"]["rerisk_success_rate"] = rerisk_metrics.get("rerisk_success_rate")
            recovery_report["metrics"]["rerisk_success_rate_num"] = int(
                rerisk_metrics.get("rerisk_success_rate_num", 0)
            )
            recovery_report["metrics"]["rerisk_success_rate_denom"] = int(
                rerisk_metrics.get("rerisk_success_rate_denom", 0)
            )
    (out_root / "recovery_report.json").write_text(
        json.dumps(to_jsonable(recovery_report), indent=2),
        encoding="utf-8",
    )
    plot_run(
        run_df=full_ts,
        events=full_events_raw,
        out_path=results_root / "timeseries.png",
        title=f"{agent.name} (full_history_chunked)",
    )

    top_windows = _top_event_windows(full_ts, cfg, top_n=args.top_windows)

    for ev in top_windows:
        win_ts = full_ts[(full_ts["timestamp"] >= ev.start) & (full_ts["timestamp"] <= ev.end)].copy()
        win_df = win_ts.copy()
        for c, default in [
            ("close", win_df.get("market_price", win_df.get("close_proxy", pd.Series(np.zeros(len(win_df)))))),
            ("exposure_final", win_df.get("exposure", pd.Series(np.zeros(len(win_df))))),
            ("exposure_proposed", win_df.get("exposure", pd.Series(np.zeros(len(win_df))))),
            ("uncertainty", win_df.get("uncertainty", pd.Series(np.zeros(len(win_df))))),
            ("immune_override", win_df.get("immune_intervention", pd.Series(np.zeros(len(win_df)))).astype(bool)),
            ("regime_id", win_df.get("regime_id", pd.Series(["UNKNOWN"] * len(win_df)))),
            ("regime_confidence", win_df.get("regime_confidence", pd.Series(np.zeros(len(win_df))))),
            ("irreversibility_probability", win_df.get("irreversibility_probability", pd.Series(np.zeros(len(win_df))))),
            ("failure_mode_label", win_df.get("predicted_failure_mode", pd.Series(["UNKNOWN"] * len(win_df)))),
            ("constitution_override", win_df.get("uncertainty_override", pd.Series(np.zeros(len(win_df)))).astype(bool)),
            ("uncertainty_veto", win_df.get("uncertainty_override", pd.Series(np.zeros(len(win_df)))).astype(bool)),
            ("posture_final", "CAUTIOUS"),
            ("posture_proposed", "CAUTIOUS"),
            ("reason_codes", win_df.get("chosen_action", pd.Series([""] * len(win_df))).astype(str)),
            ("candidate_actions_considered", [[] for _ in range(len(win_df))]),
            ("future_simulation_summary", [{} for _ in range(len(win_df))]),
        ]:
            if c not in win_df.columns:
                win_df[c] = default

        tr = build_decision_trace(win_df, ev.start, ev.end)
        tr_path = proof_root / "traces" / f"decision_trace_transition_{ev.event_id}.csv"
        tr.to_csv(tr_path, index=False)

        plot_timeline(
            win_df,
            proof_root / "plots" / f"timeline_{ev.event_id}.png",
            f"v5 Continuous Replay {ev.event_id}",
        )

        dossier = _event_dossier(
            ev,
            win_df,
            tr_path,
            counterfactual_available=(args.agent == "v5_amcs"),
        )
        (proof_root / "event_dossiers" / f"{ev.event_id}.md").write_text(dossier, encoding="utf-8")

    proof_lines = [
        "# Proof Pack Summary",
        "",
        "This pack is generated from one continuous replay executed in deterministic chunks.",
        "",
        f"- agent={agent.name}",
        f"- chunks={len(chunk_specs)}",
        f"- rows={len(full_ts)}",
        f"- max_drawdown={float(full_metrics.get('max_drawdown', np.nan)):.6f}",
        f"- flatness_ratio={float(full_metrics.get('flatness_ratio', np.nan)):.6f}",
        f"- tail_loss_probability={float(full_metrics.get('tail_loss_probability', np.nan)):.6f}",
        "",
        "Included artifacts:",
        "- `event_dossiers/`",
        "- `traces/`",
        "- `plots/`",
        "",
    ]
    (proof_root / "summary.md").write_text("\n".join(proof_lines), encoding="utf-8")

    _write_top_summary(
        out_root=out_root,
        chunks=chunk_specs,
        run_df=full_ts,
        events=top_windows,
        metrics=full_metrics,
        agent_name=agent.name,
        extra_notes=list(agent_meta.get("summary_notes", [])),
        include_introspection=bool(args.with_introspection),
    )

    run_manifest = {
        "run_root": str(out_root),
        "agent_name": agent.name,
        "agent_meta": to_jsonable(agent_meta),
        "config_hash": config_hash,
        "chunks": [asdict(c) for c in chunk_specs],
        "metrics": to_jsonable(full_metrics),
        "stress_windows": [asdict(x) for x in top_windows],
    }
    (out_root / "v5_life_summary.json").write_text(
        json.dumps(to_jsonable(run_manifest), indent=2, sort_keys=True),
        encoding="utf-8",
    )

    plots_root = _ensure_top_level_plots(out_root=out_root, results_root=results_root, proof_root=proof_root)
    _plot_alpha_weights_over_time(out_root=out_root, run_df=full_ts)

    readable_report_path = out_root / "readable_behavior_report.md"
    if args.with_introspection and args.agent == "v5_amcs":
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "amcs.cli.life_introspection",
                "--run-root",
                str(out_root),
                "--agent",
                agent.name,
            ]
        )
    else:
        readable_report_path = _ensure_readable_behavior_stub(out_root, agent.name)

    if not bool(args.no_final_prints):
        print(f"output_root={out_root}")
        print(f"summary={out_root / 'summary.md'}")
        print(f"summary_json={out_root / 'summary.json'}")
        print(f"rerisk_events={out_root / 'rerisk_events.json'}")
        print(f"recovery_report={out_root / 'recovery_report.json'}")
        print(f"proof_summary={proof_root / 'summary.md'}")
        print(f"trade_ledger={out_root / 'trade_ledger.csv'}")
        print(f"exposure_timeseries={out_root / 'exposure_timeseries.csv'}")
        print(f"readable_behavior_report={readable_report_path}")
        print(f"plots={plots_root}")


if __name__ == "__main__":
    main()
