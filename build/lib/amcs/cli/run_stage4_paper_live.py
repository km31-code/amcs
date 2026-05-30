"""Stage 4 paper-live daily loop with midday restart and usefulness integrity checks."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import pickle
import random
from typing import Any

import numpy as np
import pandas as pd

from amcs.common.config import AMCSConfig
from amcs.common.types import ConstitutionDecision, InternalState, Outcome
from amcs.common.utils import ensure_dir, hash_dict, set_global_seed, to_jsonable
from amcs.config.load import load_config
from amcs.learning_plane.control.hierarchical.agent import CandidateAMCSAgent
from amcs.learning_plane.evaluation.ablations import _candidate_cfg
from amcs.learning_plane.evaluation.harness import (
    _build_observation,
    _default_immune,
    _derive_features,
    _load_market_df,
)
from amcs.live_plane.constitution.constraints import ConstitutionLayer
from amcs.live_plane.decision.decision_loop import DecisionLoop
from amcs.live_plane.restart_state import ChunkRuntimeState
from amcs.live_plane.risk.exposure import transaction_cost_proxy
from amcs.live_plane.risk.real_time_metrics import update_internal_state
from amcs.cli.run_v5_life_chunks import _capture_runtime_state, _restore_runtime_state


ADVISOR_PREFIX = "alpha_usefulness_"
DEFAULT_START = "2024-09-02 00:00:00+00:00"
DEFAULT_END = "2024-10-31 23:55:00+00:00"


@dataclass
class SegmentResult:
    ts: pd.DataFrame
    checkpoint: ChunkRuntimeState


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Stage 4 paper-live daily loop + midday restart checks")
    p.add_argument("--config", required=True)
    p.add_argument("--output-root", required=True)
    p.add_argument("--agent", default="v5_amcs")
    p.add_argument("--start-ts", default=DEFAULT_START)
    p.add_argument("--end-ts", default=DEFAULT_END)
    p.add_argument("--epsilon", type=float, default=1e-10)
    p.add_argument("--sample-days", type=int, default=5)
    p.add_argument("--sample-seed", type=int, default=123)
    p.add_argument("--deterministic", action="store_true")
    return p.parse_args()


def _make_agent(cfg: AMCSConfig, name: str = "v5_amcs") -> CandidateAMCSAgent:
    if name != "v5_amcs":
        raise ValueError("Stage 4 paper-live loop currently supports agent=v5_amcs only")
    agent = CandidateAMCSAgent(_candidate_cfg(cfg))
    agent.name = "v5_amcs"
    return agent


def _initial_runtime_state(config_hash: str, cfg: AMCSConfig, agent_name: str) -> ChunkRuntimeState:
    agent = _make_agent(cfg, name=agent_name)
    internal = InternalState(
        equity=1.0,
        peak_equity=1.0,
        drawdown=0.0,
        day_start_equity=1.0,
    )
    return _capture_runtime_state(
        config_hash=config_hash,
        agent=agent,
        next_chunk_idx=0,
        replay_step_count=0,
        internal=internal,
        daily_loss_pct=0.0,
        drawdown_velocity=0.0,
        max_drawdown_so_far=0.0,
    )


def _run_segment(
    *,
    cfg: AMCSConfig,
    df: pd.DataFrame,
    agent_name: str,
    start_t: int,
    end_t_exclusive: int,
    checkpoint_in: ChunkRuntimeState,
    config_hash: str,
) -> SegmentResult:
    agent = _make_agent(cfg, name=agent_name)
    constitution = ConstitutionLayer(cfg.constitution)
    loop = DecisionLoop(constitution)

    (
        internal,
        daily_loss_pct,
        drawdown_velocity,
        max_drawdown_so_far,
        next_chunk_idx,
        replay_step_count,
    ) = _restore_runtime_state(agent=agent, state=checkpoint_in)

    rows: list[dict[str, Any]] = []
    for t in range(start_t, end_t_exclusive):
        row = df.iloc[t]
        next_row = df.iloc[t + 1]

        obs = _build_observation(row)
        agent.observe(obs, internal)
        proposal = agent.propose_action()
        immune = agent.immune_signal() if hasattr(agent, "immune_signal") else _default_immune(proposal)
        decision_ctx = agent.decision_context() if hasattr(agent, "decision_context") else {}

        step = loop.step(
            proposal=proposal,
            observation=obs,
            internal=internal,
            immune_signal=immune,
            drawdown_velocity=drawdown_velocity,
            daily_loss_pct=daily_loss_pct,
        )
        decision: ConstitutionDecision = step.decision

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

        replay_step_count += 1
        internal = updated_internal
        daily_loss_pct = risk_upd.daily_loss_pct
        drawdown_velocity = risk_upd.drawdown_velocity
        max_drawdown_so_far = max(max_drawdown_so_far, float(updated_internal.drawdown))

        alpha_weights = (decision_ctx.get("alpha_weights", {}) or {}) if isinstance(decision_ctx, dict) else {}
        alpha_usefulness = (
            (decision_ctx.get("alpha_usefulness_scores", {}) or {}) if isinstance(decision_ctx, dict) else {}
        )
        alpha_contrib = (
            (decision_ctx.get("alpha_advisor_contributions", {}) or {})
            if isinstance(decision_ctx, dict)
            else {}
        )
        alpha_delta_pnl = (
            (decision_ctx.get("alpha_counterfactual_delta_pnl_last", {}) or {})
            if isinstance(decision_ctx, dict)
            else {}
        )
        advisor_ids = (
            [str(x) for x in (decision_ctx.get("alpha_advisor_ids", []) or [])]
            if isinstance(decision_ctx, dict)
            else []
        )
        row_out: dict[str, Any] = {
            "timestamp": pd.to_datetime(row["timestamp"], utc=True),
            "equity": float(updated_internal.equity),
            "drawdown": float(updated_internal.drawdown),
            "exposure": float(decision.final_target_exposure),
            "pnl_delta": float(pnl_delta),
            "immune_intervention": bool(decision_ctx.get("immune_intervention", False)),
            "drawdown_state": str(decision_ctx.get("drawdown_state", "NORMAL")),
            "recovery_active": bool(decision_ctx.get("recovery_active", False)),
            "alpha_weights": {k: float(v) for k, v in alpha_weights.items()},
            "alpha_usefulness_scores": {k: float(v) for k, v in alpha_usefulness.items()},
            "alpha_advisor_ids": list(advisor_ids),
            "alpha_advisor_contributions": {k: float(v) for k, v in alpha_contrib.items()},
            "alpha_counterfactual_delta_pnl_last": {k: float(v) for k, v in alpha_delta_pnl.items()},
        }
        for advisor, value in alpha_usefulness.items():
            row_out[f"{ADVISOR_PREFIX}{advisor}"] = float(value)
        rows.append(row_out)

    checkpoint = _capture_runtime_state(
        config_hash=config_hash,
        agent=agent,
        next_chunk_idx=next_chunk_idx,
        replay_step_count=replay_step_count,
        internal=internal,
        daily_loss_pct=daily_loss_pct,
        drawdown_velocity=drawdown_velocity,
        max_drawdown_so_far=max_drawdown_so_far,
    )
    return SegmentResult(ts=pd.DataFrame(rows), checkpoint=checkpoint)


def _weights_l1_diff(a: dict[str, float], b: dict[str, float]) -> float:
    keys = sorted(set(a.keys()) | set(b.keys()))
    return float(sum(abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) for k in keys))


def _series_metrics(df: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    if df.empty:
        return out
    dd = df["drawdown"].astype(float).to_numpy()
    ex = df["exposure"].astype(float).to_numpy()
    imm = df["immune_intervention"].astype(bool).to_numpy()
    pnl = df["pnl_delta"].astype(float).to_numpy()
    out["max_drawdown"] = float(np.max(dd))
    out["flatness_ratio"] = float((np.abs(ex) <= 1e-12).mean())
    out["mean_abs_exposure"] = float(np.mean(np.abs(ex)))
    out["immune_intervention_rate"] = float(imm.mean())
    q5 = float(np.quantile(pnl, 0.05)) if len(pnl) else 0.0
    out["tail_loss_probability"] = float((pnl <= q5).mean()) if len(pnl) else 0.0
    out["final_exposure"] = float(ex[-1])
    return out


def _metrics_diff(control: dict[str, float], resumed: dict[str, float]) -> dict[str, float]:
    keys = sorted(set(control.keys()) | set(resumed.keys()))
    return {k: float(resumed.get(k, 0.0) - control.get(k, 0.0)) for k in keys}


def _daily_report_schema() -> dict[str, Any]:
    return {
        "date": "YYYY-MM-DD",
        "pnl_day": "float",
        "equity": "float",
        "max_dd_to_date": "float",
        "state_time_breakdown": {
            "NORMAL": "float",
            "WOUNDED": "float",
            "PROBATION": "float",
            "RECOVERY": "float",
        },
        "avg_exposure": "float",
        "pct_flat": "float",
        "top_3_advisors_by_usefulness": [
            {"advisor": "str", "value": "float"},
        ],
        "bottom_3_advisors_by_usefulness": [
            {"advisor": "str", "value": "float"},
        ],
        "immune_interventions_count": "int",
    }


def _advisor_rankings(usefulness: dict[str, float]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    items = [(str(k), float(v)) for k, v in usefulness.items()]
    if not items:
        return ([], [])
    top = sorted(items, key=lambda kv: (-kv[1], kv[0]))[:3]
    bottom = sorted(items, key=lambda kv: (kv[1], kv[0]))[:3]
    return (
        [{"advisor": k, "value": float(v)} for k, v in top],
        [{"advisor": k, "value": float(v)} for k, v in bottom],
    )


def _daily_report_entry(
    *,
    date_str: str,
    day_df: pd.DataFrame,
    day_start_equity: float,
    eod_state: ChunkRuntimeState,
) -> dict[str, Any]:
    if day_df.empty:
        return {
            "date": date_str,
            "pnl_day": 0.0,
            "equity": float(day_start_equity),
            "max_dd_to_date": float(eod_state.internal_state.get("drawdown", 0.0)),
            "state_time_breakdown": {
                "NORMAL": 0.0,
                "WOUNDED": 0.0,
                "PROBATION": 0.0,
                "RECOVERY": 0.0,
            },
            "avg_exposure": 0.0,
            "pct_flat": 1.0,
            "top_3_advisors_by_usefulness": [],
            "bottom_3_advisors_by_usefulness": [],
            "immune_interventions_count": 0,
        }

    states = day_df["drawdown_state"].astype(str)
    state_breakdown = {
        "NORMAL": float((states == "NORMAL").mean()),
        "WOUNDED": float((states == "WOUNDED").mean()),
        "PROBATION": float((states == "PROBATION").mean()),
        "RECOVERY": float(day_df["recovery_active"].astype(bool).mean()),
    }
    last_usefulness = (
        day_df["alpha_usefulness_scores"].iloc[-1]
        if "alpha_usefulness_scores" in day_df.columns and len(day_df) > 0
        else {}
    )
    if not isinstance(last_usefulness, dict):
        last_usefulness = {}
    top3, bottom3 = _advisor_rankings(last_usefulness)
    eod_equity = float(day_df["equity"].iloc[-1])
    return {
        "date": date_str,
        "pnl_day": float(eod_equity - float(day_start_equity)),
        "equity": float(eod_equity),
        "max_dd_to_date": float(eod_state.internal_state.get("drawdown", 0.0)),
        "state_time_breakdown": state_breakdown,
        "avg_exposure": float(day_df["exposure"].astype(float).mean()),
        "pct_flat": float((np.abs(day_df["exposure"].astype(float).to_numpy()) <= 1e-12).mean()),
        "top_3_advisors_by_usefulness": top3,
        "bottom_3_advisors_by_usefulness": bottom3,
        "immune_interventions_count": int(day_df["immune_intervention"].astype(bool).sum()),
    }


def _expected_advisors(cfg: AMCSConfig, agent_name: str) -> list[str]:
    probe = _make_agent(cfg, name=agent_name)
    if not hasattr(probe, "export_runtime_state"):
        return []
    state = probe.export_runtime_state()
    alpha_advisor = (state.get("alpha_advisor", {}) or {}) if isinstance(state, dict) else {}
    maturation = (alpha_advisor.get("maturation", {}) or {}) if isinstance(alpha_advisor, dict) else {}
    advisors = maturation.get("advisor_ids", [])
    if isinstance(advisors, list):
        return [str(a) for a in advisors]
    return []


def _map_key_union(series: pd.Series) -> list[str]:
    keys: set[str] = set()
    for item in series.tolist():
        if isinstance(item, dict):
            keys.update(str(k) for k in item.keys())
    return sorted(keys)


def _list_value_union(series: pd.Series) -> list[str]:
    values: set[str] = set()
    for item in series.tolist():
        if isinstance(item, list):
            values.update(str(v) for v in item)
    return sorted(values)


def _mapping_keys(
    *,
    full_df: pd.DataFrame,
    expected_advisors: list[str],
) -> dict[str, list[str]]:
    advisor_ids: list[str] = []
    for aid in expected_advisors:
        if aid not in advisor_ids:
            advisor_ids.append(aid)
    if "alpha_advisor_ids" in full_df.columns:
        for aid in _list_value_union(full_df["alpha_advisor_ids"]):
            if aid not in advisor_ids:
                advisor_ids.append(aid)
    advisor_contrib_keys = (
        _map_key_union(full_df["alpha_advisor_contributions"])
        if "alpha_advisor_contributions" in full_df.columns
        else []
    )
    advisor_delta_pnl_keys = (
        _map_key_union(full_df["alpha_counterfactual_delta_pnl_last"])
        if "alpha_counterfactual_delta_pnl_last" in full_df.columns
        else []
    )
    alpha_usefulness_keys = (
        _map_key_union(full_df["alpha_usefulness_scores"])
        if "alpha_usefulness_scores" in full_df.columns
        else []
    )
    return {
        "advisor_ids": advisor_ids,
        "advisor_contributions_keys": advisor_contrib_keys,
        "advisor_delta_pnl_keys": advisor_delta_pnl_keys,
        "alpha_usefulness_keys": alpha_usefulness_keys,
    }


def _similarity(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    if len(a) == 0 or len(b) == 0:
        return (0.0, 0.0)
    identical_frac = float(np.mean(np.isclose(a, b, atol=1e-12, rtol=0.0)))
    std_a = float(np.std(a))
    std_b = float(np.std(b))
    if std_a <= 1e-15 and std_b <= 1e-15:
        corr = 1.0 if identical_frac >= 1.0 - 1e-15 else 0.0
    elif std_a <= 1e-15 or std_b <= 1e-15:
        corr = 0.0
    else:
        corr = float(np.corrcoef(a, b)[0, 1])
        if not np.isfinite(corr):
            corr = 0.0
    return (corr, identical_frac)


def _usefulness_integrity(
    *,
    full_df: pd.DataFrame,
    expected_advisors: list[str],
    mapping_keys: dict[str, list[str]],
    zero_tol: float = 1e-15,
) -> dict[str, Any]:
    advisors: list[str] = []
    advisors.extend(mapping_keys.get("advisor_ids", []))
    for aid in expected_advisors:
        if aid not in advisors:
            advisors.append(aid)
    from_cols = sorted(
        c[len(ADVISOR_PREFIX) :]
        for c in full_df.columns
        if c.startswith(ADVISOR_PREFIX) and c != "alpha_usefulness_scores"
    )
    for aid in from_cols:
        if aid not in advisors:
            advisors.append(aid)

    series_by_advisor: dict[str, np.ndarray] = {}
    per_advisor: dict[str, dict[str, Any]] = {}
    flagged: list[str] = []
    for aid in advisors:
        col = f"{ADVISOR_PREFIX}{aid}"
        if col in full_df.columns:
            s = full_df[col].astype(float).fillna(0.0).to_numpy()
        else:
            s = np.zeros(len(full_df), dtype=float)
        series_by_advisor[aid] = s
        mean = float(np.mean(s)) if len(s) else 0.0
        std = float(np.std(s)) if len(s) else 0.0
        nonzero_frac = float((np.abs(s) > 0.0).mean()) if len(s) else 0.0
        per_advisor[aid] = {"nonzero_frac": nonzero_frac, "mean": mean, "std": std}
        if abs(mean) <= zero_tol and abs(std) <= zero_tol:
            flagged.append(aid)

    aliasing_detected = False
    for aid in advisors:
        s = series_by_advisor[aid]
        best = {"advisor": "", "corr": 0.0, "identical_frac": 0.0}
        for other in advisors:
            if other == aid:
                continue
            corr, identical_frac = _similarity(s, series_by_advisor[other])
            better = (
                identical_frac > float(best["identical_frac"]) + 1e-15
                or (
                    abs(identical_frac - float(best["identical_frac"])) <= 1e-15
                    and corr > float(best["corr"]) + 1e-15
                )
            )
            if better:
                best = {
                    "advisor": other,
                    "corr": float(corr),
                    "identical_frac": float(identical_frac),
                }
            if identical_frac > 0.99 + 1e-15:
                aliasing_detected = True
        per_advisor[aid]["most_similar"] = best

    if flagged:
        excluded = [aid for aid in flagged if aid not in expected_advisors]
        excluded_note = (
            f"Excluded from advisor_ids: {excluded}" if excluded else "Flagged advisors are present in advisor_ids."
        )
        if_flagged = {
            "suspected_cause": (
                "Usefulness is computed from rolling advisor delta-PnL and can remain identically zero "
                "if an advisor contributes no non-zero delta-PnL under current conditions. "
                + excluded_note
            ),
            "code_paths": [
                "amcs/amcs/learning_plane/control/hierarchical/alpha.py:159",
                "amcs/amcs/learning_plane/control/hierarchical/alpha.py:196",
                "amcs/amcs/learning_plane/control/hierarchical/agent.py:1040",
                "amcs/amcs/cli/run_v5_life_chunks.py:1454",
            ],
            "fix_recommendation": (
                "Verify advisor IDs in alpha maturation `advisor_ids` and ensure matching keys are passed "
                "through `advisor_delta_pnl`/`alpha_usefulness_scores` without alias mismatch."
            ),
        }
    else:
        if_flagged = {
            "suspected_cause": "",
            "code_paths": [],
            "fix_recommendation": "",
        }
    return {
        "per_advisor": per_advisor,
        "flagged_zero_usefulness_advisors": flagged,
        "aliasing_detected": bool(aliasing_detected),
        "if_flagged": if_flagged,
    }


def run_paper_live(
    *,
    cfg: AMCSConfig,
    agent_name: str,
    df: pd.DataFrame,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    out_root: Path,
    epsilon: float,
    sample_days: int,
    sample_seed: int,
) -> dict[str, Any]:
    day_start = pd.Timestamp(start_ts.date(), tz="UTC")
    day_end = pd.Timestamp(end_ts.date(), tz="UTC")
    day_list = pd.date_range(day_start, day_end, freq="1D", tz="UTC")
    if day_list.empty:
        raise ValueError("No days in requested window")

    ts_to_idx = {
        pd.Timestamp(ts, tz="UTC") if pd.Timestamp(ts).tzinfo is None else pd.Timestamp(ts).tz_convert("UTC"): i
        for i, ts in enumerate(df["timestamp"])
    }
    for d in day_list:
        for h, m in [(0, 0), (12, 0), (23, 55)]:
            key = d + pd.Timedelta(hours=h, minutes=m)
            if key not in ts_to_idx:
                raise ValueError(f"Missing required bar for day session boundary: {key}")

    config_hash = hash_dict(cfg.model_dump(mode="python"))
    reports_dir = ensure_dir(out_root / "reports")
    checkpoints_dir = ensure_dir(out_root / "checkpoints")
    days_dir = ensure_dir(out_root / "day_sessions")

    state_for_day = _initial_runtime_state(config_hash, cfg, agent_name=agent_name)
    daily_reports: list[dict[str, Any]] = []
    all_control_rows: list[pd.DataFrame] = []
    all_checks: dict[str, dict[str, Any]] = {}

    for d in day_list:
        date_str = d.strftime("%Y-%m-%d")
        day_start_ts = d + pd.Timedelta(hours=0, minutes=0)
        day_mid_ts = d + pd.Timedelta(hours=12, minutes=0)
        day_end_ts = d + pd.Timedelta(hours=23, minutes=55)

        start_idx = int(ts_to_idx[day_start_ts])
        mid_idx = int(ts_to_idx[day_mid_ts])
        end_idx = int(ts_to_idx[day_end_ts])
        if not (start_idx < mid_idx < end_idx):
            raise ValueError(f"Invalid day split indices for {date_str}")

        day_dir = ensure_dir(days_dir / date_str)
        day_start_equity = float(state_for_day.internal_state.get("equity", 1.0))

        control = _run_segment(
            cfg=cfg,
            df=df,
            agent_name=agent_name,
            start_t=start_idx,
            end_t_exclusive=end_idx,
            checkpoint_in=state_for_day,
            config_hash=config_hash,
        )

        first_half = _run_segment(
            cfg=cfg,
            df=df,
            agent_name=agent_name,
            start_t=start_idx,
            end_t_exclusive=mid_idx,
            checkpoint_in=state_for_day,
            config_hash=config_hash,
        )
        midday_payload = first_half.checkpoint.to_payload()
        midday_path = checkpoints_dir / f"{date_str}_1200_restart_state.pkl"
        midday_path.write_bytes(pickle.dumps(midday_payload))
        resumed_state = ChunkRuntimeState.from_payload(midday_payload)

        second_half = _run_segment(
            cfg=cfg,
            df=df,
            agent_name=agent_name,
            start_t=mid_idx,
            end_t_exclusive=end_idx,
            checkpoint_in=resumed_state,
            config_hash=config_hash,
        )

        resumed_df = pd.concat([first_half.ts, second_half.ts], ignore_index=True)
        control_df = control.ts.reset_index(drop=True)
        if len(control_df) != len(resumed_df):
            raise ValueError(f"Row mismatch for {date_str}: control={len(control_df)} resumed={len(resumed_df)}")

        control_df.to_csv(day_dir / "no_restart_timeseries.csv", index=False)
        resumed_df.to_csv(day_dir / "with_midday_restart_timeseries.csv", index=False)

        control_equity = float(control_df["equity"].iloc[-1]) if len(control_df) else float(day_start_equity)
        resumed_equity = float(resumed_df["equity"].iloc[-1]) if len(resumed_df) else float(day_start_equity)
        equity_diff = float(abs(control_equity - resumed_equity))

        control_weights = (
            control_df["alpha_weights"].iloc[-1] if "alpha_weights" in control_df.columns and len(control_df) else {}
        )
        resumed_weights = (
            resumed_df["alpha_weights"].iloc[-1] if "alpha_weights" in resumed_df.columns and len(resumed_df) else {}
        )
        if not isinstance(control_weights, dict):
            control_weights = {}
        if not isinstance(resumed_weights, dict):
            resumed_weights = {}
        weights_l1_diff = _weights_l1_diff(control_weights, resumed_weights)

        control_metrics = _series_metrics(control_df)
        resumed_metrics = _series_metrics(resumed_df)
        metrics_diff = _metrics_diff(control_metrics, resumed_metrics)
        max_metric_abs = max([abs(v) for v in metrics_diff.values()] + [0.0])

        ok = bool(equity_diff <= epsilon and weights_l1_diff <= epsilon and max_metric_abs <= epsilon)
        all_checks[date_str] = {
            "date": date_str,
            "equity_diff": equity_diff,
            "weights_l1_diff": float(weights_l1_diff),
            "metrics_diff": {k: float(v) for k, v in metrics_diff.items()},
            "epsilon": float(epsilon),
            "ok": ok,
        }

        daily_reports.append(
            _daily_report_entry(
                date_str=date_str,
                day_df=control_df,
                day_start_equity=day_start_equity,
                eod_state=control.checkpoint,
            )
        )
        all_control_rows.append(control_df)
        state_for_day = ChunkRuntimeState.from_payload(control.checkpoint.to_payload())

    sample_n = max(0, min(int(sample_days), len(day_list)))
    rng = random.Random(int(sample_seed))
    sampled_dates = sorted(rng.sample([d.strftime("%Y-%m-%d") for d in day_list], sample_n))
    sampled_checks = [all_checks[d] for d in sampled_dates]
    (reports_dir / "midday_restart_checks_sampled.json").write_text(
        json.dumps(sampled_checks, indent=2),
        encoding="utf-8",
    )

    daily_report_payload = {
        "window_start": str(start_ts),
        "window_end": str(end_ts),
        "schema": _daily_report_schema(),
        "days": daily_reports,
    }
    daily_reports_path = reports_dir / "paper_live_daily_reports.json"
    daily_reports_path.write_text(json.dumps(daily_report_payload, indent=2), encoding="utf-8")

    full_control_df = pd.concat(all_control_rows, ignore_index=True) if all_control_rows else pd.DataFrame()
    expected_advisors = _expected_advisors(cfg, agent_name=agent_name)
    mapping_keys = _mapping_keys(
        full_df=full_control_df,
        expected_advisors=expected_advisors,
    )
    usefulness = _usefulness_integrity(
        full_df=full_control_df,
        expected_advisors=expected_advisors,
        mapping_keys=mapping_keys,
    )
    (reports_dir / "usefulness_integrity.json").write_text(
        json.dumps(to_jsonable(usefulness), indent=2),
        encoding="utf-8",
    )
    (reports_dir / "usefulness_mapping_keys.json").write_text(
        json.dumps(to_jsonable(mapping_keys), indent=2),
        encoding="utf-8",
    )

    summary = {
        "paper_live": {
            "window": {"start": str(start_ts), "end": str(end_ts)},
            "artifact_dir": str(out_root),
            "daily_reports_path": str(daily_reports_path),
            "midday_restart_checks": sampled_checks,
            "all_days_ok": bool(all(v["ok"] for v in all_checks.values())),
        },
        "mapping_keys": mapping_keys,
        "usefulness_integrity": usefulness,
        "aliasing_resolved": bool(not usefulness.get("aliasing_detected", False)),
    }
    (out_root / "paper_live_summary.json").write_text(
        json.dumps(to_jsonable(summary), indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    args = parse_args()
    loaded = load_config(args.config, require_recovery=True)
    cfg = loaded.cfg

    set_global_seed(int(cfg.run.seed))
    if args.deterministic:
        try:
            import torch

            torch.use_deterministic_algorithms(True, warn_only=True)
            if torch.backends.cudnn.is_available():
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        except Exception:
            pass

    raw = _load_market_df(cfg)
    df = _derive_features(raw, cfg)
    start_ts = pd.to_datetime(args.start_ts, utc=True)
    end_ts = pd.to_datetime(args.end_ts, utc=True)
    df = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)].copy().reset_index(drop=True)
    if len(df) < 4:
        raise ValueError("Insufficient rows in requested window")

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    summary = run_paper_live(
        cfg=cfg,
        agent_name=args.agent,
        df=df,
        start_ts=start_ts,
        end_ts=end_ts,
        out_root=out_root,
        epsilon=float(args.epsilon),
        sample_days=int(args.sample_days),
        sample_seed=int(args.sample_seed),
    )
    print(json.dumps(to_jsonable(summary), indent=2))


if __name__ == "__main__":
    main()
