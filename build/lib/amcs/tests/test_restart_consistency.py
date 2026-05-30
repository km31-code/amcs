from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from amcs.cli.run_v5_life_chunks import (
    _capture_runtime_state,
    _restore_runtime_state,
    _runtime_boundary_snapshot,
)
from amcs.common.types import ConstitutionDecision, InternalState, Outcome
from amcs.common.utils import set_global_seed
from amcs.learning_plane.control.hierarchical.agent import CandidateAMCSAgent
from amcs.learning_plane.evaluation.ablations import _candidate_cfg
from amcs.learning_plane.evaluation.harness import _build_observation, _default_immune, _derive_features, _warmup_index
from amcs.live_plane.constitution.constraints import ConstitutionLayer
from amcs.live_plane.decision.decision_loop import DecisionLoop
from amcs.live_plane.risk.exposure import transaction_cost_proxy
from amcs.live_plane.risk.real_time_metrics import update_internal_state
from amcs.live_plane.restart_state import ChunkRuntimeState


EPS = 1e-8


@dataclass
class _ReplayResult:
    ts: pd.DataFrame
    checkpoint: ChunkRuntimeState
    boundary_checkpoint: ChunkRuntimeState | None


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k in sorted(obj.keys()):
            nxt = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten(obj[k], nxt))
        return out
    if isinstance(obj, list):
        out: dict[str, Any] = {f"{prefix}.__len__": len(obj)}
        for i, v in enumerate(obj):
            out.update(_flatten(v, f"{prefix}[{i}]"))
        return out
    return {prefix: obj}


def _close(a: Any, b: Any) -> bool:
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        if np.isnan(float(a)) and np.isnan(float(b)):
            return True
        return abs(float(a) - float(b)) <= EPS
    return a == b


def _diff_state(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    fa = _flatten(a)
    fb = _flatten(b)
    keys = sorted(set(fa.keys()) | set(fb.keys()))
    out: list[str] = []
    for k in keys:
        va = fa.get(k, "__MISSING__")
        vb = fb.get(k, "__MISSING__")
        if not _close(va, vb):
            out.append(k)
    return out


def _synthetic_market(rows: int = 1000) -> pd.DataFrame:
    ts = pd.date_range("2024-01-01", periods=rows, freq="5min", tz="UTC")
    x = np.arange(rows, dtype=float)
    ret = 0.00005 + 0.00035 * np.sin(x / 37.0) + 0.00015 * np.cos(x / 13.0)
    close = 20000.0 * np.exp(np.cumsum(ret))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) * (1.0 + 0.0004)
    low = np.minimum(open_, close) * (1.0 - 0.0004)
    volume = 900.0 + 50.0 * (1.0 + np.sin(x / 18.0))
    funding = 0.00001 * np.sin(x / 55.0)
    spread = 0.0002 + 0.00005 * np.cos(x / 21.0)
    return pd.DataFrame(
        {
            "timestamp": ts,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "funding_rate": funding,
            "bid_ask_spread": spread,
        }
    )


def _make_agent(cfg) -> CandidateAMCSAgent:
    agent = CandidateAMCSAgent(_candidate_cfg(cfg))
    agent.name = "v5_amcs"
    return agent


def _run_segment(
    *,
    cfg,
    df: pd.DataFrame,
    agent: CandidateAMCSAgent,
    start_t: int,
    end_t_exclusive: int,
    checkpoint_in: ChunkRuntimeState | None = None,
    boundary_t: int | None = None,
) -> _ReplayResult:
    constitution = ConstitutionLayer(cfg.constitution)
    loop = DecisionLoop(constitution)

    internal = InternalState()
    daily_loss_pct = 0.0
    drawdown_velocity = 0.0
    max_drawdown_so_far = 0.0
    replay_step_count = 0
    next_chunk_idx = 0

    if checkpoint_in is not None:
        (
            internal,
            daily_loss_pct,
            drawdown_velocity,
            max_drawdown_so_far,
            next_chunk_idx,
            replay_step_count,
        ) = _restore_runtime_state(agent=agent, state=checkpoint_in)

    rows: list[dict[str, Any]] = []
    boundary_checkpoint: ChunkRuntimeState | None = None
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

        if boundary_t is not None and t == int(boundary_t - 1):
            boundary_checkpoint = _capture_runtime_state(
                config_hash="test_restart_consistency",
                agent=agent,
                next_chunk_idx=next_chunk_idx,
                replay_step_count=replay_step_count,
                internal=internal,
                daily_loss_pct=daily_loss_pct,
                drawdown_velocity=drawdown_velocity,
                max_drawdown_so_far=max_drawdown_so_far,
            )

        alpha_weights = (decision_ctx.get("alpha_weights", {}) or {}) if isinstance(decision_ctx, dict) else {}
        rows.append(
            {
                "timestamp": row["timestamp"],
                "equity": float(updated_internal.equity),
                "exposure": float(decision.final_target_exposure),
                "drawdown": float(updated_internal.drawdown),
                "alpha_weights": alpha_weights,
            }
        )

    end_checkpoint = _capture_runtime_state(
        config_hash="test_restart_consistency",
        agent=agent,
        next_chunk_idx=next_chunk_idx,
        replay_step_count=replay_step_count,
        internal=internal,
        daily_loss_pct=daily_loss_pct,
        drawdown_velocity=drawdown_velocity,
        max_drawdown_so_far=max_drawdown_so_far,
    )
    return _ReplayResult(ts=pd.DataFrame(rows), checkpoint=end_checkpoint, boundary_checkpoint=boundary_checkpoint)


def test_restart_consistency_short_window(default_cfg) -> None:
    cfg = default_cfg.model_copy(deep=True)
    cfg.run.seed = 123
    cfg.candidate["counterfactual_horizon"] = 4
    cfg.candidate["counterfactual_samples"] = 4
    cfg.candidate["memory_lineage_glob"] = None
    cfg.candidate["v4_enable_memory_retrieval_priors"] = False
    cfg.candidate["v4_enable_self_repair"] = False
    cfg.candidate["alpha_enabled"] = True
    cfg.candidate["alpha_maturation_enabled"] = True
    cfg.candidate["alpha_trend_ema_slow_steps"] = 32
    cfg.candidate["alpha_vol_risk_long_window_steps"] = 96
    cfg.candidate["alpha_funding_pressure_window_steps"] = 96
    cfg.candidate["alpha_funding_pressure_persistence_steps"] = 24

    set_global_seed(int(cfg.run.seed))
    df = _derive_features(_synthetic_market(rows=1000), cfg)
    warmup = _warmup_index(cfg)
    last_idx = len(df) - 1
    boundary_t = int(warmup + ((last_idx - warmup) // 2))

    single = _run_segment(
        cfg=cfg,
        df=df,
        agent=_make_agent(cfg),
        start_t=warmup,
        end_t_exclusive=last_idx,
        boundary_t=boundary_t,
    )

    chunk1 = _run_segment(
        cfg=cfg,
        df=df,
        agent=_make_agent(cfg),
        start_t=warmup,
        end_t_exclusive=boundary_t,
    )

    persisted_state = ChunkRuntimeState.from_payload(chunk1.checkpoint.to_payload())
    chunk2 = _run_segment(
        cfg=cfg,
        df=df,
        agent=_make_agent(cfg),
        start_t=boundary_t,
        end_t_exclusive=last_idx,
        checkpoint_in=persisted_state,
    )

    chunked_ts = pd.concat([chunk1.ts, chunk2.ts], ignore_index=True)
    single_ts = single.ts.reset_index(drop=True)
    assert len(single_ts) == len(chunked_ts)

    equity_diff = float(abs(single_ts["equity"].iloc[-1] - chunked_ts["equity"].iloc[-1]))
    assert equity_diff <= EPS

    max_dd_single = float(single_ts["drawdown"].max())
    max_dd_chunked = float(chunked_ts["drawdown"].max())
    assert abs(max_dd_single - max_dd_chunked) <= EPS

    single_alpha = (single_ts["alpha_weights"].iloc[-1] or {}) if len(single_ts) else {}
    chunked_alpha = (chunked_ts["alpha_weights"].iloc[-1] or {}) if len(chunked_ts) else {}
    keys = sorted(set(single_alpha.keys()) | set(chunked_alpha.keys()))
    l1 = float(sum(abs(float(single_alpha.get(k, 0.0)) - float(chunked_alpha.get(k, 0.0))) for k in keys))
    assert l1 <= EPS

    assert single.boundary_checkpoint is not None
    single_boundary = _runtime_boundary_snapshot(runtime_state=single.boundary_checkpoint)
    chunk_boundary = _runtime_boundary_snapshot(runtime_state=persisted_state)
    boundary_diffs = _diff_state(single_boundary, chunk_boundary)
    assert not boundary_diffs
