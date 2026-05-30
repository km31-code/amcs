"""Verification-first sequential replay harness."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from amcs.common.config import AMCSConfig
from amcs.common.types import ActionProposal, EvaluationSummary, ImmuneSignal, InternalState, LineageRecord, Observation, Outcome, Posture
from amcs.common.utils import ensure_dir, hash_dict, to_jsonable
from amcs.data.loaders.crypto import CryptoLoader
from amcs.data.loaders.futures import FuturesLoader
from amcs.data.schemas.bars import dataset_summary
from amcs.learning_plane.control.hierarchical.agent import CandidateAMCSAgent, CandidateRuntimeConfig
from amcs.learning_plane.evaluation.baselines import build_baseline_agents
from amcs.learning_plane.evaluation.metrics import (
    StressEvent,
    compare_candidate_vs_baselines,
    compute_metrics,
    detect_stress_events,
)
from amcs.learning_plane.evaluation.plots import plot_run
from amcs.learning_plane.evaluation.reports import write_json_report, write_markdown_report
from amcs.live_plane.constitution.constraints import ConstitutionLayer
from amcs.live_plane.decision.decision_loop import DecisionLoop
from amcs.live_plane.lineage.writer import LineageWriter
from amcs.live_plane.risk.exposure import transaction_cost_proxy
from amcs.live_plane.risk.real_time_metrics import update_internal_state


@dataclass
class AgentRunArtifacts:
    name: str
    run_df: pd.DataFrame
    metrics: dict[str, Any]
    event_metrics: list[dict]
    lineage_path: str
    csv_path: str
    plot_path: str


def _load_market_df(cfg: AMCSConfig) -> pd.DataFrame:
    if "btc" in cfg.data.market.lower() or "crypto" in cfg.data.market.lower():
        loader = CryptoLoader(
            bars_path=cfg.data.bars_path,
            funding_path=cfg.data.funding_path,
            interval_minutes=cfg.data.interval_minutes,
            synthetic_if_missing=cfg.data.synthetic_if_missing,
            synthetic_years=cfg.data.synthetic_years,
            seed=cfg.run.seed,
        )
    else:
        loader = FuturesLoader(bars_path=cfg.data.bars_path)
    return loader.load()


def _derive_features(df: pd.DataFrame, cfg: AMCSConfig) -> pd.DataFrame:
    out = df.copy().reset_index(drop=True)
    close = out["close"]

    out["returns_1"] = close.pct_change().fillna(0.0)
    for w in cfg.features.returns_windows:
        out[f"returns_{w}"] = close.pct_change(w).fillna(0.0)

    out["returns_3"] = out["returns_3"] if "returns_3" in out.columns else out["returns_1"]
    out["returns_12"] = out["returns_12"] if "returns_12" in out.columns else out["returns_1"]

    out["realized_vol"] = (
        out["returns_1"].rolling(cfg.features.realized_vol_window, min_periods=1).std(ddof=0).fillna(0.0)
    )
    out["vol_of_vol"] = (
        out["realized_vol"].rolling(cfg.features.vol_of_vol_window, min_periods=1).std(ddof=0).fillna(0.0)
    )

    fast = close.rolling(cfg.features.trend_fast_window, min_periods=1).mean()
    slow = close.rolling(cfg.features.trend_slow_window, min_periods=1).mean()
    out["trend_proxy"] = ((fast - slow) / close.clip(lower=1e-12)).fillna(0.0)

    spread = out["bid_ask_spread"] if "bid_ask_spread" in out.columns else (out["high"] - out["low"]) / close
    spread = spread.fillna((out["high"] - out["low"]) / close.clip(lower=1e-12))
    out["bid_ask_spread"] = spread

    range_proxy = ((out["high"] - out["low"]) / close.clip(lower=1e-12)).fillna(0.0)
    volume_ma = out["volume"].rolling(cfg.features.liquidity_window, min_periods=1).mean().clip(lower=1e-12)
    low_volume_penalty = ((volume_ma - out["volume"]) / volume_ma).clip(lower=0.0)
    liq_raw = 0.5 * spread + 0.3 * range_proxy + 0.2 * low_volume_penalty
    liq_min = liq_raw.expanding().min()
    liq_max = liq_raw.expanding().max()
    out["liquidity_proxy"] = ((liq_raw - liq_min) / (liq_max - liq_min + 1e-12)).fillna(0.0).clip(0.0, 1.0)

    out["funding_rate"] = out.get("funding_rate", 0.0)
    out["funding_rate"] = out["funding_rate"].fillna(0.0)

    out["return_next"] = close.shift(-1) / close - 1.0
    out["observation_id"] = out["timestamp"].astype(str)
    return out


def _warmup_index(cfg: AMCSConfig) -> int:
    return int(
        max(
            cfg.features.realized_vol_window,
            cfg.features.vol_of_vol_window,
            cfg.features.trend_slow_window,
            cfg.features.liquidity_window,
            max(cfg.features.returns_windows),
            int(cfg.candidate.get("encoder_window", 64)),
        )
    )


def _build_observation(row: pd.Series) -> Observation:
    return Observation(
        timestamp=row["timestamp"].to_pydatetime(),
        open=float(row["open"]),
        high=float(row["high"]),
        low=float(row["low"]),
        close=float(row["close"]),
        volume=float(row["volume"]),
        funding_rate=float(row.get("funding_rate", 0.0)),
        bid_ask_spread=float(row.get("bid_ask_spread", 0.0)),
        returns_1=float(row.get("returns_1", 0.0)),
        returns_3=float(row.get("returns_3", 0.0)),
        returns_12=float(row.get("returns_12", 0.0)),
        realized_vol=float(row.get("realized_vol", 0.0)),
        vol_of_vol=float(row.get("vol_of_vol", 0.0)),
        liquidity_proxy=float(row.get("liquidity_proxy", 0.0)),
        trend_proxy=float(row.get("trend_proxy", 0.0)),
    )


def _default_immune(proposal: ActionProposal) -> ImmuneSignal:
    return ImmuneSignal(
        novelty_score=float(proposal.uncertainty),
        calibration_drift=0.0,
        throttle=1.0,
        shadow_mode=False,
        allowed_actions=["increase", "maintain", "reduce", "flatten"],
        max_exposure=1.0,
        posture_override=None,
        explanation_code="BASELINE",
        block_increase=False,
        uncertainty_critical=False,
        irreversibility_probability=0.0,
        regime_id="BASELINE",
        regime_confidence=1.0,
        regime_transition_entropy=0.0,
        learning_quarantine=False,
        diagnostics=[],
    )


def _apply_synthetic_shocks(df: pd.DataFrame, multiplier: float, prob: float, duration: int, seed: int) -> pd.DataFrame:
    out = df.copy()
    rng = np.random.default_rng(seed)
    # Force a writeable array. Depending on pandas/NumPy internals (and pandas
    # copy-on-write), to_numpy() may return a read-only view.
    ret = out["return_next"].to_numpy(dtype=float, copy=True)

    i = 0
    while i < len(ret) - 1:
        if rng.random() < prob and ret[i] < 0:
            j = min(len(ret), i + duration)
            ret[i:j] = ret[i:j] * multiplier
            i = j
            continue
        i += 1

    out["return_next"] = np.clip(ret, -0.35, 0.35)
    return out


def run_agent(
    agent,
    df: pd.DataFrame,
    cfg: AMCSConfig,
    out_dir: Path,
    config_hash: str,
    events: list[StressEvent],
    scenario_name: str = "base",
) -> AgentRunArtifacts:
    constitution = ConstitutionLayer(cfg.constitution)
    loop = DecisionLoop(constitution)

    agent_dir = ensure_dir(out_dir / scenario_name / agent.name)
    lineage_path = agent_dir / "lineage.jsonl"
    csv_path = agent_dir / "timeseries.csv"
    plot_path = agent_dir / "timeseries.png"

    warmup = _warmup_index(cfg)
    last_idx = len(df) - 1
    if last_idx - warmup < 2:
        raise ValueError("Insufficient rows for replay after warmup")

    rows: list[dict] = []
    internal = InternalState()
    daily_loss_pct = 0.0
    drawdown_velocity = 0.0

    with LineageWriter(lineage_path) as writer:
        for t in range(warmup, last_idx):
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

            step = loop.step(
                proposal=proposal,
                observation=obs,
                internal=internal,
                immune_signal=immune,
                drawdown_velocity=drawdown_velocity,
                daily_loss_pct=daily_loss_pct,
            )
            decision = step.decision

            spread = float(row.get("bid_ask_spread", 0.0))
            cost_proxy = transaction_cost_proxy(
                prev_exposure=float(internal.exposure),
                next_exposure=float(decision.final_target_exposure),
                spread=spread,
                urgency=proposal.urgency,
            )

            return_next = float(row["return_next"])
            funding_rate = float(row.get("funding_rate", 0.0))
            pnl_delta = decision.final_target_exposure * return_next - cost_proxy - decision.final_target_exposure * funding_rate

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
                        (decision_ctx.get("memory_prior_meta", {}) or {}).get("memory_prior_applied", False)
                    ),
                    "self_repair_calibration_applied": bool(
                        decision_ctx.get("self_repair_calibration_applied", False)
                    ),
                    "executor_paused": bool((decision_ctx.get("executor_trace", {}) or {}).get("paused", False)),
                    "exploration_budget_used": bool(decision_ctx.get("exploration_budget_used", False)),
                    "exploration_budget_revoked": bool(
                        decision_ctx.get("exploration_budget_revoked", False)
                    ),
                    "learning_value_safe_gate": bool(decision_ctx.get("learning_value_safe_gate", False)),
                    "opportunity_cost_active": bool(
                        decision_ctx.get("opportunity_cost_enabled", False)
                        and abs(float(decision_ctx.get("opportunity_cost", 0.0))) > 1e-12
                    ),
                },
                config_hash=config_hash,
            )
            writer.write(record)

            rows.append(
                {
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
                    "alpha_vol_risk_premia_bias": float(
                        decision_ctx.get("alpha_vol_risk_premia_bias", 0.0)
                    ),
                    "alpha_funding_pressure_bias": float(
                        decision_ctx.get("alpha_funding_pressure_bias", 0.0)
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
                    "alpha_vol_risk_premia_confidence": float(
                        decision_ctx.get("alpha_vol_risk_premia_confidence", 0.0)
                    ),
                    "alpha_funding_pressure_confidence": float(
                        decision_ctx.get("alpha_funding_pressure_confidence", 0.0)
                    ),
                    "alpha_base_target_exposure": float(
                        decision_ctx.get("alpha_base_target_exposure", proposal.target_exposure)
                    ),
                    "alpha_adjusted_target_exposure": float(
                        decision_ctx.get("alpha_adjusted_target_exposure", proposal.target_exposure)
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
                    "alpha_learning_safe": bool(decision_ctx.get("alpha_learning_safe", False)),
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
                    "allocator_risk_budget": float(decision_ctx.get("allocator_risk_budget", internal.risk_budget)),
                    "uncertainty_override": bool(decision_ctx.get("uncertainty_override", False)),
                    "immune_intervention": bool(decision_ctx.get("immune_intervention", False)),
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
                    "cp_predicate_expr": str(decision_ctx.get("cp_predicate_expr", "")),
                    "cp_predicate_value": bool(decision_ctx.get("cp_predicate_value", False)),
                    "cp_metric_used_name": str(decision_ctx.get("cp_metric_used_name", "")),
                    "drawdown_state": str(decision_ctx.get("drawdown_state", "NORMAL")),
                    "recovery_transition": str(decision_ctx.get("recovery_transition", "")),
                    "recovery_event": bool(decision_ctx.get("recovery_event", False)),
                    "recovery_exploration_scale": float(
                        decision_ctx.get("recovery_exploration_scale", 1.0)
                    ),
                    "recovery_uncertainty_multiplier": float(
                        decision_ctx.get("recovery_uncertainty_multiplier", 1.0)
                    ),
                    "recovery_enabled": bool(decision_ctx.get("recovery_enabled", False)),
                    "recovery_active": bool(decision_ctx.get("recovery_active", False)),
                    "recovery_reason_code": str(decision_ctx.get("recovery_reason_code", "")),
                    "recovery_target_exposure_cap": float(
                        decision_ctx.get("recovery_target_exposure_cap", 0.0)
                    ),
                    "recovery_ramp_rate": float(decision_ctx.get("recovery_ramp_rate", 0.0)),
                    "recovery_safe_streak": int(decision_ctx.get("recovery_safe_streak", 0)),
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
                    "near_miss_learning_gain": float(decision_ctx.get("near_miss_learning_gain", 0.0)),
                    "chosen_tail_probability": float(decision_ctx.get("chosen_tail_probability", 0.0)),
                    "best_alternative_tail_probability": float(
                        decision_ctx.get("best_alternative_tail_probability", 0.0)
                    ),
                    "memory_penalty": float(decision_ctx.get("memory_penalty", 0.0)),
                    "irreversibility_probability": float(
                        decision_ctx.get("irreversibility_probability", immune.irreversibility_probability)
                    ),
                    "predicted_failure_mode": str(
                        decision_ctx.get("predicted_failure_mode", "UNKNOWN")
                    ),
                    "inferred_mode": str(decision_ctx.get("inferred_mode", "UNKNOWN")),
                    "inferred_mode_confidence": float(decision_ctx.get("inferred_mode_confidence", 0.0)),
                    "regime_id": str((regime_ctx or {}).get("regime_id", "BASELINE")),
                    "regime_confidence": float((regime_ctx or {}).get("confidence", 1.0)),
                    "regime_transition_entropy": float(
                        (regime_ctx or {}).get("transition_entropy", 0.0)
                    ),
                    "learning_focus_active": bool(learning_directive),
                    "learning_quarantine": bool(decision_ctx.get("learning_quarantine", False)),
                    "memory_prior_applied": bool(
                        (decision_ctx.get("memory_prior_meta", {}) or {}).get("memory_prior_applied", False)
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
                    "learning_value_safe_gate": bool(decision_ctx.get("learning_value_safe_gate", False)),
                    "learning_value_selected": float(decision_ctx.get("learning_value_selected", 0.0)),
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

            internal = updated_internal
            daily_loss_pct = risk_upd.daily_loss_pct
            drawdown_velocity = risk_upd.drawdown_velocity

    run_df = pd.DataFrame(rows)
    run_df.to_csv(csv_path, index=False)

    metrics, ev_rows = compute_metrics(
        run_df=run_df,
        events=events,
        derisk_threshold=cfg.evaluation.derisk_exposure_threshold,
        lookback_steps=cfg.evaluation.derisk_lookback_steps,
        eval_cfg=cfg.evaluation,
    )

    plot_run(
        run_df=run_df,
        events=events,
        out_path=plot_path,
        title=f"{agent.name} ({scenario_name})",
    )

    return AgentRunArtifacts(
        name=agent.name,
        run_df=run_df,
        metrics=metrics,
        event_metrics=ev_rows,
        lineage_path=str(lineage_path),
        csv_path=str(csv_path),
        plot_path=str(plot_path),
    )


def run_verification(cfg: AMCSConfig, run_dir: Path) -> dict:
    raw_df = _load_market_df(cfg)
    df = _derive_features(raw_df, cfg)

    warmup = _warmup_index(cfg)
    eval_df = df.iloc[warmup : len(df) - 1].reset_index(drop=True)

    stress_events = detect_stress_events(
        market_df=eval_df,
        vol_percentile=cfg.evaluation.stress_vol_percentile,
        ret_percentile=cfg.evaluation.stress_return_percentile,
        drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
    )

    config_hash = hash_dict(cfg.model_dump(mode="python"))

    baselines = build_baseline_agents(cfg.baselines)
    candidate = CandidateAMCSAgent(
        CandidateRuntimeConfig(
            latent_dim=int(cfg.candidate.get("latent_dim", 16)),
            signal_scale=float(cfg.candidate.get("controller_signal_scale", 4.0)),
            executor_max_step=float(cfg.candidate.get("controller_max_step", 0.25)),
            uncertainty_baseline=float(cfg.candidate.get("uncertainty_baseline", 0.2)),
            seed=int(cfg.run.seed),
            counterfactual_horizon=int(cfg.candidate.get("counterfactual_horizon", 12)),
            counterfactual_samples=int(cfg.candidate.get("counterfactual_samples", 32)),
            tail_drawdown_threshold=float(cfg.candidate.get("tail_drawdown_threshold", 0.04)),
            tail_risk_weight=float(cfg.candidate.get("tail_risk_weight", 1.0)),
            uncertainty_weight=float(cfg.candidate.get("uncertainty_weight", 0.8)),
            opportunity_weight=float(cfg.candidate.get("opportunity_weight", 0.35)),
            irreversibility_weight=float(cfg.candidate.get("irreversibility_weight", 1.2)),
            irreversible_prob_threshold=float(cfg.candidate.get("irreversible_prob_threshold", 0.35)),
            reversibility_floor=float(cfg.candidate.get("reversibility_floor", 0.4)),
            failure_mode_weights=cfg.candidate.get("failure_mode_weights"),
            u_critical=float(cfg.candidate.get("u_critical", 0.85)),
            min_confidence_to_increase=float(cfg.candidate.get("min_confidence_to_increase", 0.6)),
            uncertainty_decay_power=float(cfg.candidate.get("uncertainty_decay_power", 1.5)),
            alpha_enabled=bool(cfg.candidate.get("alpha_enabled", False)),
            alpha_trend_ema_slow_steps=int(cfg.candidate.get("alpha_trend_ema_slow_steps", 288)),
            alpha_trend_smoothing=float(cfg.candidate.get("alpha_trend_smoothing", 0.2)),
            alpha_carry_smoothing=float(cfg.candidate.get("alpha_carry_smoothing", 0.2)),
            alpha_mean_reversion_window_steps=int(
                cfg.candidate.get("alpha_mean_reversion_window_steps", 288)
            ),
            alpha_chop_window_steps=int(cfg.candidate.get("alpha_chop_window_steps", 288)),
            alpha_downside_window_steps=int(
                cfg.candidate.get("alpha_downside_window_steps", 288)
            ),
            alpha_downside_confidence_power=float(
                cfg.candidate.get("alpha_downside_confidence_power", 1.5)
            ),
            alpha_skew_window_steps=int(
                cfg.candidate.get("alpha_skew_window_steps", 288)
            ),
            alpha_skew_asymmetry_enabled=bool(
                cfg.candidate.get("alpha_skew_asymmetry_enabled", True)
            ),
            alpha_vol_risk_premia_enabled=bool(
                cfg.candidate.get("alpha_vol_risk_premia_enabled", True)
            ),
            alpha_vol_risk_short_window_steps=int(
                cfg.candidate.get("alpha_vol_risk_short_window_steps", 288)
            ),
            alpha_vol_risk_long_window_steps=int(
                cfg.candidate.get("alpha_vol_risk_long_window_steps", 2016)
            ),
            alpha_funding_pressure_window_steps=int(
                cfg.candidate.get("alpha_funding_pressure_window_steps", 2016)
            ),
            alpha_funding_pressure_persistence_steps=int(
                cfg.candidate.get("alpha_funding_pressure_persistence_steps", 288)
            ),
            alpha_funding_pressure_enabled=bool(
                cfg.candidate.get("alpha_funding_pressure_enabled", True)
            ),
            alpha_vol_median_window_steps=int(
                cfg.candidate.get("alpha_vol_median_window_steps", 288)
            ),
            alpha_vol_rise_lookback_steps=int(
                cfg.candidate.get("alpha_vol_rise_lookback_steps", 12)
            ),
            alpha_vol_filter_floor=float(cfg.candidate.get("alpha_vol_filter_floor", 0.3)),
            alpha_trend_weight=float(cfg.candidate.get("alpha_trend_weight", 0.5)),
            alpha_carry_weight=float(cfg.candidate.get("alpha_carry_weight", 0.3)),
            alpha_vol_weight=float(cfg.candidate.get("alpha_vol_weight", 0.2)),
            alpha_mean_reversion_weight=float(
                cfg.candidate.get("alpha_mean_reversion_weight", 0.0)
            ),
            alpha_chop_weight=float(cfg.candidate.get("alpha_chop_weight", 0.0)),
            alpha_downside_volatility_weight=float(
                cfg.candidate.get("alpha_downside_volatility_weight", 0.0)
            ),
            alpha_skew_asymmetry_weight=float(
                cfg.candidate.get("alpha_skew_asymmetry_weight", 0.0)
            ),
            alpha_vol_risk_premia_weight=float(
                cfg.candidate.get("alpha_vol_risk_premia_weight", 0.0)
            ),
            alpha_funding_pressure_weight=float(
                cfg.candidate.get("alpha_funding_pressure_weight", 0.0)
            ),
            alpha_maturation_enabled=bool(cfg.candidate.get("alpha_maturation_enabled", False)),
            memory_penalty_weight=float(cfg.candidate.get("memory_penalty_weight", 0.5)),
            memory_lineage_glob=cfg.candidate.get(
                "memory_lineage_glob", "artifacts/*/base/candidate_amcs/lineage.jsonl"
            ),
            memory_similarity_threshold=float(cfg.candidate.get("memory_similarity_threshold", 0.55)),
            memory_top_k=int(cfg.candidate.get("memory_top_k", 5)),
            memory_prior_similarity_threshold=float(
                cfg.candidate.get("memory_prior_similarity_threshold", 0.55)
            ),
            memory_prior_failure_mode_blend=float(
                cfg.candidate.get("memory_prior_failure_mode_blend", 0.5)
            ),
            memory_prior_tail_penalty_scale=float(
                cfg.candidate.get("memory_prior_tail_penalty_scale", 0.45)
            ),
            memory_prior_irreversibility_scale=float(
                cfg.candidate.get("memory_prior_irreversibility_scale", 0.7)
            ),
            memory_prior_uncertainty_alpha=float(
                cfg.candidate.get("memory_prior_uncertainty_alpha", 0.5)
            ),
            memory_prior_mode_context_weight=float(
                cfg.candidate.get("memory_prior_mode_context_weight", 0.35)
            ),
            memory_prior_decay_weight_scale=float(
                cfg.candidate.get("memory_prior_decay_weight_scale", 0.25)
            ),
            v4_enable_memory_retrieval_priors=bool(
                cfg.candidate.get("v4_enable_memory_retrieval_priors", False)
            ),
            num_regimes=int(cfg.candidate.get("num_regimes", 5)),
            regime_temperature=float(cfg.candidate.get("regime_temperature", 2.0)),
            no_increase_uncertainty=float(cfg.immune.no_increase_uncertainty),
            capital_preservation_uncertainty=float(cfg.immune.capital_preservation_uncertainty),
            shadow_mode_uncertainty=float(cfg.immune.shadow_mode_uncertainty),
            immune_throttle_start=float(cfg.immune.throttle_start),
            immune_throttle_full=float(cfg.immune.throttle_full),
            repeated_tail_window=int(cfg.immune.repeated_tail_window),
            repeated_tail_count=int(cfg.immune.repeated_tail_count),
            rising_drawdown_window=int(cfg.immune.rising_drawdown_window),
            rising_drawdown_threshold=float(cfg.immune.rising_drawdown_threshold),
            extreme_novelty_threshold=float(cfg.immune.extreme_novelty_threshold),
            low_regime_confidence_threshold=float(cfg.immune.low_regime_confidence_threshold),
            quarantine_loss_threshold=float(cfg.immune.quarantine_loss_threshold),
            max_drawdown_pct=float(cfg.constitution.max_drawdown_pct),
            max_irreversible_prob=float(cfg.constitution.max_irreversible_prob),
            recovery_wounded_threshold=float(cfg.recovery.wounded_threshold),
            recovery_watermark=float(cfg.recovery.recovery_watermark),
            recovery_probation_delay_time=int(cfg.recovery.probation_delay_time),
            recovery_clean_time=int(cfg.recovery.recovery_clean_time),
            recovery_probation_exposure_scale=float(cfg.recovery.probation_exposure_scale),
            recovery_enabled=bool(cfg.recovery.enabled),
            recovery_max_drawdown_recovery_threshold=float(
                cfg.recovery.max_drawdown_recovery_threshold
            ),
            recovery_max_uncertainty=float(cfg.recovery.max_uncertainty),
            recovery_max_irreversibility=float(cfg.recovery.max_irreversibility),
            recovery_min_regime_confidence=float(cfg.recovery.min_regime_confidence),
            recovery_cooldown_steps=int(cfg.recovery.cooldown_steps),
            recovery_target_exposure_cap=float(cfg.recovery.target_exposure_cap),
            recovery_ramp_rate=float(cfg.recovery.ramp_rate),
            max_abs_exposure=float(cfg.constitution.max_abs_exposure),
            exploration_budget_enabled=bool(cfg.candidate.get("exploration_budget_enabled", False)),
            exploration_max_exposure=float(cfg.candidate.get("exploration_max_exposure", 0.08)),
            exploration_u_low=float(cfg.candidate.get("exploration_u_low", 0.12)),
            exploration_min_regime_confidence=float(
                cfg.candidate.get("exploration_min_regime_confidence", 0.65)
            ),
            exploration_max_irreversibility=float(
                cfg.candidate.get("exploration_max_irreversibility", 0.12)
            ),
            exploration_require_nominal_immune=bool(
                cfg.candidate.get("exploration_require_nominal_immune", True)
            ),
            exploration_revoke_on_immune_trigger=bool(
                cfg.candidate.get("exploration_revoke_on_immune_trigger", True)
            ),
            exploration_single_shot=bool(cfg.candidate.get("exploration_single_shot", True)),
            v4_enable_hierarchy_trajectory=bool(
                cfg.candidate.get("v4_enable_hierarchy_trajectory", False)
            ),
            trajectory_horizon=int(cfg.candidate.get("trajectory_horizon", 6)),
            trajectory_smooth_factor=float(cfg.candidate.get("trajectory_smooth_factor", 0.65)),
            executor_pause_liquidity=float(cfg.candidate.get("executor_pause_liquidity", 0.9)),
            v4_enable_self_repair=bool(cfg.candidate.get("v4_enable_self_repair", False)),
            self_repair_package_path=cfg.candidate.get("self_repair_package_path"),
            v5_enable_failure_mode_differentiation=bool(
                cfg.candidate.get("v5_enable_failure_mode_differentiation", False)
            ),
            v5_enable_learning_value=bool(cfg.candidate.get("v5_enable_learning_value", False)),
            v5_enable_opportunity_cost=bool(cfg.candidate.get("v5_enable_opportunity_cost", False)),
            v5_enable_scar_decay=bool(cfg.candidate.get("v5_enable_scar_decay", False)),
            v5_disable_failure_modes=bool(cfg.candidate.get("v5_disable_failure_modes", False)),
            v5_disable_learning_value=bool(cfg.candidate.get("v5_disable_learning_value", False)),
            v5_disable_opportunity_cost=bool(cfg.candidate.get("v5_disable_opportunity_cost", False)),
            v5_disable_scar_decay=bool(cfg.candidate.get("v5_disable_scar_decay", False)),
            learning_value_beta=float(cfg.candidate.get("learning_value_beta", 0.12)),
            learning_value_safe_u=float(cfg.candidate.get("learning_value_safe_u", 0.45)),
            learning_value_safe_irreversibility=float(
                cfg.candidate.get("learning_value_safe_irreversibility", 0.15)
            ),
            opportunity_cost_weight=float(cfg.candidate.get("opportunity_cost_weight", 0.18)),
            calm_horizon_multiplier=int(cfg.candidate.get("calm_horizon_multiplier", 3)),
            scar_decay_lambda_time=float(cfg.candidate.get("scar_decay_lambda_time", 0.04)),
            scar_decay_lambda_heal=float(cfg.candidate.get("scar_decay_lambda_heal", 0.25)),
            scar_decay_min_weight=float(cfg.candidate.get("scar_decay_min_weight", 0.08)),
        )
    )

    scenario_dfs = {"base": df}
    if cfg.adversarial.get("enabled", False):
        for mult in cfg.adversarial.get("shock_multipliers", []):
            scenario_dfs[f"shock_x{mult}"] = _apply_synthetic_shocks(
                df=df,
                multiplier=float(mult),
                prob=float(cfg.adversarial.get("shock_prob", 0.01)),
                duration=int(cfg.adversarial.get("shock_duration_steps", 6)),
                seed=int(cfg.run.seed + int(mult * 100)),
            )

    base_outputs: dict[str, AgentRunArtifacts] = {}
    adversarial_summary: dict[str, dict] = {}

    for scenario_name, sdf in scenario_dfs.items():
        scenario_eval_df = sdf.iloc[warmup : len(sdf) - 1].reset_index(drop=True)
        events = detect_stress_events(
            market_df=scenario_eval_df,
            vol_percentile=cfg.evaluation.stress_vol_percentile,
            ret_percentile=cfg.evaluation.stress_return_percentile,
            drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
        )

        candidate_out = run_agent(
            agent=candidate if scenario_name == "base" else CandidateAMCSAgent(candidate.cfg),
            df=sdf,
            cfg=cfg,
            out_dir=run_dir,
            config_hash=config_hash,
            events=events,
            scenario_name=scenario_name,
        )

        baseline_out: dict[str, AgentRunArtifacts] = {}
        for name, baseline in baselines.items():
            baseline_agent = baseline if scenario_name == "base" else build_baseline_agents(cfg.baselines)[name]
            baseline_out[name] = run_agent(
                agent=baseline_agent,
                df=sdf,
                cfg=cfg,
                out_dir=run_dir,
                config_hash=config_hash,
                events=events,
                scenario_name=scenario_name,
            )

        if scenario_name == "base":
            base_outputs = {"candidate": candidate_out, **baseline_out}
            stress_events = events

        adversarial_summary[scenario_name] = {
            "candidate_max_drawdown": candidate_out.metrics["max_drawdown"],
            "candidate_derisk_lead": candidate_out.metrics["derisk_lead_time_mean"],
            "baseline_avg_max_drawdown": float(np.mean([o.metrics["max_drawdown"] for o in baseline_out.values()])),
            "event_count": len(events),
        }

    baseline_metrics = {k: v.metrics for k, v in base_outputs.items() if k != "candidate"}
    baseline_events = {k: v.event_metrics for k, v in base_outputs.items() if k != "candidate"}

    candidate_out = base_outputs["candidate"]
    pass_fail = compare_candidate_vs_baselines(
        candidate_metrics=candidate_out.metrics,
        candidate_events=candidate_out.event_metrics,
        baseline_metrics=baseline_metrics,
        baseline_events=baseline_events,
        pass_cfg=cfg.evaluation.pass_criteria.model_dump(mode="python"),
        bootstrap_samples=cfg.evaluation.bootstrap_samples,
    )

    dataset = dataset_summary(path=cfg.data.bars_path, df=raw_df).model_dump(mode="python")

    report_payload = {
        "run_id": run_dir.name,
        "config_hash": config_hash,
        "dataset": dataset,
        "stress_events": [e.__dict__ for e in stress_events],
        "candidate": {
            "name": candidate_out.name,
            "metrics": candidate_out.metrics,
            "lineage": candidate_out.lineage_path,
            "csv": candidate_out.csv_path,
            "plot": candidate_out.plot_path,
        },
        "baselines": {
            name: {
                "metrics": artifact.metrics,
                "lineage": artifact.lineage_path,
                "csv": artifact.csv_path,
                "plot": artifact.plot_path,
            }
            for name, artifact in base_outputs.items()
            if name != "candidate"
        },
        "adversarial": adversarial_summary,
        "pass_fail": pass_fail,
    }

    json_path = write_json_report(run_dir / "report.json", report_payload)
    md_path = write_markdown_report(run_dir / "report.md", report_payload)

    return {
        "run_id": run_dir.name,
        "json_report": json_path,
        "markdown_report": md_path,
        "candidate": EvaluationSummary(
            run_id=run_dir.name,
            agent_name=candidate_out.name,
            metrics=candidate_out.metrics,
            stress_events=[e.__dict__ for e in stress_events],
            lineage_path=candidate_out.lineage_path,
            artifacts={"csv": candidate_out.csv_path, "plot": candidate_out.plot_path},
        ).model_dump(mode="python"),
        "pass_fail": pass_fail,
    }
