"""Run v4 ablation matrix on identical stress windows."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from amcs.common.config import AMCSConfig
from amcs.common.utils import ensure_dir, hash_dict
from amcs.learning_plane.control.hierarchical.agent import CandidateAMCSAgent, CandidateRuntimeConfig
from amcs.learning_plane.evaluation.baselines import build_baseline_agents
from amcs.learning_plane.evaluation.harness import _derive_features, _load_market_df, _warmup_index, run_agent
from amcs.learning_plane.evaluation.metrics import StressEvent, detect_stress_events


@dataclass
class EvalWindow:
    window_id: str
    start_ts: pd.Timestamp
    end_ts: pd.Timestamp
    origin_start_ts: pd.Timestamp
    origin_end_ts: pd.Timestamp
    severity: float


def _candidate_cfg(cfg: AMCSConfig, overrides: dict[str, Any] | None = None) -> CandidateRuntimeConfig:
    c = dict(cfg.candidate)
    if overrides:
        c.update(overrides)
    return CandidateRuntimeConfig(
        latent_dim=int(c.get("latent_dim", 16)),
        signal_scale=float(c.get("controller_signal_scale", 4.0)),
        executor_max_step=float(c.get("controller_max_step", 0.25)),
        uncertainty_baseline=float(c.get("uncertainty_baseline", 0.2)),
        seed=int(cfg.run.seed),
        counterfactual_horizon=int(c.get("counterfactual_horizon", 12)),
        counterfactual_samples=int(c.get("counterfactual_samples", 32)),
        tail_drawdown_threshold=float(c.get("tail_drawdown_threshold", 0.04)),
        tail_risk_weight=float(c.get("tail_risk_weight", 1.0)),
        uncertainty_weight=float(c.get("uncertainty_weight", 0.8)),
        opportunity_weight=float(c.get("opportunity_weight", 0.35)),
        irreversibility_weight=float(c.get("irreversibility_weight", 1.2)),
        irreversible_prob_threshold=float(c.get("irreversible_prob_threshold", 0.35)),
        reversibility_floor=float(c.get("reversibility_floor", 0.4)),
        failure_mode_weights=c.get("failure_mode_weights"),
        u_critical=float(c.get("u_critical", 0.85)),
        min_confidence_to_increase=float(c.get("min_confidence_to_increase", 0.6)),
        uncertainty_decay_power=float(c.get("uncertainty_decay_power", 1.5)),
        alpha_enabled=bool(c.get("alpha_enabled", False)),
        alpha_trend_ema_slow_steps=int(c.get("alpha_trend_ema_slow_steps", 288)),
        alpha_trend_smoothing=float(c.get("alpha_trend_smoothing", 0.2)),
        alpha_carry_smoothing=float(c.get("alpha_carry_smoothing", 0.2)),
        alpha_mean_reversion_window_steps=int(c.get("alpha_mean_reversion_window_steps", 288)),
        alpha_chop_window_steps=int(c.get("alpha_chop_window_steps", 288)),
        alpha_downside_window_steps=int(c.get("alpha_downside_window_steps", 288)),
        alpha_downside_confidence_power=float(
            c.get("alpha_downside_confidence_power", 1.5)
        ),
        alpha_skew_window_steps=int(c.get("alpha_skew_window_steps", 288)),
        alpha_skew_asymmetry_enabled=bool(c.get("alpha_skew_asymmetry_enabled", True)),
        alpha_vol_risk_premia_enabled=bool(c.get("alpha_vol_risk_premia_enabled", True)),
        alpha_vol_risk_short_window_steps=int(
            c.get("alpha_vol_risk_short_window_steps", 288)
        ),
        alpha_vol_risk_long_window_steps=int(
            c.get("alpha_vol_risk_long_window_steps", 2016)
        ),
        alpha_funding_pressure_window_steps=int(
            c.get("alpha_funding_pressure_window_steps", 2016)
        ),
        alpha_funding_pressure_persistence_steps=int(
            c.get("alpha_funding_pressure_persistence_steps", 288)
        ),
        alpha_funding_pressure_enabled=bool(
            c.get("alpha_funding_pressure_enabled", True)
        ),
        alpha_vol_median_window_steps=int(c.get("alpha_vol_median_window_steps", 288)),
        alpha_vol_rise_lookback_steps=int(c.get("alpha_vol_rise_lookback_steps", 12)),
        alpha_vol_filter_floor=float(c.get("alpha_vol_filter_floor", 0.3)),
        alpha_trend_weight=float(c.get("alpha_trend_weight", 0.5)),
        alpha_carry_weight=float(c.get("alpha_carry_weight", 0.3)),
        alpha_vol_weight=float(c.get("alpha_vol_weight", 0.2)),
        alpha_mean_reversion_weight=float(c.get("alpha_mean_reversion_weight", 0.0)),
        alpha_chop_weight=float(c.get("alpha_chop_weight", 0.0)),
        alpha_downside_volatility_weight=float(
            c.get("alpha_downside_volatility_weight", 0.0)
        ),
        alpha_skew_asymmetry_weight=float(c.get("alpha_skew_asymmetry_weight", 0.0)),
        alpha_vol_risk_premia_weight=float(
            c.get("alpha_vol_risk_premia_weight", 0.0)
        ),
        alpha_funding_pressure_weight=float(
            c.get("alpha_funding_pressure_weight", 0.0)
        ),
        alpha_maturation_enabled=bool(c.get("alpha_maturation_enabled", False)),
        memory_penalty_weight=float(c.get("memory_penalty_weight", 0.5)),
        memory_lineage_glob=c.get("memory_lineage_glob"),
        memory_similarity_threshold=float(c.get("memory_similarity_threshold", 0.55)),
        memory_top_k=int(c.get("memory_top_k", 5)),
        memory_prior_similarity_threshold=float(c.get("memory_prior_similarity_threshold", 0.55)),
        memory_prior_failure_mode_blend=float(c.get("memory_prior_failure_mode_blend", 0.5)),
        memory_prior_tail_penalty_scale=float(c.get("memory_prior_tail_penalty_scale", 0.45)),
        memory_prior_irreversibility_scale=float(c.get("memory_prior_irreversibility_scale", 0.7)),
        memory_prior_uncertainty_alpha=float(c.get("memory_prior_uncertainty_alpha", 0.5)),
        memory_prior_mode_context_weight=float(c.get("memory_prior_mode_context_weight", 0.35)),
        memory_prior_decay_weight_scale=float(c.get("memory_prior_decay_weight_scale", 0.25)),
        v4_enable_memory_retrieval_priors=bool(c.get("v4_enable_memory_retrieval_priors", False)),
        num_regimes=int(c.get("num_regimes", 5)),
        regime_temperature=float(c.get("regime_temperature", 2.0)),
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
        exploration_budget_enabled=bool(c.get("exploration_budget_enabled", False)),
        exploration_max_exposure=float(c.get("exploration_max_exposure", 0.08)),
        exploration_u_low=float(c.get("exploration_u_low", 0.12)),
        exploration_min_regime_confidence=float(c.get("exploration_min_regime_confidence", 0.65)),
        exploration_max_irreversibility=float(c.get("exploration_max_irreversibility", 0.12)),
        exploration_require_nominal_immune=bool(c.get("exploration_require_nominal_immune", True)),
        exploration_revoke_on_immune_trigger=bool(c.get("exploration_revoke_on_immune_trigger", True)),
        exploration_single_shot=bool(c.get("exploration_single_shot", True)),
        v4_enable_hierarchy_trajectory=bool(c.get("v4_enable_hierarchy_trajectory", False)),
        trajectory_horizon=int(c.get("trajectory_horizon", 6)),
        trajectory_smooth_factor=float(c.get("trajectory_smooth_factor", 0.65)),
        executor_pause_liquidity=float(c.get("executor_pause_liquidity", 0.9)),
        v4_enable_self_repair=bool(c.get("v4_enable_self_repair", False)),
        self_repair_package_path=c.get("self_repair_package_path"),
        v5_enable_failure_mode_differentiation=bool(
            c.get("v5_enable_failure_mode_differentiation", False)
        ),
        v5_enable_learning_value=bool(c.get("v5_enable_learning_value", False)),
        v5_enable_opportunity_cost=bool(c.get("v5_enable_opportunity_cost", False)),
        v5_enable_scar_decay=bool(c.get("v5_enable_scar_decay", False)),
        v5_disable_failure_modes=bool(c.get("v5_disable_failure_modes", False)),
        v5_disable_learning_value=bool(c.get("v5_disable_learning_value", False)),
        v5_disable_opportunity_cost=bool(c.get("v5_disable_opportunity_cost", False)),
        v5_disable_scar_decay=bool(c.get("v5_disable_scar_decay", False)),
        learning_value_beta=float(c.get("learning_value_beta", 0.12)),
        learning_value_safe_u=float(c.get("learning_value_safe_u", 0.45)),
        learning_value_safe_irreversibility=float(
            c.get("learning_value_safe_irreversibility", 0.15)
        ),
        opportunity_cost_weight=float(c.get("opportunity_cost_weight", 0.18)),
        calm_horizon_multiplier=int(c.get("calm_horizon_multiplier", 3)),
        scar_decay_lambda_time=float(c.get("scar_decay_lambda_time", 0.04)),
        scar_decay_lambda_heal=float(c.get("scar_decay_lambda_heal", 0.25)),
        scar_decay_min_weight=float(c.get("scar_decay_min_weight", 0.08)),
    )


def select_eval_windows(cfg: AMCSConfig, top_n: int = 5) -> tuple[pd.DataFrame, list[EvalWindow]]:
    raw = _load_market_df(cfg)
    df = _derive_features(raw, cfg)
    warmup = _warmup_index(cfg)
    eval_df = df.iloc[warmup : len(df) - 1].reset_index(drop=True)

    events = detect_stress_events(
        eval_df,
        vol_percentile=cfg.evaluation.stress_vol_percentile,
        ret_percentile=cfg.evaluation.stress_return_percentile,
        drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
    )
    events = sorted(events, key=lambda x: x.severity, reverse=True)

    windows: list[EvalWindow] = []
    selected: list[pd.Timestamp] = []
    for ev in events:
        s = pd.to_datetime(ev.start_ts, utc=True)
        if any(abs((s - x).total_seconds()) < 7 * 24 * 3600 for x in selected):
            continue
        selected.append(s)

        os = pd.to_datetime(ev.start_ts, utc=True)
        oe = pd.to_datetime(ev.end_ts, utc=True)
        windows.append(
            EvalWindow(
                window_id=f"event_{len(windows) + 1}",
                start_ts=os - pd.Timedelta(hours=24),
                end_ts=oe + pd.Timedelta(hours=48),
                origin_start_ts=os,
                origin_end_ts=oe,
                severity=float(ev.severity),
            )
        )
        if len(windows) >= max(1, int(top_n)):
            break

    return df, windows


def _slice_df(df: pd.DataFrame, window: EvalWindow) -> pd.DataFrame:
    w = df[(df["timestamp"] >= window.start_ts) & (df["timestamp"] <= window.end_ts)].copy()
    return w.reset_index(drop=True)


def _events_for_slice(cfg: AMCSConfig, slice_df: pd.DataFrame) -> list[StressEvent]:
    warmup = _warmup_index(cfg)
    if len(slice_df) <= warmup + 2:
        return []
    eval_df = slice_df.iloc[warmup : len(slice_df) - 1].reset_index(drop=True)
    return detect_stress_events(
        eval_df,
        vol_percentile=cfg.evaluation.stress_vol_percentile,
        ret_percentile=cfg.evaluation.stress_return_percentile,
        drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
    )


def run_ablation_matrix(
    cfg: AMCSConfig,
    out_dir: str | Path,
    windows: list[EvalWindow],
    self_repair_package_path: str | None = None,
    memory_lineage_glob: str | None = None,
) -> dict[str, Any]:
    out_root = ensure_dir(out_dir)
    df, _ = select_eval_windows(cfg, top_n=max(1, len(windows)))
    config_hash = hash_dict(cfg.model_dump(mode="python"))

    matrix_rows: list[dict[str, Any]] = []

    for window in windows:
        slice_df = _slice_df(df, window)
        events = _events_for_slice(cfg, slice_df)

        scenario = f"window_{window.window_id}"
        scenario_root = ensure_dir(out_root / scenario)

        baselines = build_baseline_agents(cfg.baselines)
        for bname, bagent in baselines.items():
            bout = run_agent(
                agent=bagent,
                df=slice_df,
                cfg=cfg,
                out_dir=out_root,
                config_hash=config_hash,
                events=events,
                scenario_name=scenario,
            )
            matrix_rows.append(
                {
                    "window_id": window.window_id,
                    "agent": bname,
                    **bout.metrics,
                }
            )

        v4_base = {
            "v4_enable_memory_retrieval_priors": True,
            "v4_enable_hierarchy_trajectory": True,
            "v4_enable_self_repair": bool(self_repair_package_path),
            "self_repair_package_path": self_repair_package_path,
            "memory_lineage_glob": memory_lineage_glob,
        }

        variants = {
            "v3_amcs": {
                "v4_enable_memory_retrieval_priors": False,
                "v4_enable_hierarchy_trajectory": False,
                "v4_enable_self_repair": False,
                "self_repair_package_path": None,
                "memory_lineage_glob": None,
            },
            "v4_amcs": v4_base,
            "v4_no_memory_priors": {
                **v4_base,
                "v4_enable_memory_retrieval_priors": False,
            },
            "v4_no_hierarchy_trajectory": {
                **v4_base,
                "v4_enable_hierarchy_trajectory": False,
            },
            "v4_no_self_repair": {
                **v4_base,
                "v4_enable_self_repair": False,
                "self_repair_package_path": None,
            },
        }

        for vname, overrides in variants.items():
            agent = CandidateAMCSAgent(_candidate_cfg(cfg, overrides=overrides))
            agent.name = vname
            out = run_agent(
                agent=agent,
                df=slice_df,
                cfg=cfg,
                out_dir=out_root,
                config_hash=config_hash,
                events=events,
                scenario_name=scenario,
            )
            matrix_rows.append(
                {
                    "window_id": window.window_id,
                    "agent": vname,
                    **out.metrics,
                }
            )

    if matrix_rows:
        matrix_df = pd.DataFrame(matrix_rows)
    else:
        matrix_df = pd.DataFrame(
            columns=[
                "window_id",
                "agent",
                "max_drawdown",
                "derisk_lead_time_mean",
                "rerisk_time_mean",
                "exposure_churn",
                "cost_per_churn",
                "tail_loss_probability",
            ]
        )
    matrix_path = out_root / "ablation_matrix.csv"
    matrix_df.to_csv(matrix_path, index=False)

    by_window = []
    if not matrix_df.empty:
        for wid, g in matrix_df.groupby("window_id"):
            by_window.append(
                {
                    "window_id": wid,
                    "agents": sorted(g["agent"].astype(str).tolist()),
                    "v4_vs_v3_drawdown_delta": float(
                        (g[g["agent"] == "v3_amcs"]["max_drawdown"].iloc[0] - g[g["agent"] == "v4_amcs"]["max_drawdown"].iloc[0])
                        if (g["agent"] == "v3_amcs").any() and (g["agent"] == "v4_amcs").any()
                        else 0.0
                    ),
                }
            )

    return {
        "ablation_matrix_path": str(matrix_path),
        "rows": int(len(matrix_df)),
        "windows": [w.__dict__ for w in windows],
        "summary": by_window,
    }
