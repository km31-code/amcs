"""CLI: run one agent on a bounded window using the existing harness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from amcs.config.load import load_config
from amcs.common.config import AMCSConfig
from amcs.common.logging import get_logger
from amcs.common.utils import ensure_dir, hash_dict, set_global_seed
from amcs.learning_plane.control.hierarchical.agent import CandidateAMCSAgent, CandidateRuntimeConfig
from amcs.learning_plane.evaluation.baselines import build_baseline_agents
from amcs.learning_plane.evaluation.harness import _derive_features, _load_market_df, _warmup_index, run_agent
from amcs.learning_plane.evaluation.metrics import detect_stress_events


LOGGER = get_logger(__name__)

SUPPORTED_AGENTS = {
    "candidate_amcs",
    "baseline_vol_target",
    "baseline_drawdown_rule",
    "baseline_trend_confirm",
}


def _build_candidate(cfg: AMCSConfig) -> CandidateAMCSAgent:
    return CandidateAMCSAgent(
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
            memory_penalty_weight=float(cfg.candidate.get("memory_penalty_weight", 0.5)),
            memory_lineage_glob=cfg.candidate.get("memory_lineage_glob"),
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one agent on a window config")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--agent", required=True, help="Agent name to run")
    parser.add_argument("--out-dir", required=True, help="Output directory for this window run")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.agent not in SUPPORTED_AGENTS:
        raise ValueError(f"Unsupported agent: {args.agent}")

    loaded = load_config(args.config, require_recovery=True)
    cfg = loaded.cfg
    set_global_seed(cfg.run.seed)
    out_dir = ensure_dir(Path(args.out_dir))
    config_hash = hash_dict(cfg.model_dump(mode="python"))

    snap = out_dir / "config_snapshot.json"
    if not snap.exists():
        snap.write_text(json.dumps(loaded.snapshot, indent=2), encoding="utf-8")

    df = _derive_features(_load_market_df(cfg), cfg)
    warmup = _warmup_index(cfg)
    eval_df = df.iloc[warmup : len(df) - 1].reset_index(drop=True)
    events = detect_stress_events(
        eval_df,
        vol_percentile=cfg.evaluation.stress_vol_percentile,
        ret_percentile=cfg.evaluation.stress_return_percentile,
        drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
    )

    if args.agent == "candidate_amcs":
        agent = _build_candidate(cfg)
    else:
        agent = build_baseline_agents(cfg.baselines)[args.agent]

    out = run_agent(
        agent=agent,
        df=df,
        cfg=cfg,
        out_dir=out_dir,
        config_hash=config_hash,
        events=events,
        scenario_name="base",
    )

    metrics_path = out_dir / "agent_metrics.json"
    payload = {}
    if metrics_path.exists():
        payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    payload[args.agent] = {
        "metrics": out.metrics,
        "event_metrics": out.event_metrics,
        "lineage": out.lineage_path,
        "csv": out.csv_path,
        "plot": out.plot_path,
    }
    metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    LOGGER.info("Completed %s -> %s", args.agent, out_dir)
    LOGGER.info("Lineage: %s", out.lineage_path)


if __name__ == "__main__":
    main()
