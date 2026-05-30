"""Typed runtime config models."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class RunConfig(BaseModel):
    seed: int
    output_dir: str
    run_name_prefix: str
    schema_version: str


class DataConfig(BaseModel):
    market: str
    bars_path: str
    funding_path: str | None = None
    interval_minutes: int = Field(gt=0)
    synthetic_if_missing: bool = True
    synthetic_years: int = Field(default=3, ge=1)
    timezone: str = "UTC"


class FeaturesConfig(BaseModel):
    returns_windows: list[int]
    realized_vol_window: int
    vol_of_vol_window: int
    trend_fast_window: int
    trend_slow_window: int
    liquidity_window: int


class ConstitutionConfig(BaseModel):
    max_abs_exposure: float
    max_daily_loss_pct: float
    max_drawdown_pct: float
    max_irreversible_prob: float = 0.35
    drawdown_velocity_limit: float
    liquidity_danger_threshold: float
    novelty_emergency_threshold: float
    drift_emergency_threshold: float
    emergency_drawdown_rising_threshold: float
    shadow_mode_novelty_threshold: float


class EvaluationPassCriteria(BaseModel):
    min_event_win_rate: float
    min_uncertainty_auc: float
    max_churn_factor: float
    min_uncertainty_override_rate: float = 0.01
    min_immune_intervention_rate: float = 0.01
    min_memory_feedback_effect: float = 0.0
    require_tail_prob_beats_baseline: bool = True
    require_irreversible_beats_baseline: bool = True
    min_regime_behavior_change_score: float = 0.01
    min_learning_focus_effectiveness: float = 0.0
    min_memory_anticipation_gain: float = 0.0


class EvaluationConfig(BaseModel):
    train_fraction: float
    val_fraction: float
    bootstrap_samples: int
    stress_vol_percentile: float
    stress_return_percentile: float
    stress_drawdown_threshold: float
    stress_irr_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    derisk_exposure_threshold: float
    derisk_lookback_steps: int
    rerisk_exposure_epsilon: float = Field(default=0.005, ge=0.0, le=1.0)
    rerisk_k_consecutive: int = Field(default=6, ge=1)
    stress_end_cooldown_steps: int = Field(default=6, ge=0)
    safe_regime_conf_min: float = Field(default=0.60, ge=0.0, le=1.0)
    safe_irr_max: float = Field(default=0.15, ge=0.0, le=1.0)
    pass_criteria: EvaluationPassCriteria


class ImmuneConfig(BaseModel):
    novelty_window: int
    calibration_window: int
    throttle_start: float
    throttle_full: float
    drift_threshold: float
    no_increase_uncertainty: float = 0.75
    capital_preservation_uncertainty: float = 0.85
    shadow_mode_uncertainty: float = 0.96
    repeated_tail_window: int = 96
    repeated_tail_count: int = 3
    rising_drawdown_window: int = 12
    rising_drawdown_threshold: float = 0.01
    extreme_novelty_threshold: float = 0.95
    low_regime_confidence_threshold: float = 0.45
    quarantine_loss_threshold: float = 0.015


class RecoveryConfig(BaseModel):
    enabled: bool = False
    max_drawdown_recovery_threshold: float = Field(default=0.12, ge=0.0, le=1.0)
    max_uncertainty: float = Field(default=0.20, ge=0.0, le=1.0)
    max_irreversibility: float = Field(default=0.05, ge=0.0, le=1.0)
    min_regime_confidence: float = Field(default=0.60, ge=0.0, le=1.0)
    cooldown_steps: int = Field(default=500, ge=0)
    target_exposure_cap: float = Field(default=0.06, ge=0.0, le=1.0)
    ramp_rate: float = Field(default=0.002, ge=0.0, le=1.0)
    wounded_threshold: float = Field(default=0.08, ge=0.0, le=1.0)
    recovery_watermark: float = Field(default=0.05, ge=0.0, le=1.0)
    probation_delay_time: int = Field(default=96, ge=1)
    recovery_clean_time: int = Field(default=96, ge=1)
    probation_exposure_scale: float = Field(default=0.5, ge=0.0, le=1.0)


class AMCSConfig(BaseModel):
    run: RunConfig
    data: DataConfig
    features: FeaturesConfig
    constitution: ConstitutionConfig
    baselines: dict[str, dict[str, Any]]
    candidate: dict[str, Any]
    immune: ImmuneConfig
    recovery: RecoveryConfig = Field(default_factory=RecoveryConfig)
    evaluation: EvaluationConfig
    models: dict[str, dict[str, Any]]
    adversarial: dict[str, Any]
