"""Core type contracts for AMCS modules."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
import math
from typing import Any

from pydantic import BaseModel, Field, field_validator


SCHEMA_VERSION = "3.0.0"


class Posture(str, Enum):
    """Risk posture for runtime decisions."""

    RISK_ON = "RISK_ON"
    CAUTIOUS = "CAUTIOUS"
    RISK_OFF = "RISK_OFF"
    CAPITAL_PRESERVATION = "CAPITAL_PRESERVATION"
    EMERGENCY = "EMERGENCY"
    SHADOW = "SHADOW"


class ActionName(str, Enum):
    """Discrete action labels used for counterfactual comparison."""

    INCREASE = "increase"
    MAINTAIN = "maintain"
    REDUCE = "reduce"
    FLATTEN = "flatten"


class FailureModeLabel(str, Enum):
    """Failure mode labels for counterfactual trajectory classification."""

    # v5 structural modes
    VOL_SHOCK = "VOL_SHOCK"
    LIQUIDITY_CASCADE = "LIQUIDITY_CASCADE"
    FUNDING_SQUEEZE = "FUNDING_SQUEEZE"
    STRUCTURE_BREAK = "STRUCTURE_BREAK"
    GRINDDOWN = "GRINDDOWN"
    WHIPSAW = "WHIPSAW"

    # Legacy labels kept for backward compatibility with v3/v4 artifacts/tests.
    SLOW_BLEED = "SLOW_BLEED"
    LIQUIDITY_CLIFF = "LIQUIDITY_CLIFF"
    VOL_SPIKE = "VOL_SPIKE"
    CASCADE = "CASCADE"
    UNKNOWN = "UNKNOWN"


class Observation(BaseModel):
    """Causal market observation at time t."""

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    funding_rate: float | None = None
    bid_ask_spread: float | None = None
    returns_1: float = 0.0
    returns_3: float = 0.0
    returns_12: float = 0.0
    realized_vol: float = 0.0
    vol_of_vol: float = 0.0
    liquidity_proxy: float = 0.0
    trend_proxy: float = 0.0


class InternalState(BaseModel):
    """System internal state carried through replay."""

    timestamp: datetime | None = None
    position: float = 0.0
    exposure: float = 0.0
    pnl: float = 0.0
    equity: float = 1.0
    peak_equity: float = 1.0
    drawdown: float = 0.0
    risk_budget: float = 1.0
    posture: Posture = Posture.CAUTIOUS
    kill_switch_engaged: bool = False
    day_start_equity: float = 1.0


class ActionProposal(BaseModel):
    """Action output by any controller before constitution constraints."""

    # Intentionally unconstrained: proposals may be out-of-range and must be
    # clamped/overridden by the constitution layer.
    target_exposure: float = 0.0
    urgency: float = Field(default=0.0, ge=0.0, le=1.0)
    posture: Posture = Posture.CAUTIOUS
    uncertainty: float = Field(default=0.5, ge=0.0, le=1.0)
    rationale: str | None = None

    @field_validator("target_exposure")
    @classmethod
    def _validate_target_exposure_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("target_exposure must be a finite number")
        return value


class ConstitutionDecision(BaseModel):
    """Post-constraint final action and control metadata."""

    final_target_exposure: float
    final_posture: Posture
    reason_codes: list[str] = Field(default_factory=list)
    overridden: bool = False
    kill_switch_engaged: bool = False
    shadow_mode: bool = False


class Outcome(BaseModel):
    """Realized outcome at t+1 from decision at t."""

    timestamp: datetime
    return_next: float
    pnl_delta: float
    cost_proxy: float
    equity: float
    drawdown: float


class ImmuneSignal(BaseModel):
    """Immune system state at time t."""

    novelty_score: float = Field(default=0.0, ge=0.0, le=1.0)
    calibration_drift: float = Field(default=0.0, ge=0.0, le=1.0)
    throttle: float = Field(default=1.0, ge=0.0, le=1.0)
    shadow_mode: bool = False
    allowed_actions: list[str] | None = None
    max_exposure: float | None = None
    posture_override: Posture | None = None
    explanation_code: str | None = None
    block_increase: bool = False
    uncertainty_critical: bool = False
    irreversibility_probability: float = Field(default=0.0, ge=0.0, le=1.0)
    regime_id: str | None = None
    regime_confidence: float | None = None
    regime_transition_entropy: float | None = None
    drawdown_state: str = "NORMAL"
    recovery_transition: str = ""
    recovery_event: bool = False
    learning_quarantine: bool = False
    diagnostics: list[str] = Field(default_factory=list)


class LineageRecord(BaseModel):
    """Append-only lineage record schema."""

    schema_version: str = SCHEMA_VERSION
    t: int
    observation_id: str
    timestamp: datetime
    observation: dict[str, Any]
    derived: dict[str, Any]
    latent_state: list[float] | None = None
    uncertainty: float
    candidate_action: dict[str, Any]
    candidate_actions_considered: list[dict[str, Any]] = Field(default_factory=list)
    future_simulation_summary: dict[str, Any] = Field(default_factory=dict)
    failure_modes_considered: dict[str, Any] = Field(default_factory=dict)
    irreversibility_probability: float = 0.0
    memory_prior_adjustments: dict[str, Any] = Field(default_factory=dict)
    regime_state: dict[str, Any] = Field(default_factory=dict)
    immune_directive: dict[str, Any] = Field(default_factory=dict)
    learning_directive: dict[str, Any] = Field(default_factory=dict)
    learning_response: dict[str, Any] = Field(default_factory=dict)
    decision_context: dict[str, Any] = Field(default_factory=dict)
    constitution_decision: dict[str, Any]
    risk_metrics: dict[str, Any]
    outcome: dict[str, Any] | None = None
    flags: dict[str, bool]
    config_hash: str

    @field_validator("schema_version")
    @classmethod
    def _validate_version(cls, value: str) -> str:
        if not value:
            raise ValueError("schema_version cannot be empty")
        return value


class EvaluationSummary(BaseModel):
    """Serialized summary returned by evaluation harness."""

    run_id: str
    agent_name: str
    metrics: dict[str, Any]
    stress_events: list[dict[str, Any]]
    lineage_path: str
    artifacts: dict[str, str]


class FutureTrajectory(BaseModel):
    """One sampled counterfactual trajectory."""

    returns_path: list[float] = Field(default_factory=list)
    vol_path: list[float] = Field(default_factory=list)
    liquidity_stress_path: list[float] = Field(default_factory=list)
    terminal_drawdown: float = 0.0
    tail_loss_indicator: bool = False
    failure_mode_label: FailureModeLabel = FailureModeLabel.UNKNOWN
    failure_mode_path: list[str] = Field(default_factory=list)
    failure_mode_mixture: dict[str, float] = Field(default_factory=dict)
    mode_change_steps: list[int] = Field(default_factory=list)
    time_to_failure: int | None = None
    reversibility_score: float = Field(default=1.0, ge=0.0, le=1.0)
    irreversibility_path: list[float] = Field(default_factory=list)


class RegimeState(BaseModel):
    """Regime identity inferred from latent dynamics."""

    regime_id: str
    regime_embedding: list[float] = Field(default_factory=list)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    transition_entropy: float = Field(default=0.0, ge=0.0, le=1.0)


class LearningDirective(BaseModel):
    """Immune-directed learning focus instruction for the learning plane."""

    priority_regimes_to_study: list[str] = Field(default_factory=list)
    actions_to_stress_test: list[ActionName] = Field(default_factory=list)
    data_windows_to_replay: list[str] = Field(default_factory=list)
    quarantine_flag: bool = False


@dataclass
class RecoveryDirective:
    """Post-damage recovery directive computed after immune evaluation."""

    recovery_active: bool
    target_exposure_cap: float
    ramp_rate: float
    learning_reenabled: bool
    reason_code: str


class ImmuneDirective(BaseModel):
    """Reflexive immune directive with authority over allocator outputs."""

    allowed_actions: list[ActionName] = Field(
        default_factory=lambda: [
            ActionName.INCREASE,
            ActionName.MAINTAIN,
            ActionName.REDUCE,
            ActionName.FLATTEN,
        ]
    )
    max_exposure: float = Field(default=1.0, ge=0.0, le=1.0)
    posture_override: Posture | None = None
    shadow_mode: bool = False
    explanation_code: str = "NONE"
    risk_budget_multiplier: float = Field(default=1.0, ge=0.0, le=1.0)
    block_increase: bool = False
    capital_preservation_triggered: bool = False
    capital_preservation_metric: float = Field(default=0.0, ge=0.0)
    capital_preservation_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    capital_preservation_throttle_applied: float = Field(default=1.0, ge=0.0, le=1.0)
    cp_predicate_expr: str = ""
    cp_predicate_value: bool = False
    cp_metric_used_name: str = ""
    drawdown_state: str = "NORMAL"
    recovery_transition: str = ""
    recovery_event: bool = False
    recovery_exploration_scale: float = Field(default=1.0, ge=0.0, le=1.0)
    recovery_uncertainty_multiplier: float = Field(default=1.0, ge=0.0)
    learning_directive: LearningDirective = Field(default_factory=LearningDirective)
