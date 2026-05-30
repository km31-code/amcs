"""Lineage schema constants."""

from __future__ import annotations

REQUIRED_LINEAGE_FIELDS = {
    "schema_version",
    "t",
    "observation_id",
    "timestamp",
    "observation",
    "derived",
    "uncertainty",
    "candidate_action",
    "candidate_actions_considered",
    "future_simulation_summary",
    "failure_modes_considered",
    "irreversibility_probability",
    "memory_prior_adjustments",
    "regime_state",
    "immune_directive",
    "learning_directive",
    "learning_response",
    "decision_context",
    "constitution_decision",
    "risk_metrics",
    "outcome",
    "flags",
    "config_hash",
}
