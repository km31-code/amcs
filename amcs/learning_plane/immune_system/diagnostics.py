"""Immune diagnostics helpers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ImmuneDiagnostic:
    timestamp: str
    novelty_score: float
    calibration_drift: float
    throttle: float
    shadow_mode: bool
    note: str
