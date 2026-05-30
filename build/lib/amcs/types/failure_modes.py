"""Failure-mode helpers used by perception, world-model, and memory."""

from __future__ import annotations

from amcs.common.types import FailureModeLabel


DEFAULT_FAILURE_MODES: tuple[str, ...] = tuple(m.value for m in FailureModeLabel)

# Higher numbers reflect stronger structural danger / irreversibility risk.
FAILURE_MODE_SEVERITY: dict[str, float] = {
    FailureModeLabel.VOL_SHOCK.value: 0.55,
    FailureModeLabel.VOL_SPIKE.value: 0.55,
    FailureModeLabel.LIQUIDITY_CASCADE.value: 1.00,
    FailureModeLabel.LIQUIDITY_CLIFF.value: 0.92,
    FailureModeLabel.CASCADE.value: 0.96,
    FailureModeLabel.FUNDING_SQUEEZE.value: 0.72,
    FailureModeLabel.STRUCTURE_BREAK.value: 0.68,
    FailureModeLabel.GRINDDOWN.value: 0.48,
    FailureModeLabel.SLOW_BLEED.value: 0.46,
    FailureModeLabel.WHIPSAW.value: 0.30,
    FailureModeLabel.UNKNOWN.value: 0.20,
}

HIGH_IRREVERSIBILITY_MODES = {
    FailureModeLabel.LIQUIDITY_CASCADE.value,
    FailureModeLabel.LIQUIDITY_CLIFF.value,
    FailureModeLabel.CASCADE.value,
    FailureModeLabel.FUNDING_SQUEEZE.value,
}


_CANONICAL_MAP: dict[str, str] = {
    FailureModeLabel.VOL_SPIKE.value: FailureModeLabel.VOL_SHOCK.value,
    FailureModeLabel.SLOW_BLEED.value: FailureModeLabel.GRINDDOWN.value,
    "CORRELATION_BREAKDOWN": FailureModeLabel.STRUCTURE_BREAK.value,
}


def canonicalize_mode(mode: str | FailureModeLabel | None) -> str:
    if isinstance(mode, FailureModeLabel):
        key = mode.value
    else:
        key = str(mode or FailureModeLabel.UNKNOWN.value)
    return _CANONICAL_MAP.get(key, key if key in DEFAULT_FAILURE_MODES else FailureModeLabel.UNKNOWN.value)


def is_high_irreversibility_mode(mode: str | FailureModeLabel | None) -> bool:
    return canonicalize_mode(mode) in HIGH_IRREVERSIBILITY_MODES
