"""Exposure and cost proxy helpers."""

from __future__ import annotations


def transaction_cost_proxy(
    prev_exposure: float,
    next_exposure: float,
    spread: float,
    urgency: float,
) -> float:
    turnover = abs(next_exposure - prev_exposure)
    urgency_penalty = 1.0 + 1.5 * max(0.0, min(1.0, urgency))
    return turnover * max(0.0, spread) * urgency_penalty
