"""Drawdown helpers."""

from __future__ import annotations


def compute_drawdown(equity: float, peak_equity: float) -> float:
    peak = max(peak_equity, 1e-12)
    return max(0.0, (peak - equity) / peak)
