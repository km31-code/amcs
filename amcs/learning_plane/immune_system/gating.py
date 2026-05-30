"""Risk gating logic based on immune signals."""

from __future__ import annotations


def throttle_from_immune(
    novelty: float,
    drift: float,
    start: float,
    full: float,
) -> float:
    score = max(novelty, drift)
    if score <= start:
        return 1.0
    if score >= full:
        return 0.0
    frac = (score - start) / max(1e-12, full - start)
    return max(0.0, 1.0 - frac)
