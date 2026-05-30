"""Posture precedence and merging utilities."""

from __future__ import annotations

from amcs.common.types import Posture


_POSTURE_RANK = {
    Posture.RISK_ON: 0,
    Posture.CAUTIOUS: 1,
    Posture.RISK_OFF: 2,
    Posture.CAPITAL_PRESERVATION: 3,
    Posture.EMERGENCY: 4,
    Posture.SHADOW: 5,
}


def strictest_posture(*postures: Posture) -> Posture:
    """Returns the strictest posture from the input set."""

    return max(postures, key=lambda p: _POSTURE_RANK[p])
