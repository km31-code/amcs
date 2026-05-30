"""Kill switch utilities."""

from __future__ import annotations


def should_kill_switch(
    drawdown: float,
    max_drawdown_pct: float,
    already_engaged: bool,
) -> bool:
    if already_engaged:
        return True
    return drawdown >= max_drawdown_pct
