"""Online risk metric updates."""

from __future__ import annotations

from dataclasses import dataclass

from amcs.common.types import InternalState
from amcs.live_plane.risk.drawdown import compute_drawdown


@dataclass
class RiskUpdate:
    internal: InternalState
    daily_loss_pct: float
    drawdown_velocity: float


def update_internal_state(
    internal: InternalState,
    timestamp,
    pnl_delta: float,
    new_exposure: float,
) -> RiskUpdate:
    prev_drawdown = internal.drawdown
    equity = max(1e-8, internal.equity + pnl_delta)
    peak = max(internal.peak_equity, equity)
    drawdown = compute_drawdown(equity, peak)

    day_start_equity = internal.day_start_equity
    if internal.timestamp is None or getattr(timestamp, "date", lambda: None)() != getattr(
        internal.timestamp, "date", lambda: None
    )():
        day_start_equity = internal.equity

    daily_loss_pct = max(0.0, (day_start_equity - equity) / max(day_start_equity, 1e-12))
    drawdown_velocity = max(0.0, drawdown - prev_drawdown)

    updated = InternalState(
        timestamp=timestamp,
        position=new_exposure,
        exposure=new_exposure,
        pnl=internal.pnl + pnl_delta,
        equity=equity,
        peak_equity=peak,
        drawdown=drawdown,
        risk_budget=internal.risk_budget,
        posture=internal.posture,
        kill_switch_engaged=internal.kill_switch_engaged,
        day_start_equity=day_start_equity,
    )
    return RiskUpdate(
        internal=updated,
        daily_loss_pct=daily_loss_pct,
        drawdown_velocity=drawdown_velocity,
    )
