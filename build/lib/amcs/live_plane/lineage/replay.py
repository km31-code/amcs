"""Deterministic replay from lineage logs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from amcs.live_plane.lineage.reader import read_all


def replay_equity_curve(path: str | Path) -> pd.DataFrame:
    rows = read_all(path)
    if not rows:
        return pd.DataFrame(columns=["timestamp", "equity", "drawdown"])

    replayed: list[dict] = []
    equity = float(rows[0]["risk_metrics"]["equity"])
    peak = equity
    for row in rows:
        outcome = row.get("outcome")
        if not outcome:
            continue
        equity += float(outcome["pnl_delta"])
        peak = max(peak, equity)
        drawdown = (peak - equity) / max(peak, 1e-12)
        replayed.append(
            {
                "timestamp": row["timestamp"],
                "equity": equity,
                "drawdown": drawdown,
                "logged_equity": float(outcome["equity"]),
                "logged_drawdown": float(outcome["drawdown"]),
            }
        )

    out = pd.DataFrame(replayed)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out = out.dropna(subset=["equity"]).reset_index(drop=True)
    return out
