"""Build focused self-repair datasets from mined episodes."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from amcs.learning_plane.self_repair.miner import NearDeathEpisode


def _window_indices(start: int, end: int, length: int, pad: int) -> tuple[int, int]:
    s = max(0, int(start) - pad)
    e = min(length - 1, int(end) + pad)
    return s, e


def build_self_repair_dataset(
    lineage_df: pd.DataFrame,
    episodes: list[NearDeathEpisode],
    context_pad: int = 24,
) -> pd.DataFrame:
    if lineage_df.empty or not episodes:
        return pd.DataFrame()

    n = len(lineage_df)
    rows: list[dict[str, Any]] = []

    for ev in episodes:
        s, e = _window_indices(ev.start_idx, ev.end_idx, n, context_pad)
        w = lineage_df.iloc[s : e + 1].copy()

        for _, r in w.iterrows():
            tail_label = float((float(r.get("pnl_delta", 0.0)) < -0.01) or (float(r.get("drawdown", 0.0)) >= 0.08))
            mode_col = r.get("failure_mode_label", r.get("predicted_failure_mode", "UNKNOWN"))
            realized_mode = str(mode_col) if tail_label > 0 else "UNKNOWN"

            rows.append(
                {
                    "timestamp": r.get("timestamp"),
                    "event_start_ts": ev.start_ts,
                    "event_end_ts": ev.end_ts,
                    "regime_id": str(r.get("regime_id", "UNKNOWN")),
                    "regime_confidence": float(r.get("regime_confidence", 0.0)),
                    "uncertainty": float(r.get("uncertainty", 0.0)),
                    "realized_vol": float(r.get("realized_vol", 0.0)),
                    "liquidity_proxy": float(r.get("liquidity_proxy", 0.0)),
                    "trend_proxy": float(r.get("trend_proxy", 0.0)),
                    "drawdown": float(r.get("drawdown", 0.0)),
                    "chosen_action": str(r.get("chosen_action", "maintain")),
                    "pred_tail_prob": float(r.get("chosen_tail_probability", 0.0)),
                    "pred_irreversibility": float(r.get("irreversibility_probability", 0.0)),
                    "pred_failure_mode": str(r.get("failure_mode_label", r.get("predicted_failure_mode", "UNKNOWN"))),
                    "immune_intervention": float(r.get("immune_override", r.get("immune_intervention", 0.0))),
                    "realized_tail": tail_label,
                    "realized_failure_mode": realized_mode,
                }
            )

    ds = pd.DataFrame(rows)
    if ds.empty:
        return ds

    ds = ds.sort_values("timestamp").reset_index(drop=True)
    for col in [
        "regime_confidence",
        "uncertainty",
        "realized_vol",
        "liquidity_proxy",
        "trend_proxy",
        "drawdown",
        "pred_tail_prob",
        "pred_irreversibility",
        "immune_intervention",
        "realized_tail",
    ]:
        ds[col] = ds[col].astype(float)

    # Future-safe index for leakage checks.
    ds["row_id"] = np.arange(len(ds), dtype=int)
    return ds
