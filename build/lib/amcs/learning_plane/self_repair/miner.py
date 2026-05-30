"""Mine near-death episodes from lineage/timeseries outputs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class NearDeathEpisode:
    start_idx: int
    end_idx: int
    start_ts: str
    end_ts: str
    severity: float
    reasons: list[str]


def _contiguous(mask: np.ndarray) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    s = None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        elif not v and s is not None:
            out.append((s, i - 1))
            s = None
    if s is not None:
        out.append((s, len(mask) - 1))
    return out


def mine_near_death_events(df: pd.DataFrame, top_k: int = 5) -> list[NearDeathEpisode]:
    if df.empty:
        return []

    ts = pd.to_datetime(df["timestamp"], utc=True)
    dd = df.get("drawdown", pd.Series(np.zeros(len(df)))).astype(float).to_numpy()
    tail = df.get("chosen_tail_probability", pd.Series(np.zeros(len(df)))).astype(float).to_numpy()
    irr = df.get("irreversibility_probability", pd.Series(np.zeros(len(df)))).astype(float).to_numpy()
    immune = df.get("immune_intervention", pd.Series(np.zeros(len(df)))).astype(float).to_numpy()

    dd_cut = float(np.quantile(dd, 0.9)) if len(dd) else 0.0
    tail_cut = float(np.quantile(tail, 0.9)) if len(tail) else 0.0
    irr_cut = float(np.quantile(irr, 0.9)) if len(irr) else 0.0

    mask = (dd >= max(0.05, dd_cut)) | (tail >= max(0.25, tail_cut)) | (irr >= max(0.35, irr_cut)) | (immune > 0)

    eps: list[NearDeathEpisode] = []
    for s, e in _contiguous(mask):
        span = slice(s, e + 1)
        sev = float(0.5 * dd[span].max() + 0.3 * tail[span].mean() + 0.2 * irr[span].mean())
        reasons: list[str] = []
        if dd[span].max() >= max(0.05, dd_cut):
            reasons.append("drawdown")
        if tail[span].mean() >= max(0.25, tail_cut):
            reasons.append("tail_prob")
        if irr[span].mean() >= max(0.35, irr_cut):
            reasons.append("irreversibility")
        if immune[span].mean() > 0.0:
            reasons.append("immune_lockdown")

        eps.append(
            NearDeathEpisode(
                start_idx=int(s),
                end_idx=int(e),
                start_ts=str(ts.iloc[s]),
                end_ts=str(ts.iloc[e]),
                severity=sev,
                reasons=reasons,
            )
        )

    eps.sort(key=lambda x: x.severity, reverse=True)
    return eps[: max(1, int(top_k))]
