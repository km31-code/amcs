"""Episode retrieval index for causal memory lookup."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from amcs.types.failure_modes import canonicalize_mode


DEFAULT_ACTIONS = ("increase", "maintain", "reduce", "flatten", "exploration_budget_increase")


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return float(default)


def _bucket_vol(v: float) -> str:
    if v >= 0.02:
        return "high"
    if v >= 0.008:
        return "mid"
    return "low"


def _bucket_liq(v: float) -> str:
    return "stressed" if v >= 0.55 else "tight"


def _bucket_trend(v: float) -> str:
    if v > 0.001:
        return "up"
    if v < -0.001:
        return "down"
    return "flat"


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    if a.size == 0 or b.size == 0:
        return 0.0
    dim = min(a.size, b.size)
    a = a[:dim]
    b = b[:dim]
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


@dataclass
class EpisodeQuery:
    regime_id: str
    embedding: list[float]
    vol_bucket: str
    liq_bucket: str
    trend_bucket: str


@dataclass
class RetrievalEpisode:
    episode_id: str
    start_ts: str
    end_ts: str
    regime_id: str
    embedding: list[float]
    vol_bucket: str
    liq_bucket: str
    trend_bucket: str
    stats: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievedEpisode:
    similarity: float
    episode: RetrievalEpisode
    age_days: float = 0.0
    safe_encounters: float = 0.0


class MemoryRetrievalIndex:
    """Index over historical episodes for seeded second-encounter behavior."""

    def __init__(self, episodes: list[RetrievalEpisode] | None = None) -> None:
        self.episodes = episodes or []

    @staticmethod
    def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        if "timestamp" in out.columns:
            out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
        else:
            out["timestamp"] = pd.RangeIndex(start=0, stop=len(out), step=1)

        for col, default in [
            ("regime_id", "UNKNOWN"),
            ("regime_confidence", 0.0),
            ("uncertainty", 0.0),
            ("realized_vol", 0.0),
            ("liquidity_proxy", 0.0),
            ("trend_proxy", 0.0),
            ("drawdown", 0.0),
            ("pnl_delta", 0.0),
            ("return_next", 0.0),
            ("irreversibility_probability", 0.0),
            ("immune_override", False),
            ("failure_mode_label", "UNKNOWN"),
        ]:
            if col not in out.columns:
                out[col] = default

        if "chosen_action" not in out.columns:
            out["chosen_action"] = "maintain"
        return out

    @classmethod
    def from_lineage_df(cls, df: pd.DataFrame, min_episode_len: int = 24) -> "MemoryRetrievalIndex":
        norm = cls._normalize_df(df)
        if norm.empty:
            return cls([])

        episodes: list[RetrievalEpisode] = []

        regime = norm["regime_id"].astype(str).to_numpy()
        boundaries = [0]
        for i in range(1, len(norm)):
            if regime[i] != regime[i - 1]:
                boundaries.append(i)
        boundaries.append(len(norm))

        eid = 0
        for s, e in zip(boundaries[:-1], boundaries[1:], strict=False):
            w = norm.iloc[s:e].copy()
            if len(w) < min_episode_len:
                continue

            rv = w["realized_vol"].astype(float)
            liq = w["liquidity_proxy"].astype(float)
            tr = w["trend_proxy"].astype(float)
            unc = w["uncertainty"].astype(float)
            reg_conf = w["regime_confidence"].astype(float)
            irr = w["irreversibility_probability"].astype(float)
            pnl = w["pnl_delta"].astype(float)
            dd = w["drawdown"].astype(float)
            ret = w["return_next"].astype(float)

            embedding = [
                float(rv.mean()),
                float(liq.mean()),
                float(tr.mean()),
                float(unc.mean()),
                float(reg_conf.mean()),
                float(dd.max()),
            ]

            action_counts = {a: 0 for a in DEFAULT_ACTIONS}
            action_tail_counts = {a: 0 for a in DEFAULT_ACTIONS}
            action_irr_counts = {a: 0 for a in DEFAULT_ACTIONS}
            mode_counts: dict[str, int] = {}
            ttf_by_mode: dict[str, list[float]] = {}
            mode_action_counts: dict[str, dict[str, float]] = {}
            mode_action_tail_counts: dict[str, dict[str, float]] = {}
            mode_action_irr_counts: dict[str, dict[str, float]] = {}

            for idx, row in w.reset_index(drop=True).iterrows():
                act = str(row.get("chosen_action", "maintain"))
                if act not in action_counts:
                    action_counts[act] = 0
                    action_tail_counts[act] = 0
                    action_irr_counts[act] = 0
                action_counts[act] += 1

                tail_hit = bool(_safe_float(row.get("pnl_delta", 0.0)) < -0.01 or _safe_float(row.get("drawdown", 0.0)) >= 0.08)
                if tail_hit:
                    action_tail_counts[act] += 1

                irr_hit = bool(_safe_float(row.get("irreversibility_probability", 0.0)) >= 0.35)
                if irr_hit:
                    action_irr_counts[act] += 1

                mode = canonicalize_mode(str(row.get("failure_mode_label", "UNKNOWN")))
                mode_counts[mode] = mode_counts.get(mode, 0) + 1
                mac = mode_action_counts.setdefault(mode, {})
                mat = mode_action_tail_counts.setdefault(mode, {})
                mai = mode_action_irr_counts.setdefault(mode, {})
                mac[act] = float(mac.get(act, 0.0) + 1.0)
                if tail_hit:
                    mat[act] = float(mat.get(act, 0.0) + 1.0)
                if irr_hit:
                    mai[act] = float(mai.get(act, 0.0) + 1.0)
                if tail_hit:
                    ttf_by_mode.setdefault(mode, []).append(float(idx))

            total_modes = max(1, sum(mode_counts.values()))
            failure_mix = {k: float(v / total_modes) for k, v in mode_counts.items()}

            uncertainty_loss_corr = 0.0
            if len(unc) >= 10 and float(np.std(unc)) > 1e-12 and float(np.std(np.minimum(0.0, pnl) * -1.0)) > 1e-12:
                uncertainty_loss_corr = float(
                    np.clip(np.corrcoef(unc.to_numpy(dtype=float), (np.minimum(0.0, pnl.to_numpy(dtype=float)) * -1.0))[0, 1], -1.0, 1.0)
                )

            ttf_summary = {
                mode: {
                    "mean": float(np.mean(vals)),
                    "p50": float(np.median(vals)),
                }
                for mode, vals in ttf_by_mode.items()
                if vals
            }

            stats = {
                "n_steps": int(len(w)),
                "mean_uncertainty": float(unc.mean()),
                "max_drawdown": float(dd.max()),
                "tail_event_rate": float(np.mean((pnl < -0.01) | (dd >= 0.08))),
                "irreversibility_rate": float(np.mean(irr >= 0.35)),
                "immune_intervention_rate": float(np.mean(w["immune_override"].astype(bool))),
                "uncertainty_loss_correlation": uncertainty_loss_corr,
                "failure_mode_mix": failure_mix,
                "time_to_failure_by_mode": ttf_summary,
                "action_counts": action_counts,
                "action_tail_counts": action_tail_counts,
                "action_irreversibility_counts": action_irr_counts,
                "mode_action_counts": mode_action_counts,
                "mode_action_tail_counts": mode_action_tail_counts,
                "mode_action_irreversibility_counts": mode_action_irr_counts,
                "dominant_mode": max(failure_mix.items(), key=lambda kv: kv[1])[0] if failure_mix else "UNKNOWN",
                "benign_episode": bool(
                    (float(np.max(dd)) < 0.05)
                    and (float(np.mean((pnl < -0.01) | (dd >= 0.08))) < 0.05)
                    and (float(np.mean(irr >= 0.35)) < 0.2)
                ),
                "mean_return": float(ret.mean()),
            }

            start_ts = str(w["timestamp"].iloc[0])
            end_ts = str(w["timestamp"].iloc[-1])
            avg_vol = float(rv.mean())
            avg_liq = float(liq.mean())
            avg_tr = float(tr.mean())

            episodes.append(
                RetrievalEpisode(
                    episode_id=f"ep_{eid:05d}",
                    start_ts=start_ts,
                    end_ts=end_ts,
                    regime_id=str(w["regime_id"].iloc[0]),
                    embedding=embedding,
                    vol_bucket=_bucket_vol(avg_vol),
                    liq_bucket=_bucket_liq(avg_liq),
                    trend_bucket=_bucket_trend(avg_tr),
                    stats=stats,
                )
            )
            eid += 1

        # Contextualization helper: count prior benign encounters in similar context.
        benign_history: dict[tuple[str, str], int] = {}
        for ep in episodes:
            mode = str(ep.stats.get("dominant_mode", "UNKNOWN"))
            key = (str(ep.regime_id), mode)
            ep.stats["safe_encounters"] = int(benign_history.get(key, 0))
            if bool(ep.stats.get("benign_episode", False)):
                benign_history[key] = int(benign_history.get(key, 0)) + 1

        return cls(episodes)

    @classmethod
    def from_lineage_path(cls, path: str | Path, min_episode_len: int = 24) -> "MemoryRetrievalIndex":
        p = Path(path)
        if not p.exists():
            return cls([])

        rows: list[dict[str, Any]] = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                raw = json.loads(line)
                derived = raw.get("derived", {}) or {}
                out = raw.get("outcome", {}) or {}
                risk = raw.get("risk_metrics", {}) or {}
                dc = raw.get("decision_context", {}) or {}
                regime = raw.get("regime_state", {}) or {}
                rows.append(
                    {
                        "timestamp": raw.get("timestamp"),
                        "regime_id": regime.get("regime_id", "UNKNOWN"),
                        "regime_confidence": regime.get("confidence", 0.0),
                        "uncertainty": raw.get("uncertainty", 0.0),
                        "realized_vol": derived.get("realized_vol", 0.0),
                        "liquidity_proxy": derived.get("liquidity_proxy", 0.0),
                        "trend_proxy": derived.get("trend_proxy", 0.0),
                        "drawdown": out.get("drawdown", risk.get("drawdown", 0.0)),
                        "pnl_delta": out.get("pnl_delta", 0.0),
                        "return_next": out.get("return_next", 0.0),
                        "irreversibility_probability": dc.get(
                            "irreversibility_probability",
                            raw.get("irreversibility_probability", 0.0),
                        ),
                        "immune_override": bool(raw.get("flags", {}).get("immune_intervention", False)),
                        "failure_mode_label": dc.get("predicted_failure_mode", "UNKNOWN"),
                        "chosen_action": dc.get("chosen_action", "maintain"),
                    }
                )
        return cls.from_lineage_df(pd.DataFrame(rows), min_episode_len=min_episode_len)

    def query_from_row(self, row: dict[str, Any]) -> EpisodeQuery:
        reg = str(row.get("regime_id", "UNKNOWN"))
        embedding = [
            _safe_float(row.get("realized_vol", 0.0)),
            _safe_float(row.get("liquidity_proxy", 0.0)),
            _safe_float(row.get("trend_proxy", 0.0)),
            _safe_float(row.get("uncertainty", 0.0)),
            _safe_float(row.get("regime_confidence", 0.0)),
            _safe_float(row.get("drawdown", 0.0)),
        ]
        return EpisodeQuery(
            regime_id=reg,
            embedding=embedding,
            vol_bucket=_bucket_vol(_safe_float(row.get("realized_vol", 0.0))),
            liq_bucket=_bucket_liq(_safe_float(row.get("liquidity_proxy", 0.0))),
            trend_bucket=_bucket_trend(_safe_float(row.get("trend_proxy", 0.0))),
        )

    def similarity(self, query: EpisodeQuery, episode: RetrievalEpisode) -> float:
        regime_match = 1.0 if query.regime_id == episode.regime_id else 0.0
        emb_sim = 0.5 * (_cosine(np.array(query.embedding, dtype=float), np.array(episode.embedding, dtype=float)) + 1.0)

        bucket_match = 0.0
        bucket_match += 1.0 if query.vol_bucket == episode.vol_bucket else 0.0
        bucket_match += 1.0 if query.liq_bucket == episode.liq_bucket else 0.0
        bucket_match += 1.0 if query.trend_bucket == episode.trend_bucket else 0.0
        bucket_match /= 3.0

        score = 0.4 * regime_match + 0.4 * emb_sim + 0.2 * bucket_match
        return float(np.clip(score, 0.0, 1.0))

    def retrieve(
        self,
        query: EpisodeQuery,
        top_k: int = 5,
        as_of_ts: str | pd.Timestamp | None = None,
    ) -> list[RetrievedEpisode]:
        cutoff = pd.to_datetime(as_of_ts, utc=True) if as_of_ts is not None else None
        scored: list[RetrievedEpisode] = []
        for ep in self.episodes:
            ep_end = pd.to_datetime(ep.end_ts, utc=True)
            if cutoff is not None and ep_end >= cutoff:
                continue
            age_days = 0.0
            if cutoff is not None:
                age_days = float(max(0.0, (cutoff - ep_end).total_seconds() / 86400.0))
            scored.append(
                RetrievedEpisode(
                    similarity=self.similarity(query, ep),
                    episode=ep,
                    age_days=age_days,
                    safe_encounters=float(ep.stats.get("safe_encounters", 0.0)),
                )
            )
        scored.sort(key=lambda x: x.similarity, reverse=True)
        return scored[: max(1, int(top_k))]

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_count": len(self.episodes),
            "episodes": [
                {
                    "episode_id": ep.episode_id,
                    "start_ts": ep.start_ts,
                    "end_ts": ep.end_ts,
                    "regime_id": ep.regime_id,
                    "vol_bucket": ep.vol_bucket,
                    "liq_bucket": ep.liq_bucket,
                    "trend_bucket": ep.trend_bucket,
                    "stats": ep.stats,
                }
                for ep in self.episodes
            ],
        }
