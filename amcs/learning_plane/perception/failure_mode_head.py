"""Lightweight failure-mode inference from causal state features."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amcs.common.types import FailureModeLabel
from amcs.types.failure_modes import canonicalize_mode


@dataclass
class FailureModeInference:
    probabilities: dict[str, float]
    dominant_mode: str
    confidence: float


def _softmax(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    z = x - float(np.max(x))
    e = np.exp(z)
    return e / max(float(np.sum(e)), 1e-12)


class FailureModeHead:
    """Heuristic head that stays deterministic for live-plane replay."""

    def infer(
        self,
        latent: list[float],
        realized_vol: float,
        vol_of_vol: float,
        liquidity_proxy: float,
        trend_proxy: float,
        funding_rate: float,
        regime_transition_entropy: float,
    ) -> FailureModeInference:
        z = np.asarray(latent or [], dtype=float)
        z0 = float(z[0]) if z.size > 0 else 0.0
        z1 = float(z[1]) if z.size > 1 else 0.0

        vol = float(np.clip(realized_vol, 0.0, 1.0))
        vov = float(np.clip(vol_of_vol, 0.0, 1.0))
        liq = float(np.clip(liquidity_proxy, 0.0, 1.0))
        trend = float(trend_proxy)
        fund = float(abs(funding_rate))
        tr_entropy = float(np.clip(regime_transition_entropy, 0.0, 1.0))

        scores: dict[str, float] = {
            FailureModeLabel.VOL_SHOCK.value: 1.8 * vol + 2.2 * vov + 0.3 * abs(z1),
            FailureModeLabel.LIQUIDITY_CASCADE.value: 2.6 * liq + 0.7 * max(0.0, -trend) + 0.4 * vol,
            FailureModeLabel.FUNDING_SQUEEZE.value: 3.0 * fund + 0.8 * liq,
            FailureModeLabel.STRUCTURE_BREAK.value: 1.6 * tr_entropy + 0.3 * abs(z0) + 0.4 * vov,
            FailureModeLabel.GRINDDOWN.value: 1.5 * max(0.0, -trend) + 0.7 * (1.0 - vov) + 0.3 * vol,
            FailureModeLabel.WHIPSAW.value: 1.3 * vol + 0.9 * vov + 1.0 * max(0.0, 0.001 - abs(trend)),
            FailureModeLabel.UNKNOWN.value: 0.35,
        }

        labels = list(scores.keys())
        arr = np.array([scores[k] for k in labels], dtype=float)
        probs = _softmax(arr)

        prob_map = {canonicalize_mode(k): float(v) for k, v in zip(labels, probs, strict=False)}
        # Merge aliases if any map to same canonical mode.
        merged: dict[str, float] = {}
        for k, v in prob_map.items():
            merged[k] = merged.get(k, 0.0) + float(v)

        dominant = max(merged.items(), key=lambda kv: kv[1])[0]
        confidence = float(max(merged.values()))
        return FailureModeInference(
            probabilities=merged,
            dominant_mode=dominant,
            confidence=float(np.clip(confidence, 0.0, 1.0)),
        )
