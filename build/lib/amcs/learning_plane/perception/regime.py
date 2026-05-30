"""Regime identity inference from latent state trajectories."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amcs.common.types import RegimeState


@dataclass
class RegimeInferencerConfig:
    latent_dim: int
    num_regimes: int = 5
    temperature: float = 2.0
    seed: int = 42


class RegimeInferencer:
    """Lightweight soft-clustering regime inferencer.

    v0 implementation uses fixed latent prototypes and soft assignments.
    """

    def __init__(self, cfg: RegimeInferencerConfig) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(cfg.seed)
        self.prototypes = rng.normal(0.0, 1.0, size=(cfg.num_regimes, cfg.latent_dim)).astype(np.float32)
        self.prev_probs: np.ndarray | None = None

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        x = x - np.max(x)
        e = np.exp(x)
        return e / np.clip(np.sum(e), 1e-12, None)

    def infer(self, z_t: list[float] | np.ndarray) -> RegimeState:
        z = np.asarray(z_t, dtype=np.float32)
        if z.size < self.cfg.latent_dim:
            z = np.pad(z, (0, self.cfg.latent_dim - z.size), mode="constant")
        else:
            z = z[: self.cfg.latent_dim]

        d = np.linalg.norm(self.prototypes - z[None, :], axis=1)
        logits = -d / max(self.cfg.temperature, 1e-6)
        probs = self._softmax(logits)

        idx = int(np.argmax(probs))
        confidence = float(np.clip(probs[idx], 0.0, 1.0))

        ent = float(-np.sum(probs * np.log(np.clip(probs, 1e-12, None))) / np.log(max(2, self.cfg.num_regimes)))
        if self.prev_probs is None:
            transition_entropy = ent
        else:
            drift = float(np.mean(np.abs(probs - self.prev_probs)))
            transition_entropy = float(np.clip(0.65 * ent + 0.35 * min(1.0, drift * 3.0), 0.0, 1.0))

        self.prev_probs = probs.copy()

        return RegimeState(
            regime_id=f"R{idx}",
            regime_embedding=probs.astype(float).tolist(),
            confidence=confidence,
            transition_entropy=transition_entropy,
        )

    def state_dict(self) -> dict[str, object]:
        return {
            "prototypes": self.prototypes.astype(float).tolist(),
            "prev_probs": None if self.prev_probs is None else self.prev_probs.astype(float).tolist(),
        }

    def load_state_dict(self, payload: dict[str, object] | None) -> None:
        if not payload:
            return
        raw_proto = np.asarray(payload.get("prototypes", self.prototypes), dtype=np.float32)
        expected_shape = (int(self.cfg.num_regimes), int(self.cfg.latent_dim))
        if raw_proto.shape != expected_shape:
            raw_proto = np.resize(raw_proto, expected_shape)
        self.prototypes = raw_proto
        raw_prev = payload.get("prev_probs")
        if raw_prev is None:
            self.prev_probs = None
        else:
            prev = np.asarray(raw_prev, dtype=np.float32)
            if prev.size != int(self.cfg.num_regimes):
                prev = np.resize(prev, int(self.cfg.num_regimes))
            total = float(np.sum(prev))
            self.prev_probs = prev / max(total, 1e-12)
