"""Immune-system detectors for novelty and calibration drift."""

from __future__ import annotations

from collections import deque

import numpy as np


class NoveltyDetector:
    """Online Mahalanobis-like novelty estimate with running moments."""

    def __init__(self, latent_dim: int, decay: float = 0.01) -> None:
        self.latent_dim = latent_dim
        self.decay = decay
        self.reference_mean = np.zeros(latent_dim, dtype=np.float32)
        self.reference_var = np.ones(latent_dim, dtype=np.float32)

    def score(self, latent: np.ndarray) -> float:
        delta = latent - self.reference_mean
        dist = np.sqrt(np.mean((delta**2) / np.clip(self.reference_var, 1e-6, None)))
        return float(np.clip(dist / 4.0, 0.0, 1.0))

    def update(self, latent: np.ndarray) -> float:
        delta = latent - self.reference_mean
        self.reference_mean = (1 - self.decay) * self.reference_mean + self.decay * latent
        self.reference_var = (1 - self.decay) * self.reference_var + self.decay * (delta**2)
        return self.score(latent)

    def state_dict(self) -> dict[str, object]:
        return {
            "latent_dim": int(self.latent_dim),
            "decay": float(self.decay),
            "reference_mean": self.reference_mean.astype(float).tolist(),
            "reference_var": self.reference_var.astype(float).tolist(),
        }

    def load_state_dict(self, payload: dict[str, object] | None) -> None:
        if not payload:
            return
        self.latent_dim = int(payload.get("latent_dim", self.latent_dim))
        self.decay = float(payload.get("decay", self.decay))
        mean = np.asarray(payload.get("reference_mean", self.reference_mean), dtype=np.float32)
        var = np.asarray(payload.get("reference_var", self.reference_var), dtype=np.float32)
        if mean.size != self.latent_dim:
            mean = np.resize(mean, self.latent_dim)
        if var.size != self.latent_dim:
            var = np.resize(var, self.latent_dim)
        self.reference_mean = mean
        self.reference_var = np.clip(var, 1e-12, None)


class CalibrationDriftTracker:
    """Tracks rolling calibration drift from normalized prediction errors."""

    def __init__(self, window: int = 256) -> None:
        self.window = window
        self.errors: deque[float] = deque(maxlen=window)
        self.current_drift: float = 0.0

    def update(self, predicted_mean: float, predicted_std: float, realized: float) -> float:
        z = abs(realized - predicted_mean) / max(predicted_std, 1e-6)
        self.errors.append(float(z))
        arr = np.array(self.errors, dtype=np.float32)
        # Drift is the extent to which normalized error exceeds calibrated expectation (~1).
        self.current_drift = float(np.clip(max(0.0, arr.mean() - 1.0) / 2.0, 0.0, 1.0))
        return self.current_drift

    def state_dict(self) -> dict[str, object]:
        return {
            "window": int(self.window),
            "errors": [float(x) for x in self.errors],
            "current_drift": float(self.current_drift),
        }

    def load_state_dict(self, payload: dict[str, object] | None) -> None:
        if not payload:
            return
        self.window = int(payload.get("window", self.window))
        errs = payload.get("errors", [])
        self.errors = deque((float(x) for x in errs), maxlen=max(1, self.window))
        self.current_drift = float(payload.get("current_drift", self.current_drift))
