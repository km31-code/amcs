"""Hierarchical tactician: target and trajectory planning under risk budget."""

from __future__ import annotations

import math

from amcs.common.math import safe_clip
from amcs.common.types import Posture


class Tactician:
    """Produces target exposure and trajectory under allocator constraints."""

    def __init__(self, signal_scale: float = 3.0, trajectory_horizon: int = 6, smooth_factor: float = 0.65) -> None:
        self.signal_scale = signal_scale
        self.trajectory_horizon = max(2, int(trajectory_horizon))
        self.smooth_factor = float(safe_clip(smooth_factor, 0.05, 0.95))

    def plan(
        self,
        latent: list[float],
        uncertainty: float,
        risk_budget: float,
        trend_proxy: float,
    ) -> tuple[float, float, Posture]:
        latent_signal = latent[0] if latent else 0.0
        signal = 0.6 * trend_proxy + 0.4 * latent_signal
        raw = math.tanh(self.signal_scale * signal)
        target = safe_clip(raw * risk_budget * (1.0 - 0.5 * uncertainty), -1.0, 1.0)

        urgency = safe_clip(abs(signal) * (1.0 + uncertainty), 0.0, 1.0)
        if risk_budget < 0.2:
            posture = Posture.RISK_OFF
        elif uncertainty > 0.55:
            posture = Posture.CAUTIOUS
        else:
            posture = Posture.RISK_ON
        return target, urgency, posture

    def plan_trajectory(
        self,
        current_exposure: float,
        target_exposure: float,
        risk_budget: float,
        uncertainty: float,
        horizon: int | None = None,
    ) -> tuple[list[float], int]:
        """Return an exposure schedule and rebalance cadence.

        Cadence is slower in uncertain/low-budget regimes.
        """

        hz = max(2, int(horizon or self.trajectory_horizon))
        risk_slowdown = int(round(2.0 * (1.0 - float(safe_clip(risk_budget, 0.0, 1.0)))))
        unc_slowdown = int(round(3.0 * float(safe_clip(uncertainty, 0.0, 1.0))))
        cadence = int(max(1, 1 + risk_slowdown + unc_slowdown))

        path: list[float] = []
        x = float(current_exposure)
        tgt = float(safe_clip(target_exposure, -1.0, 1.0))
        for step in range(hz):
            progress = (step + 1) / hz
            blend = self.smooth_factor * progress
            x = (1.0 - blend) * x + blend * tgt
            path.append(float(safe_clip(x, -1.0, 1.0)))

        if path:
            path[-1] = tgt
        return path, cadence
