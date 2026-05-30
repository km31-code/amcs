"""Offline executor with pacing/pause under liquidity stress."""

from __future__ import annotations

from amcs.common.math import safe_clip


class Executor:
    """Converts tactical trajectory into executable exposure changes."""

    def __init__(self, max_step: float = 0.25, pause_liquidity: float = 0.9) -> None:
        self.max_step = max_step
        self.pause_liquidity = pause_liquidity
        self._tick = 0

    def execute_with_trace(
        self,
        current_exposure: float,
        target_exposure: float,
        urgency: float,
        trajectory: list[float] | None = None,
        liquidity_proxy: float = 0.0,
        max_exposure_cap: float = 1.0,
        cadence: int = 1,
    ) -> tuple[float, dict[str, float | bool | int]]:
        self._tick += 1
        cad = max(1, int(cadence))

        scheduled_target = float(target_exposure)
        if trajectory:
            scheduled_target = float(trajectory[0])

        if self._tick % cad != 0:
            return float(current_exposure), {
                "paused": False,
                "cadence_hold": True,
                "cadence": cad,
                "pace_factor": 0.0,
                "scheduled_target": scheduled_target,
                "step_cap": 0.0,
            }

        if liquidity_proxy >= self.pause_liquidity:
            return float(current_exposure), {
                "paused": True,
                "cadence_hold": False,
                "cadence": cad,
                "pace_factor": 0.0,
                "scheduled_target": scheduled_target,
                "step_cap": 0.0,
            }

        liq_stress = float(safe_clip((liquidity_proxy - 0.4) / 0.6, 0.0, 1.0))
        pace_factor = float(1.0 - 0.7 * liq_stress)

        step_cap = self.max_step * (0.35 + 0.65 * urgency) * pace_factor
        delta = safe_clip(scheduled_target - current_exposure, -step_cap, step_cap)

        next_exposure = safe_clip(current_exposure + delta, -max_exposure_cap, max_exposure_cap)
        return float(next_exposure), {
            "paused": False,
            "cadence_hold": False,
            "cadence": cad,
            "pace_factor": pace_factor,
            "scheduled_target": scheduled_target,
            "step_cap": float(step_cap),
        }

    def execute(
        self,
        current_exposure: float,
        target_exposure: float,
        urgency: float,
        trajectory: list[float] | None = None,
        liquidity_proxy: float = 0.0,
        max_exposure_cap: float = 1.0,
        cadence: int = 1,
    ) -> float:
        nxt, _ = self.execute_with_trace(
            current_exposure=current_exposure,
            target_exposure=target_exposure,
            urgency=urgency,
            trajectory=trajectory,
            liquidity_proxy=liquidity_proxy,
            max_exposure_cap=max_exposure_cap,
            cadence=cadence,
        )
        return nxt

    def state_dict(self) -> dict[str, float | int]:
        return {
            "tick": int(self._tick),
        }

    def load_state_dict(self, payload: dict[str, float | int] | None) -> None:
        if not payload:
            return
        self._tick = int(payload.get("tick", self._tick))
