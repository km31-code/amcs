"""Chunk/restart runtime state payloads for deterministic warm-start replay."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from amcs.common.types import InternalState


@dataclass
class ChunkRuntimeState:
    """Serializable replay state at a chunk boundary."""

    config_hash: str
    agent_name: str
    next_chunk_idx: int
    replay_step_count: int
    internal_state: dict[str, Any]
    daily_loss_pct: float
    drawdown_velocity: float
    max_drawdown_so_far: float
    peak_equity: float
    drawdown_state: str
    last_immune_step: int
    agent_runtime_state: dict[str, Any]
    numpy_random_state: Any | None = None
    python_random_state: Any | None = None
    checkpoint_version: int = 2

    @classmethod
    def capture(
        cls,
        *,
        config_hash: str,
        agent_name: str,
        next_chunk_idx: int,
        replay_step_count: int,
        internal: InternalState,
        daily_loss_pct: float,
        drawdown_velocity: float,
        max_drawdown_so_far: float,
        peak_equity: float,
        drawdown_state: str,
        last_immune_step: int,
        agent_runtime_state: dict[str, Any],
        numpy_random_state: Any | None,
        python_random_state: Any | None,
    ) -> "ChunkRuntimeState":
        return cls(
            config_hash=str(config_hash),
            agent_name=str(agent_name),
            next_chunk_idx=int(next_chunk_idx),
            replay_step_count=int(replay_step_count),
            internal_state=internal.model_dump(mode="python"),
            daily_loss_pct=float(daily_loss_pct),
            drawdown_velocity=float(drawdown_velocity),
            max_drawdown_so_far=float(max_drawdown_so_far),
            peak_equity=float(peak_equity),
            drawdown_state=str(drawdown_state),
            last_immune_step=int(last_immune_step),
            agent_runtime_state=dict(agent_runtime_state or {}),
            numpy_random_state=numpy_random_state,
            python_random_state=python_random_state,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "checkpoint_version": int(self.checkpoint_version),
            "config_hash": str(self.config_hash),
            "agent_name": str(self.agent_name),
            "next_chunk_idx": int(self.next_chunk_idx),
            "replay_step_count": int(self.replay_step_count),
            "internal_state": dict(self.internal_state),
            "daily_loss_pct": float(self.daily_loss_pct),
            "drawdown_velocity": float(self.drawdown_velocity),
            "max_drawdown_so_far": float(self.max_drawdown_so_far),
            "peak_equity": float(self.peak_equity),
            "drawdown_state": str(self.drawdown_state),
            "last_immune_step": int(self.last_immune_step),
            "agent_runtime_state": dict(self.agent_runtime_state),
            "numpy_random_state": self.numpy_random_state,
            "python_random_state": self.python_random_state,
            "runtime_state": True,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "ChunkRuntimeState":
        return cls(
            checkpoint_version=int(payload.get("checkpoint_version", 2)),
            config_hash=str(payload.get("config_hash", "")),
            agent_name=str(payload.get("agent_name", "")),
            next_chunk_idx=int(payload.get("next_chunk_idx", 0)),
            replay_step_count=int(payload.get("replay_step_count", 0)),
            internal_state=dict(payload.get("internal_state", payload.get("internal", {})) or {}),
            daily_loss_pct=float(payload.get("daily_loss_pct", 0.0)),
            drawdown_velocity=float(payload.get("drawdown_velocity", 0.0)),
            max_drawdown_so_far=float(payload.get("max_drawdown_so_far", 0.0)),
            peak_equity=float(payload.get("peak_equity", 1.0)),
            drawdown_state=str(payload.get("drawdown_state", "NORMAL")),
            last_immune_step=int(payload.get("last_immune_step", -1)),
            agent_runtime_state=dict(payload.get("agent_runtime_state", {}) or {}),
            numpy_random_state=payload.get("numpy_random_state"),
            python_random_state=payload.get("python_random_state"),
        )
