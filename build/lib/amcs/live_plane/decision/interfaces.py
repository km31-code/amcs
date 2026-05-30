"""Decision agent interfaces shared by baselines and candidate controllers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from amcs.common.types import ActionProposal, InternalState, Observation, Outcome


class DecisionAgent(ABC):
    """Unified interface for all agents."""

    name: str

    @abstractmethod
    def observe(self, observation: Observation, internal: InternalState) -> None:
        """Consume causal observation and current internal state."""

    @abstractmethod
    def propose_action(self) -> ActionProposal:
        """Emit candidate action before constitution checks."""

    @abstractmethod
    def update(self, outcome: Outcome) -> None:
        """Update internal model with realized outcome (causal)."""

    def latent_state(self) -> list[float] | None:
        """Optional latent state for lineage logging."""

        return None

    def decision_context(self) -> dict[str, Any]:
        """Optional decision diagnostics for lineage and metrics."""

        return {}
