"""Single-step decision loop helper."""

from __future__ import annotations

from dataclasses import dataclass

from amcs.common.types import ActionProposal, ConstitutionDecision, ImmuneSignal, InternalState, Observation
from amcs.live_plane.constitution.constraints import ConstitutionLayer


@dataclass
class DecisionStepResult:
    proposal: ActionProposal
    decision: ConstitutionDecision


class DecisionLoop:
    """Applies constitution constraints to agent proposals."""

    def __init__(self, constitution: ConstitutionLayer) -> None:
        self.constitution = constitution

    def step(
        self,
        proposal: ActionProposal,
        observation: Observation,
        internal: InternalState,
        immune_signal: ImmuneSignal,
        drawdown_velocity: float,
        daily_loss_pct: float,
    ) -> DecisionStepResult:
        decision = self.constitution.apply(
            proposal=proposal,
            observation=observation,
            internal=internal,
            immune_signal=immune_signal,
            drawdown_velocity=drawdown_velocity,
            daily_loss_pct=daily_loss_pct,
        )
        return DecisionStepResult(proposal=proposal, decision=decision)
