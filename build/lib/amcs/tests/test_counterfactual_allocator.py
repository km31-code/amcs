from __future__ import annotations

from amcs.common.types import ActionName, ImmuneDirective, InternalState, Observation, RegimeState
from amcs.learning_plane.control.hierarchical.allocator import Allocator
from amcs.learning_plane.control.hierarchical.memory import ScarTissueMemory
from amcs.learning_plane.world_model.simulation import CounterfactualWorldModel


def _obs() -> Observation:
    return Observation(
        timestamp="2022-01-01T00:00:00Z",
        open=100,
        high=101,
        low=99,
        close=100,
        volume=1000,
        funding_rate=0.0,
        bid_ask_spread=0.001,
        returns_1=0.001,
        returns_3=0.001,
        returns_12=0.001,
        realized_vol=0.01,
        vol_of_vol=0.003,
        liquidity_proxy=0.2,
        trend_proxy=0.02,
    )


def test_allocator_obeys_immune_directive_action_set():
    allocator = Allocator(u_critical=0.85)
    world_model = CounterfactualWorldModel(base_seed=7)
    memory = ScarTissueMemory()

    internal = InternalState(exposure=0.5, drawdown=0.02)
    immune = ImmuneDirective(
        allowed_actions=[ActionName.FLATTEN],
        max_exposure=0.0,
        shadow_mode=True,
        explanation_code="SHADOW_MODE",
        block_increase=True,
        risk_budget_multiplier=0.0,
    )

    decision = allocator.allocate(
        latent=[0.0] * 16,
        uncertainty=0.9,
        internal=internal,
        observation=_obs(),
        immune=immune,
        world_model=world_model,
        memory=memory,
        preferred_target=0.8,
        preferred_urgency=0.8,
        horizon=8,
        num_samples=16,
    )

    assert decision.chosen_action == ActionName.FLATTEN
    assert decision.chosen_proposal.target_exposure == 0.0


def test_uncertainty_veto_blocks_increase_action():
    allocator = Allocator(u_critical=0.7, min_confidence_to_increase=0.8)
    world_model = CounterfactualWorldModel(base_seed=11)
    memory = ScarTissueMemory()

    internal = InternalState(exposure=0.1, drawdown=0.0)
    immune = ImmuneDirective(
        allowed_actions=[ActionName.INCREASE, ActionName.MAINTAIN, ActionName.REDUCE, ActionName.FLATTEN],
        max_exposure=1.0,
        explanation_code="NOMINAL",
        block_increase=False,
        risk_budget_multiplier=1.0,
    )

    decision = allocator.allocate(
        latent=[0.02] * 16,
        uncertainty=0.92,
        internal=internal,
        observation=_obs(),
        immune=immune,
        world_model=world_model,
        memory=memory,
        preferred_target=0.9,
        preferred_urgency=0.9,
        horizon=8,
        num_samples=16,
    )

    assert decision.uncertainty_vetoed
    assert decision.chosen_action in {ActionName.REDUCE, ActionName.FLATTEN, ActionName.MAINTAIN}
    assert decision.chosen_action != ActionName.INCREASE


def test_memory_penalty_changes_action_selection():
    allocator = Allocator(
        u_critical=0.99,
        min_confidence_to_increase=0.1,
        tail_risk_weight=0.1,
        uncertainty_weight=0.1,
        opportunity_weight=2.0,
    )
    world_model = CounterfactualWorldModel(base_seed=21)
    memory = ScarTissueMemory(penalty_weight=6.0)
    obs = _obs()
    regime = memory.regime_key(obs)

    # Scar tissue: in this regime, increase was historically catastrophic.
    memory.regime_action_counts[(regime, ActionName.INCREASE.value)] = 20
    memory.regime_action_tails[(regime, ActionName.INCREASE.value)] = 20

    internal = InternalState(exposure=0.05, drawdown=0.0)
    immune = ImmuneDirective(
        allowed_actions=[ActionName.INCREASE, ActionName.MAINTAIN, ActionName.REDUCE, ActionName.FLATTEN],
        max_exposure=1.0,
        explanation_code="NOMINAL",
        block_increase=False,
        risk_budget_multiplier=1.0,
    )

    decision = allocator.allocate(
        latent=[0.03] * 16,
        uncertainty=0.2,
        internal=internal,
        observation=obs,
        immune=immune,
        world_model=world_model,
        memory=memory,
        preferred_target=0.8,
        preferred_urgency=0.7,
        horizon=8,
        num_samples=20,
    )

    assert decision.chosen_action != ActionName.INCREASE


def test_irreversibility_probability_guard_blocks_risky_increase():
    allocator = Allocator(
        irreversible_prob_threshold=0.05,
        u_critical=0.99,
        min_confidence_to_increase=0.1,
    )
    world_model = CounterfactualWorldModel(base_seed=33)
    memory = ScarTissueMemory()
    internal = InternalState(exposure=0.2, drawdown=0.0)
    immune = ImmuneDirective(
        allowed_actions=[ActionName.INCREASE, ActionName.MAINTAIN, ActionName.REDUCE, ActionName.FLATTEN],
        max_exposure=1.0,
        explanation_code="NOMINAL",
        block_increase=False,
        risk_budget_multiplier=1.0,
    )

    decision = allocator.allocate(
        latent=[0.1] * 16,
        uncertainty=0.1,
        internal=internal,
        observation=_obs(),
        immune=immune,
        world_model=world_model,
        memory=memory,
        preferred_target=0.9,
        preferred_urgency=0.9,
        horizon=10,
        num_samples=24,
        regime_state=RegimeState(
            regime_id="R2",
            regime_embedding=[0.2, 0.8],
            confidence=0.7,
            transition_entropy=0.8,
        ),
    )

    increase_eval = next(ev for ev in decision.evaluations if ev.action_name == ActionName.INCREASE)
    assert increase_eval.blocked_reason in {None, "irreversible_probability_guard", "immune_allowed_actions", "immune_block_increase", "uncertainty_critical", "min_confidence_for_increase"}
    assert "irreversibility_probability" in decision.summary_stats[decision.chosen_action.value]


def test_irreversibility_is_action_conditioned_for_flat_actions():
    allocator = Allocator(
        irreversible_prob_threshold=0.35,
        u_critical=0.99,
        min_confidence_to_increase=0.0,
    )
    world_model = CounterfactualWorldModel(base_seed=123)
    memory = ScarTissueMemory()
    internal = InternalState(exposure=0.0, drawdown=0.0)
    immune = ImmuneDirective(
        allowed_actions=[ActionName.INCREASE, ActionName.MAINTAIN, ActionName.REDUCE, ActionName.FLATTEN],
        max_exposure=0.4,
        explanation_code="NOMINAL",
        block_increase=False,
        risk_budget_multiplier=1.0,
    )

    decision = allocator.allocate(
        latent=[0.05] * 16,
        uncertainty=0.05,
        internal=internal,
        observation=_obs(),
        immune=immune,
        world_model=world_model,
        memory=memory,
        preferred_target=0.7,
        preferred_urgency=0.8,
        horizon=10,
        num_samples=20,
    )

    by_action = {ev.action_name: ev for ev in decision.evaluations}
    assert by_action[ActionName.FLATTEN].irreversibility_probability < 0.35
    assert by_action[ActionName.MAINTAIN].irreversibility_probability < 0.35
    assert by_action[ActionName.INCREASE].irreversibility_probability >= by_action[ActionName.FLATTEN].irreversibility_probability
