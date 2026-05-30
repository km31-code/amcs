# AMCS Architecture (v3: Regime Identity + Failure-Mode Imagination + Developmental Learning)

## Counterfactual Decision Flow (v3)

```mermaid
flowchart LR
  A["Observation (t)"] --> B["Perception Encoder -> latent z_t"]
  B --> C["Regime Inferencer -> RegimeState (id, embedding, confidence, transition_entropy)"]
  B --> D["Uncertainty Engine (memory-amplified)"]
  C --> E["Immune.evaluate(z_t, u_t, regime, outcomes, calibration)"]
  E --> F["ImmuneDirective + LearningDirective"]
  B --> G["Tactician preferred target"]
  G --> H["Allocator action set: increase, maintain, reduce, flatten"]
  C --> H
  F --> H
  H --> I["WorldModel.sample_futures(z_t, action, horizon, N)"]
  I --> J["Future tags: failure_mode, time_to_failure, reversibility"]
  J --> K["Objective: irreversibility + failure-mode risk + tail + uncertainty - opportunity + memory priors"]
  K --> L["Chosen action"]
  L --> M["Uncertainty decay + Executor"]
  F --> N["Constitution (hard constraints + irreversible-state avoidance)"]
  M --> N
  N --> O["Final exposure/posture"]
  O --> P["Outcome (t+1) + Lineage + Memory update / Quarantine"]
```

## Immune Authority + Learning Authority

```mermaid
flowchart TD
  A["Allocator candidate decision"] --> B["ImmuneDirective"]
  B --> C["allowed_actions restriction"]
  B --> D["max_exposure cap"]
  B --> E["posture_override: CAPITAL_PRESERVATION"]
  B --> F["shadow_mode"]
  B --> G["LearningDirective"]
  G --> H["priority_regimes_to_study"]
  G --> I["actions_to_stress_test"]
  G --> J["data_windows_to_replay"]
  G --> K["quarantine_flag"]
  C --> L["Constitution final enforcement"]
  D --> L
  E --> L
  F --> L
  L --> M["Final decision"]
```

Precedence:

1. Kill switch / emergency controls
2. Irreversible-state avoidance rule
3. Immune action/posture restrictions
4. Allocator preference

## Regime Identity Contract

`RegimeState` includes:

- `regime_id`
- `regime_embedding`
- `confidence`
- `transition_entropy`

Regime identity is first-class and explicitly passed to allocator, immune system, and memory.

## Failure-Mode Imagination

`FutureTrajectory` includes:

- returns/vol/liquidity-stress paths
- `terminal_drawdown`
- `tail_loss_indicator`
- `failure_mode_label` in `{SLOW_BLEED, LIQUIDITY_CLIFF, VOL_SPIKE, CASCADE, UNKNOWN}`
- `time_to_failure`
- `reversibility_score`

Allocator rejects actions with excessive irreversibility probability and heavily penalizes dangerous failure modes.

## Memory-Shaped Priors

Memory stores:

- regime-action tail frequencies
- regime failure-mode frequencies
- regime transition dynamics
- uncertainty-loss coupling

These shape runtime decisions via:

- action penalty priors
- uncertainty amplification in risky regimes
- imagination bias toward known failure modes
- regime-transition risk awareness

## Irreversibility-Aware Constitution

Hard rule:

- If `irreversibility_probability > max_irreversible_prob`, constitution overrides to reduce/flatten.
- Reason code: `IRREVERSIBLE_STATE_AVOIDANCE`

This is enforced outside learned components.

## Partial Learning Quarantine

When novelty/uncertainty is extreme, regime confidence is low, and losses are large:

- learning updates freeze (calibration/memory updates halted)
- perception and logging continue
- learning directive marks quarantine for focused replay/stress diagnostics

## Lineage v3 Fields

Each timestep records:

- regime state (`regime_id`, confidence, transition entropy)
- candidate actions considered
- future simulation summaries per action
- failure modes considered
- irreversibility probability
- memory prior adjustments
- immune directive + learning directive + learning response
- final constitution decision and outcomes

## Evaluation Extensions (v3)

Additive metrics:

- irreversible avoidance success rate
- failure-mode prediction accuracy
- regime-specific de-risk timing
- learning focus effectiveness
- memory anticipation gain

Pass/fail now checks that the system:

- avoids irreversible failure paths better than baselines
- exhibits regime-specific behavior changes
- improves after immune learning interventions
- shows memory-linked anticipation improvements
