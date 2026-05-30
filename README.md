# Autonomous Market Control System (AMCS)

Verification-first implementation of a dual-plane architecture for falsifying or validating the risk invariant:

> An autonomous system can reduce risk earlier and more consistently than humans or static rules during market regime shifts, purely through interaction/feedback.

## What This Repository Does

- Runs strict causal sequential replay on historical bars (no live trading, no broker keys).
- Compares a candidate AMCS controller against required baselines.
- Enforces hard constraints via a constitution layer outside learned models.
- Emits audit-grade lineage logs for every timestep.
- Produces risk-centric metrics, adversarial stress checks, and pass/fail reports.
- Uses action-conditioned counterfactual simulation before action selection.
- Applies reflexive immune directives that can veto risk increases or force shadow mode.
- Applies memory-informed scar-tissue priors from lineage to penalize historically dangerous actions.
- Infers explicit regime identity (`RegimeState`) and uses it in allocator, immune logic, and memory.
- Classifies counterfactual failure modes (slow bleed, liquidity cliff, vol spike, cascade) with reversibility semantics.
- Enforces irreversible-state avoidance at the constitution layer.
- Emits immune learning directives and supports partial learning quarantine.

## Architecture Overview

Dual plane design:

- `amcs/live_plane`: deterministic runtime decision path, constitution enforcement, and immutable lineage logging.
- `amcs/learning_plane`: offline perception/world-model/control/immune training and diagnostics.

See detailed design in [`/Users/krishmalik/Desktop/hedge fund idea/amcs/docs/architecture.md`](/Users/krishmalik/Desktop/hedge fund idea/amcs/docs/architecture.md).

## Quickstart

```bash
cd "/Users/krishmalik/Desktop/hedge fund idea/amcs"
python3 -m venv .venv
source .venv/bin/activate
pip install -e .[dev]
```

Run full verification:

```bash
python -m amcs.cli.run_eval --config amcs/config/default.yaml
```

Run the explicit non-trading falsification test config:

```bash
python -m amcs.cli.run_eval --config amcs/config/falsification_btc.yaml
```

Run baselines only:

```bash
python -m amcs.cli.run_baselines --config amcs/config/default.yaml
```

Replay lineage:

```bash
python -m amcs.cli.replay_lineage --log artifacts/<run_id>/base/candidate_amcs/lineage.jsonl
```

Train learning-plane modules (offline):

```bash
python -m amcs.cli.train_perception --config amcs/config/default.yaml
python -m amcs.cli.train_world_model --config amcs/config/default.yaml
python -m amcs.cli.train_controller
```

## Data

Default config uses local files:

- `data/btc_perp_5m.csv`
- `data/btc_perp_funding_5m.csv`

If missing, the loader generates a synthetic BTC-like 5m regime-shift dataset (3-year default) so the pipeline is runnable offline.

Data contract fields per timestep:

- Required: `timestamp, open, high, low, close, volume`
- Optional: `funding_rate, bid_ask_spread`
- Derived online during replay: returns, vol metrics, liquidity/trend proxies, internal risk state.

## Pass/Fail Interpretation

Report files:

- `artifacts/<run_id>/report.json`
- `artifacts/<run_id>/report.md`

The candidate passes only if all are true:

- Beats baselines on de-risk timing + drawdown in at least configured stress-event win rate.
- Uncertainty predicts stress windows above configured AUC threshold.
- Exposure churn does not exceed allowed factor versus baseline average.
- Tail loss probability is lower than baseline average.
- Uncertainty-driven inaction occurs at/above configured override rate.
- Immune interventions occur at/above configured rate.
- Memory feedback (near-miss learning effect) is non-trivial.
- Irreversible-path avoidance outperforms baseline average.
- Regime-specific behavior change is measurable.
- Learning-focus interventions show non-negative effectiveness.
- Memory anticipation gain is non-negative.

A failed result is expected/valuable if invariant does not hold.

## Testing

```bash
pytest
```

Included tests enforce:

- no-lookahead feature/outcome causality
- lineage schema and replay integrity
- constitution constraints and kill switch behavior
- metric/event detection sanity

## Extending to Additional Markets

1. Add a market config in `amcs/config/markets/`.
2. Point `data.bars_path` and optional `data.funding_path` in YAML config.
3. Ensure the data contract columns exist.
4. Run `run_eval` with the new config.

## Safety Boundaries

- Offline replay only.
- No execution adapters, no live order routing.
- Constraints are enforced outside learned models and cannot be overridden by them.

## Fly Paper-Live Deploy (Recommended)

Use an explicit cloud-friendly provider on Fly (recommended: `coinbase`) in the process command:

```bash
# fly.toml [processes].app
# python -m amcs.cli.run_paper_live_daemon ... --bar_interval 5m --exchange coinbase ...
fly deploy --strategy immediate
```
