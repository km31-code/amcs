# AMCS

A risk controller for a single perpetual futures instrument. Each bar it enumerates four candidate exposure changes, simulates a few dozen action-conditioned futures for each one, and picks the action whose futures it can most easily walk back from. Paper only. There is no order routing, no exchange credentials, and the daemon refuses to start unless `--dry_run true`.

## Why it exists

The starting question was narrow: can a system learn to reduce risk earlier and more consistently than a static rule during a regime shift, purely from interaction and feedback? That was the invariant the first version was built to falsify. It assumed the hard part was prediction, so the first pass was a perception encoder, an action-conditioned world model, and a controller trained against them, all in torch (`train_perception.py`, `train_world_model.py`, `train_controller.py`, still in the tree). Get the forecast right and correct sizing falls out.

That framing was wrong in three specific ways, and each one is a version boundary in `ROADMAP.md`.

**The objective was wrong before the model was.** Position sizing optimizes expected loss, which is symmetric. Account death is not. A 30% drawdown is not twice as bad as 15%, it is a different regime, because the capital you need to recover is capital you no longer have. A controller scored on average outcomes will take the trade that is fine in 95% of futures and unrecoverable in the other 5%, and it will be right on average every time it does. Better forecasts do not fix that. They make it worse, because they raise confidence. So the decision path changed from predicting a distribution over returns to sampling futures per candidate action and asking which action leaves the system somewhere it cannot leave (`world_model/simulation.py`, v2 in the roadmap).

**A throttle is not an override.** The first immune system was risk gating: detect novelty and drift, scale exposure down (`immune_system/gating.py`, v0). It could always be outvoted, because a multiplier applied to a large enough number is still a large enough number. It got rebuilt to restrict the allowed action set outright rather than to scale the result (`immune_system/reflexive.py`, v2, "structural authority" in the roadmap). Safety mechanisms that participate in the optimization get optimized around. They have to sit outside it.

**One risk number cannot tell you what kind of trouble you are in.** A liquidity cascade and a slow grind down want opposite responses, and both show up as elevated risk. Collapsing them loses the only information that determines what to do. So failure mode became a label carried on every simulated trajectory, and reversibility became a score computed per path rather than a threshold checked at the end (v3).

The last thing to arrive was recovery, and it arrived late (v5, `control/hierarchical/recovery.py`). Not dying and getting back up are different problems. A system tuned only to avoid drawdown will sit flat forever after one, which passes every risk metric and is still a failure.

This repo is the test of that claim, not a strategy. It replays a candidate agent and three fixed baselines (volatility targeting, a drawdown rule, trend confirmation) over the same bars, scores them on stress events detected in the data rather than on aggregate return, and checks the result against a pass/fail block in config that it is allowed to fail:

```yaml
# amcs/config/default.yaml
pass_criteria:
  min_event_win_rate: 0.6
  min_uncertainty_auc: 0.62
  max_churn_factor: 1.35
  require_tail_prob_beats_baseline: true
  require_irreversible_beats_baseline: true
```

Most of the engineering below exists because a verification result you cannot reproduce bit for bit is not a result.

## How it works

Two planes. `live_plane` is authoritative and deterministic: the constitution, the append-only lineage log, restart state, live market data. `learning_plane` is advisory: perception, world model, allocator, immune system, self-repair, evaluation. Nothing in the learning plane can widen a limit set by the live plane.

Per bar:

1. **Observe.** `CandidateAMCSAgent.observe` encodes the observation, infers a regime (`RegimeInferencer`), infers a distribution over failure modes (`FailureModeHead`), updates novelty and calibration drift, and collects an `ImmuneDirective` from `ReflexiveImmuneSystem.evaluate` and a `RecoveryDirective` from `RecoveryController.evaluate`.
2. **Imagine.** `Allocator.allocate` builds four candidates (INCREASE, MAINTAIN, REDUCE, FLATTEN) and calls `CounterfactualWorldModel.sample_futures` on each. From the sampled trajectories it derives drawdown probability, expected tail loss, an irreversibility probability, and an epistemic/aleatoric uncertainty split (`world_model/uncertainty.py`).
3. **Score.** Every candidate gets one number (`allocator.py`):

   ```python
   objective = (
       self.irreversibility_weight * irreversible_prob
       + weighted_failure_risk
       + self.tail_risk_weight * expected_tail_loss
       + self.uncertainty_weight * uncertainty_score
       - self.opportunity_weight * unc_adj_return
       + memory_penalty
   )
   ```

   `weighted_failure_risk` weights the predicted failure-mode distribution by how bad each mode is (CASCADE 1.2, VOL_SHOCK 0.55, WHIPSAW 0.3, UNKNOWN 0.2). Blocked actions get `+1000.0` rather than being removed, so the lineage log records that they were considered and why they lost. Argmin wins.
4. **Pace.** `Tactician.plan_trajectory` turns the target into an exposure schedule with a cadence that slows under uncertainty. `Executor.execute_with_trace` walks it with a per-step cap scaled by urgency and liquidity, and holds position entirely above a liquidity threshold.
5. **Clamp.** `ConstitutionLayer.apply` gets the last word and can zero the whole thing.
6. **Record.** One `LineageRecord` per bar, appended and flushed, with a 23-field required schema including every candidate considered, the future-simulation summary, and the full constitution decision.

## The hard parts

### The decision path contains no learned models

`agent._encode_latent` builds a 9-element vector from the observation (three return horizons, realized vol, vol of vol, liquidity proxy, trend proxy, funding rate, spread) and zero-pads it to `latent_dim`. `RegimeInferencer` is a softmax over distance to fixed seeded prototypes. `FailureModeHead.infer` is hand-weighted linear scores through a softmax. `CounterfactualWorldModel` is a hand-written stochastic simulator with mode-transition dynamics, not a network.

There are torch models in the tree. `ActionConditionedWorldModel` and `MultiHeadActionConditionedWorldModel` (`world_model/acwm.py`, `multihead_acwm.py`) and `GRUPerceptionEncoder` (`perception/encoder.py`) are real modules with working training CLIs. Nothing in the decision path imports them. That is the current state, stated plainly, because a reader can check it in thirty seconds with grep.

The reason it is defensible: the claim under test is about the control architecture, not about predictor quality. If the world model were a network, every negative result would be ambiguous between "the architecture does not help" and "the network was undertrained." Freezing the simulator makes the controller the only moving part, and makes every run bit-reproducible for free. Swapping in the learned model is a later experiment with a clean A/B, not a prerequisite. It does mean the ceiling here is a hand-written simulator's ceiling, which is a real limitation and is listed below.

### Irreversibility had to be one quantity, enforced at four independent layers

It would have been easy to make "avoid unrecoverable states" a soft penalty and let it get traded away. Instead the same concept appears at four layers that do not depend on each other:

- `CounterfactualWorldModel.sample_futures` accumulates a per-step `irreversibility_path` from drawdown, liquidity, vol expansion and mode severity. `_classify_trajectory` converts a whole path into a `reversibility_score`.
- `Allocator` turns that into `irreversible_prob`, puts it first in the objective, and separately blocks any action exceeding `irreversible_probability_guard`.
- `ConstitutionLayer` has a hard `IRREVERSIBLE_STATE_AVOIDANCE` rule that halves or flattens exposure and forces posture to CAPITAL_PRESERVATION regardless of what the allocator wanted.
- The exploratory paths gate on it. `learning_value_score` and `opportunity_cost_score` both return `0.0` below a reversibility floor, and an active exploration budget is revoked on `FUTURE_IRREVERSIBILITY_RISE`.

A soft penalty gets optimized around. Four layers do not.

### Determinism had to survive a restart, not just a rerun

Reproducing a run from the top is easy. Reproducing it across a process boundary is not, and the paper-live daemon restarts.

`CounterfactualWorldModel._seed_for` derives the RNG seed from the *content* of the latent, target exposure, urgency, uncertainty, horizon and sample count. No seed is threaded through call sites, so there is no way to get it out of sync. The same state always produces the same futures.

`ChunkRuntimeState` (`live_plane/restart_state.py`, `checkpoint_version = 2`) carries `np.random.get_state()` and `random.getstate()` alongside `agent.export_runtime_state()`, which serializes roughly forty fields including sub-state dicts for the recovery controller, immune system, regime inferencer, novelty tracker, calibration tracker, memory, alpha advisor and executor. The daemon resumes from `meta.last_processed_obs_ts`, so a restart cannot reprocess or skip a bar.

Getting there was mostly a debugging problem, which is why `_runtime_boundary_snapshot` (`cli/run_v5_life_chunks.py`) exists. It buckets checkpoint contents into `feature_state`, `maturation_state`, `governance_state` and `portfolio_state` so a divergence tells you which subsystem drifted instead of just that something did. The tests are the actual specification here:

- `test_seeded_vs_noseed_reproducible.py`: two identically configured agents produce bit-identical exposure paths.
- `test_restart_consistency.py`: flattens and diffs the whole checkpoint tree at 1e-8.
- `test_paper_live_midday_restart.py`: kills the daemon mid-day, restarts it, and asserts equity, advisor-weight L1 and every reported metric differ by at most 1e-10.

### The immune system needed structural authority, not a throttle

An override that only multiplies exposure by 0.5 is not an override. `ReflexiveImmuneSystem.evaluate` returns a directive that restricts the *allowed action set*, caps max exposure, overrides posture, can force shadow mode, and can quarantine learning. `ConstitutionLayer` then coerces the allocator's target into the allowed set (`IMMUNE_ACTION_SET`) before applying any throttle. If the allowed set is `[FLATTEN]`, nothing downstream can produce a non-zero position.

Reason codes accumulate in a fixed order and join with `+`, so `MODE_LIQUIDITY_CASCADE_GUARD+RECOVERY_WOUNDED` is a legible sentence rather than a lost mystery. `strictest_posture` is a max over a rank map, so no component can soften another's posture. The kill switch latches: `should_kill_switch` returns `True` immediately if already engaged.

The subtle bug that shaped this: recovery states are emitted through the same code channel as immune triggers, so `_immune_triggered()` explicitly parses the compound code and excludes the `RECOVERY_*` prefixes. Without that, being in recovery counts as an immune intervention, which suppresses learning, which prevents leaving recovery.

### Recovery is a state machine because a scalar chatters

Drawdown recovery runs NORMAL to WOUNDED to PROBATION and back, with KILLED absorbing. A threshold on drawdown alone oscillates: you cross back under the line, re-risk, cross over again. `_advance_recovery_state` tracks `_wounded_calm_steps`, `_probation_clean_steps`, `_probation_entry_drawdown` and `_last_probation_exit_drawdown`, and requires drawdown to be meaningfully better than where the last probation exited before it will re-enter WOUNDED.

PROBATION does not restore full size at once. `_recovery_overrides` ramps the exposure scale linearly from `probation_exposure_scale` toward 1.0 as clean steps accumulate, and inflates uncertainty by 1.08 throughout.

`RecoveryController` binds its config once at startup and validates it loudly. A missing `recovery:` section raises rather than defaulting, and enabling recovery with a non-positive `target_exposure_cap` or `ramp_rate` raises. Each of its six blocking conditions emits its own code (`RECOVERY_BLOCK_DRAWDOWN`, `_UNCERTAINTY`, `_IRREVERSIBILITY`, `_REGIME_CONFIDENCE`, `_BINDING_GATE`, `_COOLDOWN`) so "why am I still flat" always has an answer.

### Self-repair that cannot repair itself into recklessness

The offline loop mines near-death episodes (`mine_near_death_events`, thresholded at the max of a fixed floor and the 90th percentile), fits a two-parameter affine-in-logit calibration for the tail and irreversibility probabilities by grid search (`_fit_affine_prob`), and then has to clear three gates in `gate_and_register_package`:

- **Leakage**: timestamps and row ids must be monotonically increasing.
- **Calibration**: post-calibration reliability error must not be worse than pre, for both probabilities.
- **Uncertainty regression**: post-calibration mean uncertainty must not exceed 1.2x pre.

Only if all three pass does it write a content-hashed immutable manifest to `amcs/model_registry/manifests/`. Thirteen are committed.

The constraint that makes this honest is that the loop can only recalibrate probability estimates. It cannot touch a risk threshold. `test_self_repair_no_threshold_tuning.py` exists to keep it that way, because a self-improving system whose easiest available improvement is loosening its own limits will find that improvement.

### Live and replay cannot drift

`cli/run_paper_live_daemon.py` imports `_derive_features`, `_build_observation`, `_warmup_index` and `_default_immune` directly from the offline evaluation harness. Not a reimplementation, the same functions. A feature computed one way in backtest and another way live is the standard way this class of system produces results that do not survive contact with production, and the only reliable fix is making the two paths physically the same code.

The daemon also hard-fails on configuration drift rather than degrading. The constructor raises unless `dry_run` is true, `PaperLiveEngine.__init__` raises unless the agent is `v5_amcs`, and the live advisor set must exactly equal `FROZEN_ADVISORS` and also match `paper_live.frozen_advisors` in YAML. Changing the advisor roster mid-session is silent model drift, so it is an exception instead.

### Everything else that is load-bearing but less interesting

`_derive_features` computes only backward-looking windows, and `return_next` is shifted by exactly one bar and applied to the outcome at `t+1` after the decision at `t` is already sealed. `test_no_lookahead.py` asserts `realized_vol[t]` equals the standard deviation of returns up to `t` and nothing after.

`replay_equity_curve` (`live_plane/lineage/replay.py`) rebuilds the equity curve purely from logged `pnl_delta` and compares it against logged equity, so the log is checkable against itself rather than trusted.

`AlphaMaturationController` reweights nine advisors by rolling usefulness, but clips weights to be non-negative before renormalizing. A useless advisor can be starved to a floor weight. It can never be sign-flipped into an inverted signal, which is the failure mode where the system starts trading a bug with conviction.

`ResilientLiveFeed` fails over between four exchange adapters (Binance, Bybit, Coinbase, Kraken) written directly on `urllib.request` with no HTTP dependency, retries 408/429/5xx with capped exponential backoff, detects missing bar ranges by timestamp diff and backfills them, then dedupes on timestamp keeping last.

## Running it

Python 3.11+. Run everything from the repo root.

```bash
pip install -e ".[dev]"
pytest                                  # 66 tests
```

The market data is gitignored (`data/*.csv`). A fresh clone has no BTC dataset, and `synthetic_if_missing: true` in the configs means runs fall back to generated data. Point `data.bars_path` and `data.funding_path` at real 5m bars for anything meaningful.

```bash
# Baselines only
python -m amcs.cli.run_baselines --config amcs/config/default.yaml

# Full verification: candidate vs baselines, stress-event metrics, pass/fail report
python -m amcs.cli.run_eval --config amcs/config/falsification_btc.yaml

# End-to-end v5 pipeline including the self-repair mine/fit/gate/register loop
python -m amcs.cli.run_v5_pipeline --config amcs/config/diagnostic_v5.yaml --max-rows 40000

# Long-horizon chunked replay with checkpointing between chunks
python -m amcs.cli.run_v5_life_chunks --config amcs/config/diagnostic_v5.yaml \
  --deterministic --resume --max-rows 210240 --chunk-rows 26000

# One flag toggled at a time against the most severe stress windows
python -m amcs.cli.run_ablation_matrix --config amcs/config/diagnostic_v5.yaml

# Verify a lineage log reconstructs its own equity curve
python -m amcs.cli.replay_lineage --log artifacts/<run_id>/lineage.jsonl --out /tmp/replay.csv
```

Paper-live daemon:

```bash
python -m amcs.cli.run_paper_live_daemon \
  --config amcs/config/paper_live.yaml \
  --symbol BTCUSDT --bar_interval 5m --exchange coinbase --mode polling \
  --state_dir ./state --artifact_dir ./artifacts/paper_live \
  --alerts none --dry_run true
```

It polls every 15s, checkpoints every 12 bars, and writes `logs/events.jsonl`, `logs/timeseries.csv`, `logs/intended_orders.jsonl` (the orders it would have sent, never sent), daily reports and a health snapshot. SIGTERM and SIGINT persist state before exit. It has run as a continuous multi-day paper session on Fly against a persistent volume, using `amcs.cli.fly_entrypoint`, which binds the health port before importing numpy so the platform's health probe does not time out during cold start. `deploy/systemd/amcs-paper-live.service` is the equivalent unit for a plain VM.

## Current state

Working, with tests: the replay harness and its no-lookahead guarantees, the constitution, the counterfactual allocator, the immune system and recovery state machine, lineage logging with self-verifying replay, deterministic restart, the live feed with failover and gap backfill, the paper-live daemon, the nine-advisor alpha stack with maturation, the self-repair pipeline, the ablation matrix and stress-event metric suite. 25k lines of Python, 66 tests, all passing.

## Limitations

- **No verdict yet.** The harness, the baselines and the pass criteria all exist. The full falsification run has not been completed and scored end to end on the real dataset, so there is no result to report here, and I am not going to report one I do not have. Everything above is an architecture claim, not a performance claim.
- **The world model is hand-written.** Its dynamics are plausible rather than fitted. The system's accuracy ceiling is that simulator's ceiling, and nothing here establishes where that ceiling is.
- **Regime identity is not learned.** `RegimeInferencer` uses fixed random prototypes, so `regime_id` is distance to an arbitrary anchor, not discovered structure. It is stable and reproducible, which is what the rest of the system needs from it, but it is not doing what the name suggests.
- **The torch models are unused.** Trained by their own CLIs, loaded by nothing.
- **Configuration surface is too large.** `CandidateRuntimeConfig` is roughly 150 fields, many of them `v4_enable_*` / `v5_enable_*` / `v5_disable_*` pairs. This was useful for ablations and is now a liability. It needs collapsing into named presets.
- **Two generations of failure-mode labels coexist.** `FailureModeLabel` keeps the v3/v4 names (SLOW_BLEED, LIQUIDITY_CLIFF, VOL_SPIKE) alongside the v5 taxonomy for artifact compatibility, and `canonicalize_mode` maps between them.
- **Single instrument.** Everything has been exercised on BTC perps. `amcs/config/markets/es_futures.yaml` exists but that path is untested.
- **`ROADMAP.md` and `docs/architecture.md` are stale.** They describe v3 and predate the self-repair loop, the alpha stack, the recovery controller and the live daemon. Read the code.

## Next

In order of how much each would change what is actually known:

1. Complete the falsification run on the full dataset and publish the pass/fail report and lineage, whichever way it comes out. Everything else is downstream of having a result.
2. A/B the hand-written simulator against `MultiHeadActionConditionedWorldModel` on identical stress windows. The determinism work already makes this a clean single-variable swap, and it answers whether the architecture or the simulator is the binding constraint.
3. Replace the fixed regime prototypes with prototypes fitted offline and frozen at runtime, keeping the inference path deterministic.
4. Collapse the flag surface into a small set of named configurations, with the ablation matrix reading from those rather than from individual booleans.
5. Second instrument, to find out how much of the tuning is BTC-specific.
