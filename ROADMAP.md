# AMCS Roadmap (Verification-First)

## Verification Harness v0

- [x] Causal sequential replay engine (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/evaluation/harness.py`)
- [x] Baseline comparators with shared interface (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/baselines`)
- [x] Risk-centric metrics + pass/fail (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/evaluation/metrics.py`)
- [x] Reports + plots (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/evaluation/reports.py`, `/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/evaluation/plots.py`)

## Perception v0

- [x] GRU latent encoder scaffold (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/perception/encoder.py`)
- [x] Uncertainty module (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/perception/uncertainty.py`)
- [x] Offline training CLI (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/cli/train_perception.py`)

## World Model v0

- [x] Action-conditioned distribution model (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/world_model/acwm.py`)
- [x] Calibration utilities (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/world_model/calibration.py`)
- [x] Offline training CLI (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/cli/train_world_model.py`)

## Controller v0

- [x] Hierarchical allocator/tactician/executor (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/control/hierarchical`)
- [x] Candidate system wiring through unified interface (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/control/hierarchical/agent.py`)
- [x] Controller training scaffold CLI (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/cli/train_controller.py`)

## Immune v0

- [x] Novelty detector + drift tracker (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/immune_system/detectors.py`)
- [x] Risk gating (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/immune_system/gating.py`)
- [x] Diagnostic record schema (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/immune_system/diagnostics.py`)

## Gating + Reports v0

- [x] Constitution hard constraints (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/live_plane/constitution/constraints.py`)
- [x] Lineage append-only logging + replay (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/live_plane/lineage`)
- [x] End-to-end pass/fail artifacts (`/Users/krishmalik/Desktop/hedge fund idea/amcs/artifacts`)

## Counterfactual Control + Governance v2

- [x] Action-conditioned future sampling (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/world_model/simulation.py`)
- [x] Counterfactual allocator with action-set comparison (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/control/hierarchical/allocator.py`)
- [x] Reflexive immune directives with structural authority (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/immune_system/reflexive.py`)
- [x] Uncertainty veto + asymmetric risk-on/off behavior (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/live_plane/constitution/constraints.py`)
- [x] Scar-tissue memory priors from lineage (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/control/hierarchical/memory.py`)
- [x] Lineage and metric upgrades for inaction/fear explainability (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/evaluation`)

## Regime Identity + Developmental Learning v3

- [x] Regime inference and first-class regime state (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/perception/regime.py`)
- [x] Failure-mode aware future trajectories (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/world_model/simulation.py`)
- [x] Irreversibility-aware allocator and constitution (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/control/hierarchical/allocator.py`, `/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/live_plane/constitution/constraints.py`)
- [x] Immune learning directives + partial learning quarantine (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/immune_system/reflexive.py`)
- [x] Lineage and metrics extensions for regime/failure/learning signals (`/Users/krishmalik/Desktop/hedge fund idea/amcs/amcs/learning_plane/evaluation`)
