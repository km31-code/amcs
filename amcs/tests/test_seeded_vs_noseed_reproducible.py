from __future__ import annotations

from pathlib import Path

from amcs.learning_plane.control.hierarchical.agent import CandidateAMCSAgent, CandidateRuntimeConfig
from amcs.learning_plane.evaluation.harness import _derive_features, run_agent


def _runtime_cfg(seed: int, memory_lineage_glob: str | None) -> CandidateRuntimeConfig:
    return CandidateRuntimeConfig(
        latent_dim=16,
        signal_scale=4.0,
        executor_max_step=0.25,
        uncertainty_baseline=0.2,
        seed=seed,
        counterfactual_horizon=6,
        counterfactual_samples=8,
        tail_drawdown_threshold=0.04,
        memory_lineage_glob=memory_lineage_glob,
        v4_enable_memory_retrieval_priors=True,
        v4_enable_hierarchy_trajectory=True,
        trajectory_horizon=4,
    )


def test_seeded_vs_noseed_reproducible(default_cfg, tiny_market_df, tmp_path: Path):
    cfg = default_cfg.model_copy(deep=True)
    cfg.candidate["counterfactual_horizon"] = 6
    cfg.candidate["counterfactual_samples"] = 8

    df = _derive_features(tiny_market_df, cfg)

    # Seed episode lineage.
    seed_agent = CandidateAMCSAgent(_runtime_cfg(seed=7, memory_lineage_glob=None))
    seed_agent.name = "seed_source"
    seed_out = run_agent(
        agent=seed_agent,
        df=df,
        cfg=cfg,
        out_dir=tmp_path / "seed",
        config_hash="test",
        events=[],
        scenario_name="base",
    )

    seeded_cfg = _runtime_cfg(seed=7, memory_lineage_glob=seed_out.lineage_path)

    s1 = CandidateAMCSAgent(seeded_cfg)
    s1.name = "seeded"
    r1 = run_agent(s1, df, cfg, tmp_path / "seeded_1", "test", [], "base")

    s2 = CandidateAMCSAgent(seeded_cfg)
    s2.name = "seeded"
    r2 = run_agent(s2, df, cfg, tmp_path / "seeded_2", "test", [], "base")

    assert r1.run_df["exposure"].tolist() == r2.run_df["exposure"].tolist()

    noseed_cfg = _runtime_cfg(seed=7, memory_lineage_glob=None)

    n1 = CandidateAMCSAgent(noseed_cfg)
    n1.name = "noseed"
    nr1 = run_agent(n1, df, cfg, tmp_path / "noseed_1", "test", [], "base")

    n2 = CandidateAMCSAgent(noseed_cfg)
    n2.name = "noseed"
    nr2 = run_agent(n2, df, cfg, tmp_path / "noseed_2", "test", [], "base")

    assert nr1.run_df["exposure"].tolist() == nr2.run_df["exposure"].tolist()
