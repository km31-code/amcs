"""CLI: bounded end-to-end v4 pipeline with proof artifacts."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
from typing import Any

import numpy as np
import pandas as pd

from amcs.config.load import load_config
from amcs.common.config import AMCSConfig
from amcs.common.logging import get_logger
from amcs.common.utils import ensure_dir, hash_dict, set_global_seed, to_jsonable
from amcs.learning_plane.control.hierarchical.agent import CandidateAMCSAgent
from amcs.learning_plane.evaluation.ablations import _candidate_cfg, EvalWindow, run_ablation_matrix, select_eval_windows
from amcs.learning_plane.evaluation.baselines import build_baseline_agents
from amcs.learning_plane.evaluation.harness import _derive_features, _load_market_df, _warmup_index, run_agent
from amcs.learning_plane.evaluation.metrics import detect_stress_events
from amcs.learning_plane.evaluation.proof_pack import generate_proof_pack
from amcs.learning_plane.self_repair.datasets import build_self_repair_dataset
from amcs.learning_plane.self_repair.gate_and_register import gate_and_register_package
from amcs.learning_plane.self_repair.miner import mine_near_death_events
from amcs.learning_plane.self_repair.train_calibrator import train_calibrators
from amcs.learning_plane.self_repair.train_failure_mode import train_failure_mode_adjuster
from amcs.model_registry.registry import file_sha256


LOGGER = get_logger(__name__)


def _now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _git_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unavailable"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run v4 maturity pipeline")
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", default="")
    p.add_argument("--max-rows", type=int, default=0, help="Optional bounded replay rows (tail of dataset)")
    p.add_argument("--top-windows", type=int, default=3)
    p.add_argument("--memory-pairs", type=int, default=3)
    return p.parse_args()


def _slice_for_bounds(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if max_rows <= 0 or len(df) <= max_rows:
        return df.reset_index(drop=True)
    return df.tail(max_rows).reset_index(drop=True)


def _window_df(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df[(df["timestamp"] >= start) & (df["timestamp"] <= end)].copy().reset_index(drop=True)


def _pair_features(df: pd.DataFrame, center: int, half: int) -> np.ndarray:
    w = df.iloc[max(0, center - half) : min(len(df), center + half)]
    if w.empty:
        return np.zeros(6, dtype=float)
    return np.array(
        [
            float(w["realized_vol"].mean()),
            float(w["realized_vol"].std(ddof=0)),
            float(w["trend_proxy"].mean()),
            float(w["trend_proxy"].std(ddof=0)),
            float(w["liquidity_proxy"].mean()),
            float(w["liquidity_proxy"].std(ddof=0)),
        ],
        dtype=float,
    )


def _find_similar_pairs(df: pd.DataFrame, n_pairs: int = 3, window_steps: int = 288) -> list[dict[str, Any]]:
    if len(df) < window_steps * 8:
        return []

    centers = list(range(window_steps * 2, len(df) - window_steps * 2, max(24, window_steps // 2)))
    feats = {c: _pair_features(df, c, window_steps // 2) for c in centers}

    scored: list[tuple[float, int, int]] = []
    for i, c1 in enumerate(centers):
        for c2 in centers[i + 1 :]:
            if c2 - c1 < window_steps * 4:
                continue
            a = feats[c1]
            b = feats[c2]
            dist = float(np.linalg.norm(a - b))
            sim = float(np.exp(-dist / max(np.linalg.norm(a) + 1e-6, 1e-6)))
            scored.append((sim, c1, c2))

    scored.sort(key=lambda x: x[0], reverse=True)

    out: list[dict[str, Any]] = []
    used: list[tuple[int, int]] = []
    for sim, c1, c2 in scored:
        if any(abs(c1 - u1) < window_steps * 2 or abs(c2 - u2) < window_steps * 2 for u1, u2 in used):
            continue

        start1 = df.iloc[max(0, c1 - window_steps)]["timestamp"]
        end1 = df.iloc[min(len(df) - 1, c1 + window_steps)]["timestamp"]
        start2 = df.iloc[max(0, c2 - window_steps)]["timestamp"]
        end2 = df.iloc[min(len(df) - 1, c2 + window_steps)]["timestamp"]

        out.append(
            {
                "similarity": sim,
                "first_start": str(pd.to_datetime(start1, utc=True)),
                "first_end": str(pd.to_datetime(end1, utc=True)),
                "second_start": str(pd.to_datetime(start2, utc=True)),
                "second_end": str(pd.to_datetime(end2, utc=True)),
            }
        )
        used.append((c1, c2))
        if len(out) >= max(1, n_pairs):
            break
    return out


def _run_memory_pairs(
    cfg: AMCSConfig,
    df: pd.DataFrame,
    out_root: Path,
    n_pairs: int,
    self_repair_package_path: str | None,
) -> dict[str, Any]:
    pairs = _find_similar_pairs(df, n_pairs=n_pairs)
    if not pairs:
        return {"pairs": [], "pass_pairs": 0, "required": n_pairs, "pass": False}

    results = []
    config_hash = hash_dict(cfg.model_dump(mode="python"))

    for i, pair in enumerate(pairs, start=1):
        pair_root = ensure_dir(out_root / "memory_pairs" / f"pair_{i}")
        first_df = _window_df(df, pd.to_datetime(pair["first_start"], utc=True), pd.to_datetime(pair["first_end"], utc=True))
        second_df = _window_df(df, pd.to_datetime(pair["second_start"], utc=True), pd.to_datetime(pair["second_end"], utc=True))

        first_events = detect_stress_events(
            first_df.iloc[_warmup_index(cfg) : len(first_df) - 1].reset_index(drop=True),
            vol_percentile=cfg.evaluation.stress_vol_percentile,
            ret_percentile=cfg.evaluation.stress_return_percentile,
            drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
        ) if len(first_df) > _warmup_index(cfg) + 2 else []
        second_events = detect_stress_events(
            second_df.iloc[_warmup_index(cfg) : len(second_df) - 1].reset_index(drop=True),
            vol_percentile=cfg.evaluation.stress_vol_percentile,
            ret_percentile=cfg.evaluation.stress_return_percentile,
            drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
        ) if len(second_df) > _warmup_index(cfg) + 2 else []

        base_overrides = {
            "v4_enable_memory_retrieval_priors": True,
            "v4_enable_hierarchy_trajectory": True,
            "v4_enable_self_repair": bool(self_repair_package_path),
            "self_repair_package_path": self_repair_package_path,
        }

        seed_agent = CandidateAMCSAgent(_candidate_cfg(cfg, overrides={**base_overrides, "memory_lineage_glob": None}))
        seed_agent.name = "seed_source"
        seed_out = run_agent(
            agent=seed_agent,
            df=first_df,
            cfg=cfg,
            out_dir=pair_root,
            config_hash=config_hash,
            events=first_events,
            scenario_name="first",
        )

        seeded_agent = CandidateAMCSAgent(
            _candidate_cfg(cfg, overrides={**base_overrides, "memory_lineage_glob": seed_out.lineage_path})
        )
        seeded_agent.name = "second_seeded"
        seeded_out = run_agent(
            agent=seeded_agent,
            df=second_df,
            cfg=cfg,
            out_dir=pair_root,
            config_hash=config_hash,
            events=second_events,
            scenario_name="second",
        )

        noseed_agent = CandidateAMCSAgent(_candidate_cfg(cfg, overrides={**base_overrides, "memory_lineage_glob": None}))
        noseed_agent.name = "second_noseed"
        noseed_out = run_agent(
            agent=noseed_agent,
            df=second_df,
            cfg=cfg,
            out_dir=pair_root,
            config_hash=config_hash,
            events=second_events,
            scenario_name="second",
        )

        # Acceptance proxy: seeded should either derisk earlier or hold lower pre-stress risk.
        seeded_derisk = float(seeded_out.metrics.get("derisk_lead_time_mean", -1.0))
        noseed_derisk = float(noseed_out.metrics.get("derisk_lead_time_mean", -1.0))
        seeded_tail = float(seeded_out.metrics.get("tail_loss_probability", 1.0))
        noseed_tail = float(noseed_out.metrics.get("tail_loss_probability", 1.0))

        passed = bool((seeded_derisk >= noseed_derisk) or (seeded_tail <= noseed_tail))

        results.append(
            {
                "pair_id": i,
                "similarity": float(pair["similarity"]),
                "seeded_derisk": seeded_derisk,
                "noseed_derisk": noseed_derisk,
                "seeded_tail_prob": seeded_tail,
                "noseed_tail_prob": noseed_tail,
                "passed": passed,
                "seed_lineage": seed_out.lineage_path,
                "seeded_lineage": seeded_out.lineage_path,
                "noseed_lineage": noseed_out.lineage_path,
            }
        )

    pass_pairs = int(sum(int(r["passed"]) for r in results))
    return {
        "pairs": results,
        "pass_pairs": pass_pairs,
        "required": max(1, n_pairs),
        "pass": bool(pass_pairs >= max(1, min(n_pairs, 2))),
    }


def _windows_from_bounded_eval(cfg: AMCSConfig, df: pd.DataFrame, top_n: int) -> list[EvalWindow]:
    warmup = _warmup_index(cfg)
    if len(df) <= warmup + 2:
        return []
    eval_df = df.iloc[warmup : len(df) - 1].reset_index(drop=True)
    events = detect_stress_events(
        eval_df,
        vol_percentile=cfg.evaluation.stress_vol_percentile,
        ret_percentile=cfg.evaluation.stress_return_percentile,
        drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
    )
    events = sorted(events, key=lambda x: x.severity, reverse=True)[: max(1, int(top_n))]
    out: list[EvalWindow] = []
    for i, ev in enumerate(events, start=1):
        os = pd.to_datetime(ev.start_ts, utc=True)
        oe = pd.to_datetime(ev.end_ts, utc=True)
        out.append(
            EvalWindow(
                window_id=f"event_{i}",
                start_ts=os - pd.Timedelta(hours=24),
                end_ts=oe + pd.Timedelta(hours=48),
                origin_start_ts=os,
                origin_end_ts=oe,
                severity=float(ev.severity),
            )
        )
    return out


def main() -> None:
    args = parse_args()

    loaded = load_config(args.config, require_recovery=True)
    raw_cfg = loaded.raw
    cfg = loaded.cfg
    set_global_seed(cfg.run.seed)

    v4_cfg = raw_cfg.get("v4", {})
    max_rows = args.max_rows if args.max_rows > 0 else int(v4_cfg.get("max_rows", 0))
    top_windows = int(args.top_windows if args.top_windows > 0 else v4_cfg.get("top_windows", 3))
    memory_pairs = int(args.memory_pairs if args.memory_pairs > 0 else v4_cfg.get("memory_pairs", 3))

    run_id = f"v4_pipeline_{_now_stamp()}"
    out_root = ensure_dir(Path(args.output_dir) if args.output_dir else Path(cfg.run.output_dir) / run_id)

    # Arena load and optional bounded tail slice.
    raw_df = _load_market_df(cfg)
    df = _derive_features(raw_df, cfg)
    df = _slice_for_bounds(df, max_rows=max_rows)

    cfg_hash = hash_dict(cfg.model_dump(mode="python"))
    (out_root / "config_snapshot.json").write_text(
        json.dumps(loaded.snapshot, indent=2), encoding="utf-8"
    )

    # Step 1: v3 eval.
    v3_root = ensure_dir(out_root / "v3_eval")
    eval_df = df.iloc[_warmup_index(cfg) : len(df) - 1].reset_index(drop=True)
    stress_events = detect_stress_events(
        eval_df,
        vol_percentile=cfg.evaluation.stress_vol_percentile,
        ret_percentile=cfg.evaluation.stress_return_percentile,
        drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
    )

    v3_agent = CandidateAMCSAgent(
        _candidate_cfg(
            cfg,
            overrides={
                "v4_enable_memory_retrieval_priors": False,
                "v4_enable_hierarchy_trajectory": False,
                "v4_enable_self_repair": False,
                "self_repair_package_path": None,
                "memory_lineage_glob": None,
            },
        )
    )
    v3_agent.name = "v3_amcs"

    v3_out = run_agent(
        agent=v3_agent,
        df=df,
        cfg=cfg,
        out_dir=v3_root,
        config_hash=cfg_hash,
        events=stress_events,
        scenario_name="base",
    )

    baseline_outputs = {}
    for bname, bagent in build_baseline_agents(cfg.baselines).items():
        baseline_outputs[bname] = run_agent(
            agent=bagent,
            df=df,
            cfg=cfg,
            out_dir=v3_root,
            config_hash=cfg_hash,
            events=stress_events,
            scenario_name="base",
        )

    # Step 2: self-repair train/gate.
    self_repair_root = ensure_dir(out_root / "self_repair")
    mined = mine_near_death_events(v3_out.run_df, top_k=int(v4_cfg.get("near_death_top_k", 5)))
    train_ds = build_self_repair_dataset(v3_out.run_df, mined)

    calibrator_report = train_calibrators(train_ds, self_repair_root)
    failure_mode_report = train_failure_mode_adjuster(train_ds, self_repair_root)

    gate = gate_and_register_package(
        dataset=train_ds,
        calibrator_report=calibrator_report,
        failure_mode_report=failure_mode_report,
        package_name="amcs_v4_self_repair",
        metadata={
            "config_hash": cfg_hash,
            "run_root": str(out_root),
            "rows": int(len(train_ds)),
            "near_death_events": len(mined),
        },
        registry_root="amcs/model_registry/manifests",
    )

    self_repair_package_path = calibrator_report["artifact_path"] if gate.get("pass", False) else None

    # Step 3: window selection + ablation matrix.
    if max_rows > 0:
        windows = _windows_from_bounded_eval(cfg, df, top_n=top_windows)
    else:
        _, windows = select_eval_windows(cfg, top_n=top_windows)

    ablation = run_ablation_matrix(
        cfg=cfg,
        out_dir=out_root,
        windows=windows,
        self_repair_package_path=self_repair_package_path,
        memory_lineage_glob=None,
    )

    # Step 4: memory seeded vs no-seed second encounters.
    memory_results = _run_memory_pairs(
        cfg=cfg,
        df=df,
        out_root=out_root,
        n_pairs=memory_pairs,
        self_repair_package_path=self_repair_package_path,
    )

    # Step 5: proof pack.
    model_hashes = []
    if gate.get("registry"):
        model_hashes.append(gate["registry"].get("package_hash", ""))

    metadata = {
        "commit_hash": _git_hash(),
        "config_hash": cfg_hash,
        "model_registry_hashes": model_hashes,
        "dataset_fingerprint": file_sha256(cfg.data.bars_path),
    }

    proof = generate_proof_pack(
        runs_root=out_root,
        out_dir=out_root / "v4_evaluation_pack",
        ablation_matrix_path=ablation["ablation_matrix_path"],
        windows=[asdict(w) if isinstance(w, EvalWindow) else w for w in windows],
        memory_results=memory_results,
        self_repair_results={
            "near_death_events": [asdict(x) for x in mined],
            "dataset_rows": int(len(train_ds)),
            "calibrator": calibrator_report,
            "failure_mode": failure_mode_report,
            "gate": gate,
        },
        metadata=metadata,
        derisk_threshold=cfg.evaluation.derisk_exposure_threshold,
    )

    summary = {
        "run_root": str(out_root),
        "metadata": metadata,
        "v3": {
            "lineage": v3_out.lineage_path,
            "metrics": v3_out.metrics,
            "stress_events": [ev.__dict__ for ev in stress_events],
        },
        "baselines": {k: v.metrics for k, v in baseline_outputs.items()},
        "self_repair": {
            "near_death_event_count": len(mined),
            "dataset_rows": int(len(train_ds)),
            "gate": gate,
            "self_repair_package_path": self_repair_package_path,
        },
        "ablation": ablation,
        "memory_results": memory_results,
        "proof_pack": proof,
    }

    out = out_root / "v4_pipeline_summary.json"
    out.write_text(json.dumps(to_jsonable(summary), indent=2, sort_keys=True), encoding="utf-8")

    LOGGER.info("v4 pipeline complete: %s", out)


if __name__ == "__main__":
    main()
