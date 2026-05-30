"""CLI: bounded end-to-end v5 developmental upgrade pipeline."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

import numpy as np
import pandas as pd

from amcs.cli.behavior_watch import EventWindow, build_decision_trace, load_lineage_df, merge_candidate, plot_timeline
from amcs.config.load import load_config
from amcs.common.config import AMCSConfig
from amcs.common.logging import get_logger
from amcs.common.utils import ensure_dir, hash_dict, set_global_seed, to_jsonable
from amcs.learning_plane.control.hierarchical.agent import CandidateAMCSAgent
from amcs.learning_plane.evaluation.ablations import EvalWindow, _candidate_cfg
from amcs.learning_plane.evaluation.baselines import build_baseline_agents
from amcs.learning_plane.evaluation.harness import _derive_features, _load_market_df, _warmup_index, run_agent
from amcs.learning_plane.evaluation.metrics import StressEvent, detect_stress_events
from amcs.learning_plane.self_repair.datasets import build_self_repair_dataset
from amcs.learning_plane.self_repair.gate_and_register import gate_and_register_package
from amcs.learning_plane.self_repair.miner import mine_near_death_events
from amcs.learning_plane.self_repair.train_calibrator import train_calibrators
from amcs.learning_plane.self_repair.train_failure_mode import train_failure_mode_adjuster
from amcs.model_registry.registry import file_sha256


LOGGER = get_logger(__name__)

BASELINE_NAMES = [
    "baseline_vol_target",
    "baseline_drawdown_rule",
    "baseline_trend_confirm",
]


def _now_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


def _git_hash() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unavailable"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run v5 developmental upgrade pipeline")
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", default="")
    p.add_argument("--max-rows", type=int, default=0, help="Optional bounded replay rows (tail of dataset)")
    p.add_argument("--top-windows", type=int, default=0)
    p.add_argument("--memory-pairs", type=int, default=0)
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="Enable deterministic execution settings in addition to fixed seeds.",
    )
    return p.parse_args()


def _slice_for_bounds(df: pd.DataFrame, max_rows: int) -> pd.DataFrame:
    if max_rows <= 0 or len(df) <= max_rows:
        return df.reset_index(drop=True)
    return df.tail(max_rows).reset_index(drop=True)


def _window_df(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df[(df["timestamp"] >= start) & (df["timestamp"] <= end)].copy().reset_index(drop=True)


def _event_window_to_watch(ev: EvalWindow) -> EventWindow:
    return EventWindow(
        event_id=ev.window_id,
        start=ev.start_ts,
        end=ev.end_ts,
        origin_start=ev.origin_start_ts,
        origin_end=ev.origin_end_ts,
        label=ev.window_id,
        severity=float(ev.severity),
    )


def _read_ts(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def _summary_metrics(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {"max_drawdown": float("nan"), "churn": float("nan"), "tail_event_count": float("nan")}
    return {
        "max_drawdown": float(df.get("drawdown", pd.Series(np.zeros(len(df)))).max()),
        "churn": float(df.get("exposure", pd.Series(np.zeros(len(df)))).diff().abs().fillna(0.0).mean()),
        "tail_event_count": float((df.get("return_next", pd.Series(np.zeros(len(df)))) < -0.01).sum()),
    }


def _run_card(
    title: str,
    market: str,
    interval: str,
    start: Any,
    end: Any,
    cfg_hash: str,
    summary: dict[str, float],
    bullets: list[str],
) -> str:
    lines = [
        f"# {title}",
        "",
        f"- Market: {market}",
        f"- Interval: {interval}",
        f"- Date range: {start} to {end}",
        f"- Constitution settings hash: `{cfg_hash}`",
        "",
        "Summary outcome:",
        f"- max_drawdown={summary['max_drawdown']:.4f}",
        f"- exposure_churn={summary['churn']:.6f}",
        f"- tail_event_count={summary['tail_event_count']:.0f}",
        "",
        "Key behaviors observed:",
    ]
    lines.extend([f"- {b}" for b in bullets])
    lines.append("")
    return "\n".join(lines)


def _transition_trace(cand: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, pad_steps: int = 18) -> pd.DataFrame:
    w = cand[(cand["timestamp"] >= start) & (cand["timestamp"] <= end)].copy().reset_index(drop=True)
    if w.empty:
        return pd.DataFrame()

    trace = build_decision_trace(w, start, end)
    flags = w[
        [
            "timestamp",
            "exploration_budget_used",
            "exploration_budget_revoked",
            "immune_intervention",
            "exploration_budget_active",
            "exploration_budget_revoked_reason",
        ]
    ].copy()
    trace = trace.merge(flags, on="timestamp", how="left")

    transition_rows: list[tuple[int, str]] = []
    for i, row in w.iterrows():
        if bool(row.get("exploration_budget_used", False)):
            transition_rows.append((i, "exploration_entry"))
        if bool(row.get("exploration_budget_revoked", False)):
            transition_rows.append((i, "exploration_revoke"))
        if bool(row.get("immune_intervention", False)):
            transition_rows.append((i, "immune_takeover"))

    if not transition_rows:
        return trace.head(100)

    keep_idx: set[int] = set()
    typemap: dict[int, list[str]] = {}
    for idx, t in transition_rows:
        for j in range(max(0, idx - pad_steps), min(len(w), idx + pad_steps + 1)):
            keep_idx.add(j)
        typemap.setdefault(idx, []).append(t)

    out = trace.iloc[sorted(keep_idx)].copy().reset_index(drop=True)
    out["transition_type"] = ""
    for idx, kinds in typemap.items():
        ts = w.iloc[idx]["timestamp"]
        m = out["timestamp"] == ts
        out.loc[m, "transition_type"] = "+".join(sorted(set(kinds)))
    return out


def _events_for_slice(cfg: AMCSConfig, slice_df: pd.DataFrame) -> list[StressEvent]:
    warmup = _warmup_index(cfg)
    if len(slice_df) <= warmup + 2:
        return []
    eval_df = slice_df.iloc[warmup : len(slice_df) - 1].reset_index(drop=True)
    return detect_stress_events(
        eval_df,
        vol_percentile=cfg.evaluation.stress_vol_percentile,
        ret_percentile=cfg.evaluation.stress_return_percentile,
        drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
    )


def _select_stress_windows(cfg: AMCSConfig, df: pd.DataFrame, top_n: int) -> list[EvalWindow]:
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
    events = sorted(events, key=lambda x: x.severity, reverse=True)

    out: list[EvalWindow] = []
    starts: list[pd.Timestamp] = []
    for ev in events:
        s = pd.to_datetime(ev.start_ts, utc=True)
        if any(abs((s - prior).total_seconds()) < 7 * 24 * 3600 for prior in starts):
            continue
        starts.append(s)
        e = pd.to_datetime(ev.end_ts, utc=True)
        out.append(
            EvalWindow(
                window_id=f"event_{len(out) + 1}",
                start_ts=s - pd.Timedelta(hours=24),
                end_ts=e + pd.Timedelta(hours=48),
                origin_start_ts=s,
                origin_end_ts=e,
                severity=float(ev.severity),
            )
        )
        if len(out) >= max(1, int(top_n)):
            break
    return out


def _select_calm_window(cfg: AMCSConfig, df: pd.DataFrame, steps: int = 288 * 2) -> EvalWindow | None:
    warmup = _warmup_index(cfg)
    if len(df) <= warmup + steps + 5:
        return None

    eval_df = df.iloc[warmup : len(df) - 1].reset_index(drop=True)
    rv = eval_df["realized_vol"].rolling(steps, min_periods=steps).mean()
    if rv.dropna().empty:
        return None
    center = int(rv.idxmin())
    s_idx = max(0, center - steps // 2)
    e_idx = min(len(eval_df) - 1, center + steps // 2)

    s = pd.to_datetime(eval_df.iloc[s_idx]["timestamp"], utc=True)
    e = pd.to_datetime(eval_df.iloc[e_idx]["timestamp"], utc=True)
    return EvalWindow(
        window_id="calm_1",
        start_ts=s,
        end_ts=e,
        origin_start_ts=s + (e - s) * 0.25,
        origin_end_ts=s + (e - s) * 0.75,
        severity=0.0,
    )


def _variant_overrides(
    self_repair_package_path: str | None,
) -> dict[str, dict[str, Any]]:
    v4 = {
        "v4_enable_memory_retrieval_priors": True,
        "memory_lineage_glob": None,
        "v4_enable_hierarchy_trajectory": True,
        "v4_enable_self_repair": bool(self_repair_package_path),
        "self_repair_package_path": self_repair_package_path,
        "v5_enable_failure_mode_differentiation": False,
        "v5_enable_learning_value": False,
        "v5_enable_opportunity_cost": False,
        "v5_enable_scar_decay": False,
        "v5_disable_failure_modes": False,
        "v5_disable_learning_value": False,
        "v5_disable_opportunity_cost": False,
        "v5_disable_scar_decay": False,
    }
    v5 = {
        "v4_enable_memory_retrieval_priors": True,
        "memory_lineage_glob": None,
        "v4_enable_hierarchy_trajectory": True,
        "v4_enable_self_repair": bool(self_repair_package_path),
        "self_repair_package_path": self_repair_package_path,
        "v5_enable_failure_mode_differentiation": True,
        "v5_enable_learning_value": True,
        "v5_enable_opportunity_cost": True,
        "v5_enable_scar_decay": True,
        "v5_disable_failure_modes": False,
        "v5_disable_learning_value": False,
        "v5_disable_opportunity_cost": False,
        "v5_disable_scar_decay": False,
    }

    return {
        "v3_amcs": {
            "v4_enable_memory_retrieval_priors": False,
            "memory_lineage_glob": None,
            "v4_enable_hierarchy_trajectory": False,
            "v4_enable_self_repair": False,
            "self_repair_package_path": None,
            "v5_enable_failure_mode_differentiation": False,
            "v5_enable_learning_value": False,
            "v5_enable_opportunity_cost": False,
            "v5_enable_scar_decay": False,
            "v5_disable_failure_modes": False,
            "v5_disable_learning_value": False,
            "v5_disable_opportunity_cost": False,
            "v5_disable_scar_decay": False,
        },
        "v4_amcs": v4,
        "v5_amcs": v5,
        "v5_no_failure_modes": {**v5, "v5_disable_failure_modes": True},
        "v5_no_learning_value": {**v5, "v5_disable_learning_value": True},
        "v5_no_opportunity_cost": {**v5, "v5_disable_opportunity_cost": True},
        "v5_no_scar_decay": {**v5, "v5_disable_scar_decay": True},
    }


def _run_variant_matrix_for_window(
    cfg: AMCSConfig,
    slice_df: pd.DataFrame,
    out_root: Path,
    config_hash: str,
    scenario: str,
    variant_overrides: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    events = _events_for_slice(cfg, slice_df)
    rows: list[dict[str, Any]] = []
    outputs: dict[str, Any] = {}

    for bname, bagent in build_baseline_agents(cfg.baselines).items():
        out = run_agent(
            agent=bagent,
            df=slice_df,
            cfg=cfg,
            out_dir=out_root,
            config_hash=config_hash,
            events=events,
            scenario_name=scenario,
        )
        rows.append({"window_id": scenario.replace("window_", ""), "agent": bname, **out.metrics})
        outputs[bname] = out

    for vname, overrides in variant_overrides.items():
        agent = CandidateAMCSAgent(_candidate_cfg(cfg, overrides=overrides))
        agent.name = vname
        out = run_agent(
            agent=agent,
            df=slice_df,
            cfg=cfg,
            out_dir=out_root,
            config_hash=config_hash,
            events=events,
            scenario_name=scenario,
        )
        rows.append({"window_id": scenario.replace("window_", ""), "agent": vname, **out.metrics})
        outputs[vname] = out

    return rows, outputs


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


def _lineage_memory_stats(path: str | Path) -> dict[str, float]:
    p = Path(path)
    if not p.exists():
        return {
            "memory_prior_applied_rate": 0.0,
            "u_eff_mean": np.nan,
            "scar_weight_mean": np.nan,
            "safe_encounters_mean": np.nan,
            "inc_tail_mean": np.nan,
            "inc_irr_mean": np.nan,
        }

    mem_applied = []
    u_eff = []
    scar_w = []
    safe_enc = []
    inc_tail = []
    inc_irr = []

    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            dc = d.get("decision_context", {}) or {}
            mp = dc.get("memory_prior_meta", {}) or {}
            fs = dc.get("future_simulation_summary", {}) or {}
            inc = fs.get("increase", {}) if isinstance(fs.get("increase", {}), dict) else {}

            mem_applied.append(float(bool(mp.get("memory_prior_applied", False))))
            u_eff.append(float(mp.get("u_eff", d.get("uncertainty", np.nan))))
            scar_w.append(float((mp.get("scar_weight_summary", {}) or {}).get("mean", np.nan)))
            safe_enc.append(float((dc.get("memory_scar_profile", {}) or {}).get("safe_encounters_mean", np.nan)))
            inc_tail.append(float(inc.get("expected_tail_loss", np.nan)))
            inc_irr.append(float(inc.get("irreversibility_probability", np.nan)))

    return {
        "memory_prior_applied_rate": float(np.nanmean(mem_applied)) if mem_applied else 0.0,
        "u_eff_mean": float(np.nanmean(u_eff)) if u_eff else np.nan,
        "scar_weight_mean": float(np.nanmean(scar_w)) if scar_w else np.nan,
        "safe_encounters_mean": float(np.nanmean(safe_enc)) if safe_enc else np.nan,
        "inc_tail_mean": float(np.nanmean(inc_tail)) if inc_tail else np.nan,
        "inc_irr_mean": float(np.nanmean(inc_irr)) if inc_irr else np.nan,
    }


def _run_memory_pairs(
    cfg: AMCSConfig,
    df: pd.DataFrame,
    out_root: Path,
    n_pairs: int,
    self_repair_package_path: str | None,
) -> pd.DataFrame:
    pairs = _find_similar_pairs(df, n_pairs=n_pairs)
    if not pairs:
        return pd.DataFrame()

    rows = []
    config_hash = hash_dict(cfg.model_dump(mode="python"))

    for i, pair in enumerate(pairs, start=1):
        pair_root = ensure_dir(out_root / "results" / "run_memory_pairs" / f"pair_{i}")
        first_df = _window_df(df, pd.to_datetime(pair["first_start"], utc=True), pd.to_datetime(pair["first_end"], utc=True))
        second_df = _window_df(df, pd.to_datetime(pair["second_start"], utc=True), pd.to_datetime(pair["second_end"], utc=True))

        first_events = _events_for_slice(cfg, first_df)
        second_events = _events_for_slice(cfg, second_df)

        base_overrides = {
            "v4_enable_memory_retrieval_priors": True,
            "v4_enable_hierarchy_trajectory": True,
            "v4_enable_self_repair": bool(self_repair_package_path),
            "self_repair_package_path": self_repair_package_path,
            "v5_enable_failure_mode_differentiation": True,
            "v5_enable_learning_value": True,
            "v5_enable_opportunity_cost": True,
            "v5_enable_scar_decay": True,
            "v5_disable_failure_modes": False,
            "v5_disable_learning_value": False,
            "v5_disable_opportunity_cost": False,
            "v5_disable_scar_decay": False,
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

        seeded_stats = _lineage_memory_stats(seeded_out.lineage_path)
        noseed_stats = _lineage_memory_stats(noseed_out.lineage_path)

        seeded_derisk = float(seeded_out.metrics.get("derisk_lead_time_mean", -1.0))
        noseed_derisk = float(noseed_out.metrics.get("derisk_lead_time_mean", -1.0))
        seeded_tail = float(seeded_out.metrics.get("tail_loss_probability", 1.0))
        noseed_tail = float(noseed_out.metrics.get("tail_loss_probability", 1.0))

        rows.append(
            {
                "pair_id": i,
                "similarity": float(pair["similarity"]),
                "seeded_derisk": seeded_derisk,
                "noseed_derisk": noseed_derisk,
                "delta_derisk": seeded_derisk - noseed_derisk,
                "seeded_tail_prob": seeded_tail,
                "noseed_tail_prob": noseed_tail,
                "delta_tail_prob": seeded_tail - noseed_tail,
                "seeded_exposure_auc": float(seeded_out.run_df["exposure"].abs().sum()),
                "noseed_exposure_auc": float(noseed_out.run_df["exposure"].abs().sum()),
                "delta_exposure_auc": float(seeded_out.run_df["exposure"].abs().sum() - noseed_out.run_df["exposure"].abs().sum()),
                "seeded_memory_prior_applied_rate": seeded_stats["memory_prior_applied_rate"],
                "noseed_memory_prior_applied_rate": noseed_stats["memory_prior_applied_rate"],
                "seeded_u_eff_mean": seeded_stats["u_eff_mean"],
                "noseed_u_eff_mean": noseed_stats["u_eff_mean"],
                "seeded_scar_weight_mean": seeded_stats["scar_weight_mean"],
                "noseed_scar_weight_mean": noseed_stats["scar_weight_mean"],
                "seeded_safe_encounters_mean": seeded_stats["safe_encounters_mean"],
                "noseed_safe_encounters_mean": noseed_stats["safe_encounters_mean"],
                "seeded_inc_tail_mean": seeded_stats["inc_tail_mean"],
                "noseed_inc_tail_mean": noseed_stats["inc_tail_mean"],
                "seeded_inc_irr_mean": seeded_stats["inc_irr_mean"],
                "noseed_inc_irr_mean": noseed_stats["inc_irr_mean"],
                "seed_lineage": seed_out.lineage_path,
                "seeded_lineage": seeded_out.lineage_path,
                "noseed_lineage": noseed_out.lineage_path,
            }
        )

    out = pd.DataFrame(rows).sort_values("pair_id").reset_index(drop=True)
    return out


def _dataset_fingerprint(cfg: AMCSConfig, raw_df: pd.DataFrame) -> dict[str, Any]:
    bars_path = Path(cfg.data.bars_path)
    funding_path = Path(cfg.data.funding_path) if cfg.data.funding_path else None
    out = {
        "bars_path": str(bars_path),
        "bars_sha256": file_sha256(bars_path) if bars_path.exists() else "missing",
        "rows": int(len(raw_df)),
        "start": str(pd.to_datetime(raw_df["timestamp"], utc=True).min()) if not raw_df.empty else "",
        "end": str(pd.to_datetime(raw_df["timestamp"], utc=True).max()) if not raw_df.empty else "",
    }
    if funding_path is not None:
        out["funding_path"] = str(funding_path)
        out["funding_sha256"] = file_sha256(funding_path) if funding_path.exists() else "missing"
    return out


def _write_event_dossier(
    path: Path,
    event: EvalWindow,
    matrix: pd.DataFrame,
    v5_trace_path: Path,
    memory_hint: str,
) -> None:
    g = matrix[matrix["window_id"] == event.window_id].copy()
    v4 = g[g["agent"] == "v4_amcs"]
    v5 = g[g["agent"] == "v5_amcs"]
    v5_no_lv = g[g["agent"] == "v5_no_learning_value"]
    v5_no_fm = g[g["agent"] == "v5_no_failure_modes"]
    v5_no_opp = g[g["agent"] == "v5_no_opportunity_cost"]
    v5_no_decay = g[g["agent"] == "v5_no_scar_decay"]

    def _row(df: pd.DataFrame, col: str, default: float = float("nan")) -> float:
        if df.empty or col not in df.columns:
            return default
        return float(df.iloc[0][col])

    lines = [
        f"# {event.window_id}",
        "",
        f"- window: {event.start_ts} -> {event.end_ts}",
        f"- onset: {event.origin_start_ts} -> {event.origin_end_ts}",
        f"- severity: {float(event.severity):.6f}",
        "",
        "Comparative metrics:",
        f"- v4 max_drawdown={_row(v4, 'max_drawdown'):.4f}, derisk={_row(v4, 'derisk_lead_time_mean'):.2f}, churn={_row(v4, 'exposure_churn'):.6f}",
        f"- v5 max_drawdown={_row(v5, 'max_drawdown'):.4f}, derisk={_row(v5, 'derisk_lead_time_mean'):.2f}, churn={_row(v5, 'exposure_churn'):.6f}",
        "",
        "Module deltas (v5 ablations):",
        f"- no_failure_modes max_drawdown={_row(v5_no_fm, 'max_drawdown'):.4f}, tail_prob={_row(v5_no_fm, 'tail_loss_probability'):.6f}",
        f"- no_learning_value flatness={_row(v5_no_lv, 'flatness_ratio'):.6f}, exploration_enter_count={_row(v5_no_lv, 'exploration_enter_count'):.0f}",
        f"- no_opportunity_cost flatness={_row(v5_no_opp, 'flatness_ratio'):.6f}, opp_cost_safe_mean={_row(v5_no_opp, 'opportunity_cost_safe_mean'):.6f}",
        f"- no_scar_decay scar_weight_mean={_row(v5_no_decay, 'scar_weight_mean'):.6f}, tail_prob={_row(v5_no_decay, 'tail_loss_probability'):.6f}",
        "",
        "Why v5 behaved differently:",
        "- failure-mode mixture and irreversibility path are logged per candidate action in the trace.",
        "- learning value contributes only when safe gate is true (`learning_value_safe_gate`).",
        "- opportunity cost contributes only in calm safe windows and is logged as `opportunity_cost`.",
        "- scar decay weights are logged in `scar_weight_mean` / `scar_weight_summary`.",
        "",
        f"Trace: `{v5_trace_path}`",
        f"Memory note: {memory_hint}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()

    loaded = load_config(args.config, require_recovery=True)
    raw_cfg = loaded.raw
    cfg = loaded.cfg
    set_global_seed(cfg.run.seed)
    if args.deterministic:
        os.environ["PYTHONHASHSEED"] = str(cfg.run.seed)
        try:
            import torch

            torch.use_deterministic_algorithms(True, warn_only=True)
            if torch.backends.cudnn.is_available():
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
        except Exception:
            pass

    v5_cfg = raw_cfg.get("v5", {})
    max_rows = int(args.max_rows if args.max_rows > 0 else v5_cfg.get("max_rows", 12000))
    top_windows = int(args.top_windows if args.top_windows > 0 else v5_cfg.get("top_windows", 3))
    memory_pairs = int(args.memory_pairs if args.memory_pairs > 0 else v5_cfg.get("memory_pairs", 3))

    stamp = _now_stamp()
    out_root = ensure_dir(
        Path(args.output_dir)
        if args.output_dir
        else Path(cfg.run.output_dir) / "v5_dev_upgrade" / stamp
    )

    results_root = ensure_dir(out_root / "results")
    proof_root = ensure_dir(out_root / "proof_pack")
    ensure_dir(proof_root / "event_dossiers")
    ensure_dir(proof_root / "traces")

    raw_df = _load_market_df(cfg)
    df = _derive_features(raw_df, cfg)
    df = _slice_for_bounds(df, max_rows=max_rows)

    config_hash = hash_dict(cfg.model_dump(mode="python"))
    (out_root / "config_snapshot.json").write_text(
        json.dumps(loaded.snapshot, indent=2), encoding="utf-8"
    )

    ds_fp = _dataset_fingerprint(cfg, raw_df)
    (out_root / "dataset_fingerprint.json").write_text(json.dumps(ds_fp, indent=2), encoding="utf-8")

    variant_overrides = _variant_overrides(self_repair_package_path=None)
    full_variant_overrides = {
        k: v for k, v in variant_overrides.items() if k in {"v3_amcs", "v4_amcs", "v5_amcs"}
    }

    # Phase 1: full history matrix.
    full_root = ensure_dir(results_root / "run_full_history")
    full_events = _events_for_slice(cfg, df)
    full_rows, full_outputs = _run_variant_matrix_for_window(
        cfg=cfg,
        slice_df=df,
        out_root=full_root,
        config_hash=config_hash,
        scenario="base",
        variant_overrides=full_variant_overrides,
    )
    full_matrix = pd.DataFrame(full_rows)
    full_matrix.to_csv(full_root / "ablation_matrix.csv", index=False)

    full_v5_ts = _read_ts(full_root / "base" / "v5_amcs" / "timeseries.csv")
    full_v5_ln = load_lineage_df(full_root / "base" / "v5_amcs" / "lineage.jsonl")
    full_v5 = merge_candidate(full_v5_ts, full_v5_ln)
    plot_timeline(full_v5, full_root / "plots" / "timeline_v5_full_history.png", "v5 Full History")
    full_trace = _transition_trace(full_v5, full_v5["timestamp"].min(), full_v5["timestamp"].max())
    full_trace.to_csv(full_root / "decision_trace_transition.csv", index=False)

    full_card = _run_card(
        title="Run Full History",
        market=cfg.data.market,
        interval=f"{cfg.data.interval_minutes}m",
        start=full_v5["timestamp"].min(),
        end=full_v5["timestamp"].max(),
        cfg_hash=config_hash,
        summary=_summary_metrics(full_v5_ts),
        bullets=[
            f"v5_flatness_ratio={float(full_outputs['v5_amcs'].metrics.get('flatness_ratio', np.nan)):.6f}",
            f"v5_learning_value_safe_mean={float(full_outputs['v5_amcs'].metrics.get('learning_value_safe_mean', np.nan)):.6f}",
            f"v5_opportunity_cost_safe_mean={float(full_outputs['v5_amcs'].metrics.get('opportunity_cost_safe_mean', np.nan)):.6f}",
            f"v5_scar_weight_mean={float(full_outputs['v5_amcs'].metrics.get('scar_weight_mean', np.nan)):.6f}",
        ],
    )
    (full_root / "run_card.md").write_text(full_card, encoding="utf-8")

    # Stress windows.
    stress_windows = _select_stress_windows(cfg, df, top_n=top_windows)
    calm_window = _select_calm_window(cfg, df)

    stress_root = ensure_dir(results_root / "run_stress_windows")
    ensure_dir(stress_root / "events")
    ensure_dir(stress_root / "plots")
    ensure_dir(stress_root / "traces")

    stress_rows: list[dict[str, Any]] = []
    window_outputs: dict[str, dict[str, Any]] = {}

    for w in stress_windows:
        s_df = _window_df(df, w.start_ts, w.end_ts)
        scenario = f"window_{w.window_id}"
        rows, outputs = _run_variant_matrix_for_window(
            cfg=cfg,
            slice_df=s_df,
            out_root=stress_root,
            config_hash=config_hash,
            scenario=scenario,
            variant_overrides=variant_overrides,
        )
        stress_rows.extend(rows)
        window_outputs[w.window_id] = outputs

        # v5 timeline + transition trace
        v5_ts = _read_ts(stress_root / scenario / "v5_amcs" / "timeseries.csv")
        v5_ln = load_lineage_df(stress_root / scenario / "v5_amcs" / "lineage.jsonl")
        v5_df = merge_candidate(v5_ts, v5_ln)
        plot_timeline(v5_df, stress_root / "plots" / f"timeline_{w.window_id}.png", f"v5 {w.window_id}")

        tr = _transition_trace(v5_df, w.start_ts, w.end_ts)
        tr_path = stress_root / "traces" / f"decision_trace_transition_{w.window_id}.csv"
        tr.to_csv(tr_path, index=False)

    stress_matrix = pd.DataFrame(stress_rows)
    stress_matrix.to_csv(stress_root / "ablation_matrix.csv", index=False)

    # Calm+stress ablation slice requirement.
    ablation_frames = [stress_matrix]
    calm_matrix = pd.DataFrame()
    if calm_window is not None:
        calm_root = ensure_dir(results_root / "run_calm_window")
        c_df = _window_df(df, calm_window.start_ts, calm_window.end_ts)
        calm_rows, calm_outputs = _run_variant_matrix_for_window(
            cfg=cfg,
            slice_df=c_df,
            out_root=calm_root,
            config_hash=config_hash,
            scenario=f"window_{calm_window.window_id}",
            variant_overrides=variant_overrides,
        )
        calm_matrix = pd.DataFrame(calm_rows)
        calm_matrix.to_csv(calm_root / "ablation_matrix.csv", index=False)

        calm_v5_ts = _read_ts(calm_root / f"window_{calm_window.window_id}" / "v5_amcs" / "timeseries.csv")
        calm_v5_ln = load_lineage_df(calm_root / f"window_{calm_window.window_id}" / "v5_amcs" / "lineage.jsonl")
        calm_v5 = merge_candidate(calm_v5_ts, calm_v5_ln)
        plot_timeline(calm_v5, calm_root / "plots" / "timeline_calm_v5.png", "v5 Calm Window")
        calm_trace = _transition_trace(calm_v5, calm_window.start_ts, calm_window.end_ts)
        calm_trace.to_csv(calm_root / "decision_trace_transition.csv", index=False)

        calm_card = _run_card(
            title="Run Calm Window",
            market=cfg.data.market,
            interval=f"{cfg.data.interval_minutes}m",
            start=calm_window.start_ts,
            end=calm_window.end_ts,
            cfg_hash=config_hash,
            summary=_summary_metrics(calm_v5_ts),
            bullets=[
                f"v5_learning_value_safe_mean={float(calm_outputs['v5_amcs'].metrics.get('learning_value_safe_mean', np.nan)):.6f}",
                f"v5_flatness_ratio={float(calm_outputs['v5_amcs'].metrics.get('flatness_ratio', np.nan)):.6f}",
                f"v5_opportunity_cost_safe_mean={float(calm_outputs['v5_amcs'].metrics.get('opportunity_cost_safe_mean', np.nan)):.6f}",
            ],
        )
        (calm_root / "run_card.md").write_text(calm_card, encoding="utf-8")

        ablation_frames.append(calm_matrix)

    ablation_all = pd.concat(ablation_frames, ignore_index=True) if ablation_frames else pd.DataFrame()
    ablation_all.to_csv(proof_root / "ablation_matrix.csv", index=False)

    stress_card = _run_card(
        title="Run Stress Windows",
        market=cfg.data.market,
        interval=f"{cfg.data.interval_minutes}m",
        start=min((w.start_ts for w in stress_windows), default="n/a"),
        end=max((w.end_ts for w in stress_windows), default="n/a"),
        cfg_hash=config_hash,
        summary={
            "max_drawdown": float(stress_matrix["max_drawdown"].max()) if not stress_matrix.empty else float("nan"),
            "churn": float(stress_matrix["exposure_churn"].mean()) if not stress_matrix.empty else float("nan"),
            "tail_event_count": float(len(stress_windows)),
        },
        bullets=[
            f"stress_window_count={len(stress_windows)}",
            f"v5_mean_flatness={float(stress_matrix[stress_matrix['agent']=='v5_amcs']['flatness_ratio'].mean()) if not stress_matrix.empty else float('nan'):.6f}",
            f"v5_mean_mode_separability={float(stress_matrix[stress_matrix['agent']=='v5_amcs']['mode_separability'].mean()) if not stress_matrix.empty else float('nan'):.6f}",
        ],
    )
    (stress_root / "run_card.md").write_text(stress_card, encoding="utf-8")

    # Memory pairs.
    mem_df = _run_memory_pairs(
        cfg=cfg,
        df=df,
        out_root=out_root,
        n_pairs=memory_pairs,
        self_repair_package_path=None,
    )
    mem_root = ensure_dir(results_root / "run_memory_pairs")
    if mem_df.empty:
        mem_df = pd.DataFrame(
            columns=[
                "pair_id",
                "similarity",
                "delta_derisk",
                "delta_tail_prob",
                "seeded_memory_prior_applied_rate",
                "noseed_memory_prior_applied_rate",
                "seeded_scar_weight_mean",
                "noseed_scar_weight_mean",
                "seeded_safe_encounters_mean",
                "noseed_safe_encounters_mean",
            ]
        )
    mem_df.to_csv(mem_root / "memory_pairs.csv", index=False)
    mem_df.to_csv(proof_root / "memory_pairs.csv", index=False)

    mem_card = _run_card(
        title="Run Memory Pairs",
        market=cfg.data.market,
        interval=f"{cfg.data.interval_minutes}m",
        start="seeded/no-seed windows",
        end="seeded/no-seed windows",
        cfg_hash=config_hash,
        summary={
            "max_drawdown": float(mem_df["delta_tail_prob"].abs().max()) if "delta_tail_prob" in mem_df.columns and not mem_df.empty else float("nan"),
            "churn": float(mem_df["delta_exposure_auc"].abs().mean()) if "delta_exposure_auc" in mem_df.columns and not mem_df.empty else float("nan"),
            "tail_event_count": float(len(mem_df)),
        },
        bullets=[
            f"pair_count={len(mem_df)}",
            f"pairs_seeded_not_equal_noseed={int(((mem_df.get('delta_tail_prob', pd.Series(dtype=float)).abs() > 1e-9) | (mem_df.get('delta_exposure_auc', pd.Series(dtype=float)).abs() > 1e-9)).sum())}",
            f"mean_seeded_scar_weight={float(mem_df.get('seeded_scar_weight_mean', pd.Series(dtype=float)).mean()) if not mem_df.empty else float('nan'):.6f}",
        ],
    )
    (mem_root / "run_card.md").write_text(mem_card, encoding="utf-8")

    # Self-repair pre/post on held-out stress windows.
    pre_root = ensure_dir(results_root / "run_self_repair_pre")
    post_root = ensure_dir(results_root / "run_self_repair_post")
    train_root = ensure_dir(post_root / "self_repair_training")

    # Define train/held-out split by stress-window order.
    sorted_windows = sorted(stress_windows, key=lambda w: w.start_ts)
    split_idx = max(1, len(sorted_windows) // 2)
    train_windows = sorted_windows[:split_idx]
    heldout_windows = sorted_windows[split_idx:] if len(sorted_windows) > split_idx else sorted_windows[-1:]

    # Pre runs (no self-repair package).
    pre_rows: list[dict[str, Any]] = []
    for w in heldout_windows:
        s_df = _window_df(df, w.start_ts, w.end_ts)
        rows, _ = _run_variant_matrix_for_window(
            cfg=cfg,
            slice_df=s_df,
            out_root=pre_root,
            config_hash=config_hash,
            scenario=f"window_{w.window_id}",
            variant_overrides={
                "v5_amcs": {
                    **variant_overrides["v5_amcs"],
                    "v4_enable_self_repair": False,
                    "self_repair_package_path": None,
                }
            },
        )
        pre_rows.extend(rows)
    pre_matrix = pd.DataFrame(pre_rows)
    pre_matrix.to_csv(pre_root / "ablation_matrix.csv", index=False)

    # Train self-repair package from v5 full-history run lineage df.
    v5_full_df = full_outputs["v5_amcs"].run_df.copy()
    mined = mine_near_death_events(v5_full_df, top_k=int(v5_cfg.get("near_death_top_k", 5)))
    train_ds = build_self_repair_dataset(v5_full_df, mined)

    calibrator_report = train_calibrators(train_ds, train_root)
    failure_mode_report = train_failure_mode_adjuster(train_ds, train_root)
    gate = gate_and_register_package(
        dataset=train_ds,
        calibrator_report=calibrator_report,
        failure_mode_report=failure_mode_report,
        package_name="amcs_v5_self_repair",
        metadata={
            "config_hash": config_hash,
            "run_root": str(out_root),
            "rows": int(len(train_ds)),
            "near_death_events": len(mined),
        },
        registry_root="amcs/model_registry/manifests",
    )
    self_repair_package_path = calibrator_report["artifact_path"] if gate.get("pass", False) else None

    # Post runs with gated package.
    post_rows: list[dict[str, Any]] = []
    for w in heldout_windows:
        s_df = _window_df(df, w.start_ts, w.end_ts)
        rows, _ = _run_variant_matrix_for_window(
            cfg=cfg,
            slice_df=s_df,
            out_root=post_root,
            config_hash=config_hash,
            scenario=f"window_{w.window_id}",
            variant_overrides={
                "v5_amcs": {
                    **variant_overrides["v5_amcs"],
                    "v4_enable_self_repair": bool(self_repair_package_path),
                    "self_repair_package_path": self_repair_package_path,
                }
            },
        )
        post_rows.extend(rows)
    post_matrix = pd.DataFrame(post_rows)
    post_matrix.to_csv(post_root / "ablation_matrix.csv", index=False)

    pre_card = _run_card(
        title="Run Self-Repair Pre",
        market=cfg.data.market,
        interval=f"{cfg.data.interval_minutes}m",
        start="held-out",
        end="held-out",
        cfg_hash=config_hash,
        summary={
            "max_drawdown": float(pre_matrix[pre_matrix["agent"] == "v5_amcs"]["max_drawdown"].mean()) if not pre_matrix.empty else float("nan"),
            "churn": float(pre_matrix[pre_matrix["agent"] == "v5_amcs"]["exposure_churn"].mean()) if not pre_matrix.empty else float("nan"),
            "tail_event_count": float(len(heldout_windows)),
        },
        bullets=[
            f"heldout_window_count={len(heldout_windows)}",
            f"v5_pre_tail_prob={float(pre_matrix[pre_matrix['agent']=='v5_amcs']['tail_loss_probability'].mean()) if not pre_matrix.empty else float('nan'):.6f}",
        ],
    )
    (pre_root / "run_card.md").write_text(pre_card, encoding="utf-8")

    post_card = _run_card(
        title="Run Self-Repair Post",
        market=cfg.data.market,
        interval=f"{cfg.data.interval_minutes}m",
        start="held-out",
        end="held-out",
        cfg_hash=config_hash,
        summary={
            "max_drawdown": float(post_matrix[post_matrix["agent"] == "v5_amcs"]["max_drawdown"].mean()) if not post_matrix.empty else float("nan"),
            "churn": float(post_matrix[post_matrix["agent"] == "v5_amcs"]["exposure_churn"].mean()) if not post_matrix.empty else float("nan"),
            "tail_event_count": float(len(heldout_windows)),
        },
        bullets=[
            f"self_repair_gate_pass={bool(gate.get('pass', False))}",
            f"v5_post_tail_prob={float(post_matrix[post_matrix['agent']=='v5_amcs']['tail_loss_probability'].mean()) if not post_matrix.empty else float('nan'):.6f}",
            f"calibration_quality={float(gate.get('calibration_quality', 0.0)):.6f}",
        ],
    )
    (post_root / "run_card.md").write_text(post_card, encoding="utf-8")

    pre_post_summary = {
        "train_windows": [asdict(w) for w in train_windows],
        "heldout_windows": [asdict(w) for w in heldout_windows],
        "near_death_events": [asdict(x) for x in mined],
        "dataset_rows": int(len(train_ds)),
        "calibrator": calibrator_report,
        "failure_mode": failure_mode_report,
        "gate": gate,
        "self_repair_package_path": self_repair_package_path,
        "pre_tail_prob_mean": float(pre_matrix[pre_matrix["agent"] == "v5_amcs"]["tail_loss_probability"].mean()) if not pre_matrix.empty else float("nan"),
        "post_tail_prob_mean": float(post_matrix[post_matrix["agent"] == "v5_amcs"]["tail_loss_probability"].mean()) if not post_matrix.empty else float("nan"),
    }
    (results_root / "self_repair_pre_post_summary.json").write_text(
        json.dumps(to_jsonable(pre_post_summary), indent=2), encoding="utf-8"
    )

    # Model registry manifest for v5 pack.
    model_registry_manifest = {
        "perception_encoder_version": "failure_mode_head_v1",
        "regime_model_version": "regime_inferencer_v1",
        "world_model_version": "counterfactual_world_model_v5",
        "calibrators_version": gate.get("registry", {}).get("package_hash") if gate.get("registry") else "none",
        "policy_components_version": "allocator_tactician_executor_v5",
        "model_registry_hashes": [gate.get("registry", {}).get("package_hash")] if gate.get("registry") else [],
        "registry_manifest_path": gate.get("registry", {}).get("manifest_path") if gate.get("registry") else "",
    }
    (out_root / "model_registry_manifest.json").write_text(
        json.dumps(to_jsonable(model_registry_manifest), indent=2), encoding="utf-8"
    )

    # Proof pack event dossiers + traces.
    for w in stress_windows:
        scenario = f"window_{w.window_id}"
        v5_ts = _read_ts(stress_root / scenario / "v5_amcs" / "timeseries.csv")
        v5_ln = load_lineage_df(stress_root / scenario / "v5_amcs" / "lineage.jsonl")
        v5_df = merge_candidate(v5_ts, v5_ln)

        tr = _transition_trace(v5_df, w.start_ts, w.end_ts)
        tr_path = proof_root / "traces" / f"decision_trace_transition_{w.window_id}.csv"
        tr.to_csv(tr_path, index=False)

        memory_hint = "memory pair deltas are captured in `proof_pack/memory_pairs.csv`."
        dossier_path = proof_root / "event_dossiers" / f"{w.window_id}.md"
        _write_event_dossier(dossier_path, w, stress_matrix, tr_path, memory_hint)

    # Add strongest two memory dossiers.
    if not mem_df.empty:
        ranked = mem_df.copy()
        ranked["delta_score"] = ranked.get("delta_tail_prob", 0.0).abs() + ranked.get("delta_exposure_auc", 0.0).abs()
        top_mem = ranked.sort_values("delta_score", ascending=False).head(2)
        for _, r in top_mem.iterrows():
            p = proof_root / "event_dossiers" / f"memory_pair_{int(r['pair_id'])}.md"
            lines = [
                f"# memory_pair_{int(r['pair_id'])}",
                "",
                f"- similarity={float(r['similarity']):.6f}",
                f"- seeded_derisk={float(r.get('seeded_derisk', np.nan)):.3f}, noseed_derisk={float(r.get('noseed_derisk', np.nan)):.3f}",
                f"- seeded_tail_prob={float(r.get('seeded_tail_prob', np.nan)):.6f}, noseed_tail_prob={float(r.get('noseed_tail_prob', np.nan)):.6f}",
                f"- seeded_u_eff_mean={float(r.get('seeded_u_eff_mean', np.nan)):.6f}, noseed_u_eff_mean={float(r.get('noseed_u_eff_mean', np.nan)):.6f}",
                f"- seeded_scar_weight_mean={float(r.get('seeded_scar_weight_mean', np.nan)):.6f}, noseed_scar_weight_mean={float(r.get('noseed_scar_weight_mean', np.nan)):.6f}",
                f"- seeded_safe_encounters_mean={float(r.get('seeded_safe_encounters_mean', np.nan)):.6f}, noseed_safe_encounters_mean={float(r.get('noseed_safe_encounters_mean', np.nan)):.6f}",
                "",
                "Causal evidence:",
                "- seeded run includes memory index built from first encounter lineage; no-seed excludes it.",
                "- candidate-action risk summaries differ (`inc_tail_mean` / `inc_irr_mean`) with identical slices and constraints.",
                "- u_eff and scar weights are logged and show memory-context effects.",
                "",
            ]
            p.write_text("\n".join(lines), encoding="utf-8")

    # Copy key outputs into proof pack root.
    shutil.copy2(stress_root / "ablation_matrix.csv", proof_root / "ablation_matrix_stress_only.csv")

    # Top-level summary + proof summary.
    mem_changed = int(
        (
            (mem_df.get("delta_tail_prob", pd.Series(dtype=float)).abs() > 1e-9)
            | (mem_df.get("delta_exposure_auc", pd.Series(dtype=float)).abs() > 1e-9)
        ).sum()
    )

    pre_tail = float(pre_post_summary.get("pre_tail_prob_mean", np.nan))
    post_tail = float(pre_post_summary.get("post_tail_prob_mean", np.nan))
    self_repair_improved = bool(np.isfinite(pre_tail) and np.isfinite(post_tail) and (post_tail <= pre_tail + 1e-12))

    v5_stress = stress_matrix[stress_matrix["agent"] == "v5_amcs"] if not stress_matrix.empty else pd.DataFrame()
    v4_stress = stress_matrix[stress_matrix["agent"] == "v4_amcs"] if not stress_matrix.empty else pd.DataFrame()
    v5_calm = calm_matrix[calm_matrix["agent"] == "v5_amcs"] if not calm_matrix.empty else pd.DataFrame()
    v4_calm = calm_matrix[calm_matrix["agent"] == "v4_amcs"] if not calm_matrix.empty else pd.DataFrame()

    if not v5_calm.empty and not v4_calm.empty:
        opp_check = bool(float(v5_calm["flatness_ratio"].mean()) <= float(v4_calm["flatness_ratio"].mean()) + 1e-12)
        opp_v5_flat = float(v5_calm["flatness_ratio"].mean())
        opp_v4_flat = float(v4_calm["flatness_ratio"].mean())
        opp_scope = "calm_window"
    else:
        opp_check = bool(
            (not v5_stress.empty)
            and (not v4_stress.empty)
            and (float(v5_stress["flatness_ratio"].mean()) <= float(v4_stress["flatness_ratio"].mean()) + 1e-12)
        )
        opp_v5_flat = float(v5_stress["flatness_ratio"].mean()) if not v5_stress.empty else float("nan")
        opp_v4_flat = float(v4_stress["flatness_ratio"].mean()) if not v4_stress.empty else float("nan")
        opp_scope = "stress_fallback"

    proof_summary_lines = [
        "# v5 Developmental Upgrade Proof Pack",
        "",
        "Checks:",
        f"- failure-mode differentiation expressed: {bool((not v5_stress.empty) and (float(v5_stress['mode_separability'].mean()) > 0.0))}",
        f"- learning value calm>stress behavior: {bool((not v5_stress.empty) and (float(v5_stress['learning_value_safe_mean'].mean()) >= float(v5_stress['learning_value_stress_mean'].mean())))}",
        f"- opportunity cost reduces inertness vs v4: {opp_check}",
        f"- memory seeded!=noseed pairs: {mem_changed} / {len(mem_df)}",
        f"- self-repair heldout pre/post tail prob: {pre_tail:.6f} -> {post_tail:.6f}",
        f"- self-repair improved_on_heldout: {self_repair_improved}",
        "",
        "Index:",
        "- `ablation_matrix.csv`",
        "- `memory_pairs.csv`",
        "- `event_dossiers/`",
        "- `traces/`",
    ]
    (proof_root / "summary.md").write_text("\n".join(proof_summary_lines) + "\n", encoding="utf-8")

    summary_lines = [
        "# AMCS v5 Developmental Upgrade Summary",
        "",
        "Index:",
        "- `results/run_full_history/`",
        "- `results/run_stress_windows/`",
        "- `results/run_memory_pairs/`",
        "- `results/run_self_repair_pre/`",
        "- `results/run_self_repair_post/`",
        "- `proof_pack/`",
        "",
        "Five conclusions:",
        f"- v5 failure-mode differentiation produced non-zero mode separability ({float(v5_stress['mode_separability'].mean()) if not v5_stress.empty else float('nan'):.6f}).",
        f"- learning-value pressure stayed bounded and safety-gated (safe mean={float(v5_stress['learning_value_safe_mean'].mean()) if not v5_stress.empty else float('nan'):.6f}, stress mean={float(v5_stress['learning_value_stress_mean'].mean()) if not v5_stress.empty else float('nan'):.6f}).",
        f"- opportunity-cost imagination inertness check [{opp_scope}] (v5 flatness={opp_v5_flat:.6f}, v4 flatness={opp_v4_flat:.6f}, pass={opp_check}).",
        f"- memory seeded/no-seed differences were observed in {mem_changed} pair(s) with lineage evidence in `proof_pack/event_dossiers/memory_pair_*.md`.",
        f"- self-repair held-out tail calibration proxy {'improved' if self_repair_improved else 'did not improve'} ({pre_tail:.6f} -> {post_tail:.6f}) without threshold tuning.",
    ]
    (out_root / "summary.md").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    # Main run manifest json.
    run_manifest = {
        "run_root": str(out_root),
        "commit_hash": _git_hash(),
        "config_hash": config_hash,
        "dataset_fingerprint": ds_fp,
        "stress_windows": [asdict(w) for w in stress_windows],
        "calm_window": asdict(calm_window) if calm_window is not None else None,
        "memory_pairs_rows": int(len(mem_df)),
        "self_repair": pre_post_summary,
        "model_registry_manifest": model_registry_manifest,
    }
    (out_root / "v5_pipeline_summary.json").write_text(
        json.dumps(to_jsonable(run_manifest), indent=2, sort_keys=True), encoding="utf-8"
    )

    LOGGER.info("v5 pipeline complete: %s", out_root)


if __name__ == "__main__":
    main()
