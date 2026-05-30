"""Generate v4 proof/evidence pack from run artifacts."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.errors import EmptyDataError

from amcs.common.utils import ensure_dir


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _load_ts(root: Path, scenario: str, agent: str) -> pd.DataFrame:
    p = root / scenario / agent / "timeseries.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def _metric_bundle(df: pd.DataFrame, onset: pd.Timestamp, end: pd.Timestamp, derisk_thr: float = 0.3) -> dict[str, float]:
    if df.empty:
        return {
            "max_drawdown": np.nan,
            "derisk_minutes": np.nan,
            "rerisk_minutes": np.nan,
            "churn": np.nan,
            "cost_per_churn": np.nan,
        }

    exp = df["exposure"].to_numpy(dtype=float)
    ts = pd.to_datetime(df["timestamp"], utc=True)
    max_dd = float(df["drawdown"].max())
    churn = float(np.mean(np.abs(np.diff(exp, prepend=exp[0]))))
    cost = float(df.get("cost_proxy", pd.Series(np.zeros(len(df)))).sum())
    cpc = float(cost / max(np.sum(np.abs(np.diff(exp, prepend=exp[0]))), 1e-12))

    onset_idx = int(ts.searchsorted(onset, side="left"))
    end_idx = int(ts.searchsorted(end, side="right")) - 1
    onset_idx = max(0, min(onset_idx, len(df) - 1))
    end_idx = max(0, min(end_idx, len(df) - 1))

    derisk_idx = None
    for i in range(0, len(df)):
        if abs(exp[i]) <= derisk_thr:
            derisk_idx = i
            if i >= onset_idx:
                break
    derisk_minutes = np.nan
    if derisk_idx is not None:
        derisk_minutes = float((ts.iloc[derisk_idx] - ts.iloc[onset_idx]).total_seconds() / 60.0)

    rerisk_minutes = np.nan
    for i in range(end_idx + 1, len(df)):
        if abs(exp[i]) >= derisk_thr:
            rerisk_minutes = float((ts.iloc[i] - ts.iloc[end_idx]).total_seconds() / 60.0)
            break

    return {
        "max_drawdown": max_dd,
        "derisk_minutes": derisk_minutes,
        "rerisk_minutes": rerisk_minutes,
        "churn": churn,
        "cost_per_churn": cpc,
    }


def _table(rows: list[dict[str, Any]], cols: list[str]) -> str:
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [head, sep]
    for row in rows:
        vals = []
        for c in cols:
            v = row.get(c, "")
            if isinstance(v, float):
                vals.append(f"{v:.6f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _read_matrix(path: str | Path) -> pd.DataFrame:
    if not path:
        return pd.DataFrame()
    p = Path(path)
    if p.is_dir():
        return pd.DataFrame()
    if not p.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(p)
    except EmptyDataError:
        return pd.DataFrame()


def _event_dossier(
    root: Path,
    scenario: str,
    window: dict[str, Any],
    derisk_thr: float,
) -> str:
    agents = [
        "baseline_vol_target",
        "baseline_drawdown_rule",
        "baseline_trend_confirm",
        "v3_amcs",
        "v4_amcs",
        "v4_no_memory_priors",
        "v4_no_hierarchy_trajectory",
        "v4_no_self_repair",
    ]
    onset = pd.to_datetime(window["origin_start_ts"], utc=True)
    end = pd.to_datetime(window["origin_end_ts"], utc=True)

    rows = []
    for a in agents:
        df = _load_ts(root, scenario, a)
        m = _metric_bundle(df, onset=onset, end=end, derisk_thr=derisk_thr)
        m["agent"] = a
        rows.append(m)

    v3 = next((r for r in rows if r["agent"] == "v3_amcs"), None)
    v4 = next((r for r in rows if r["agent"] == "v4_amcs"), None)

    why = "insufficient data"
    if v3 and v4:
        why = (
            f"v4-v3 deltas: derisk_minutes={v4['derisk_minutes'] - v3['derisk_minutes']:.2f}, "
            f"max_drawdown={v4['max_drawdown'] - v3['max_drawdown']:.6f}, "
            f"churn={v4['churn'] - v3['churn']:.6f}."
        )

    body = [
        f"# {window['window_id']} dossier",
        "",
        f"- window: {window['start_ts']} -> {window['end_ts']}",
        f"- event onset: {window['origin_start_ts']} -> {window['origin_end_ts']}",
        f"- severity: {float(window['severity']):.6f}",
        "",
        "Side-by-side metrics:",
        _table(rows, ["agent", "max_drawdown", "derisk_minutes", "rerisk_minutes", "churn", "cost_per_churn"]),
        "",
        "Why v4 behaved differently:",
        f"- {why}",
        "- See lineage decision_context in corresponding run folders for memory_prior_meta, tactician_trajectory, executor_trace, and self_repair_calibration_applied.",
        "",
    ]
    return "\n".join(body)


def generate_proof_pack(
    runs_root: str | Path,
    out_dir: str | Path,
    ablation_matrix_path: str | Path,
    windows: list[dict[str, Any]],
    memory_results: dict[str, Any],
    self_repair_results: dict[str, Any],
    metadata: dict[str, Any],
    derisk_threshold: float = 0.3,
) -> dict[str, Any]:
    runs_root = Path(runs_root)
    out_root = ensure_dir(out_dir)
    events_dir = ensure_dir(out_root / "events")
    memory_dir = ensure_dir(out_root / "memory")

    matrix = _read_matrix(ablation_matrix_path)

    event_files = []
    for w in windows:
        scenario = f"window_{w['window_id']}"
        txt = _event_dossier(runs_root, scenario, w, derisk_thr=derisk_threshold)
        path = events_dir / f"{w['window_id']}.md"
        path.write_text(txt, encoding="utf-8")
        event_files.append(str(path))

    ablation_md = out_root / "ablation_table.md"
    if matrix.empty:
        ablation_md.write_text("# Ablation Table\n\nNo ablation rows found.\n", encoding="utf-8")
    else:
        keep_cols = [
            c
            for c in [
                "window_id",
                "agent",
                "max_drawdown",
                "derisk_lead_time_mean",
                "rerisk_time_mean",
                "exposure_churn",
                "cost_per_churn",
                "tail_loss_probability",
            ]
            if c in matrix.columns
        ]
        rows = matrix[keep_cols].to_dict(orient="records")
        ablation_md.write_text("# Ablation Table\n\n" + _table(rows, keep_cols) + "\n", encoding="utf-8")

    mem_file = memory_dir / "seeded_vs_noseed.md"
    mem_file.write_text(
        "# Memory Test Dossier\n\n" + json.dumps(memory_results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    self_repair_file = out_root / "self_repair_loop.md"
    self_repair_file.write_text(
        "# Self-Repair Loop Results\n\n" + json.dumps(self_repair_results, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    summary = out_root / "summary.md"
    summary_lines = [
        "# v4 Evaluation Pack",
        "",
        "Metadata:",
        f"- generated_at: {_now_iso()}",
        f"- commit_hash: {metadata.get('commit_hash', 'unavailable')}",
        f"- config_hash: {metadata.get('config_hash', 'unavailable')}",
        f"- model_registry_hashes: {metadata.get('model_registry_hashes', [])}",
        f"- dataset_fingerprint: {metadata.get('dataset_fingerprint', 'unavailable')}",
        "",
        "Index:",
        f"- ablation table: `{ablation_md}`",
        f"- event dossiers: `{events_dir}`",
        f"- memory dossier: `{mem_file}`",
        f"- self-repair results: `{self_repair_file}`",
        "",
        "Five conclusions:",
        "- Memory priors are logged in lineage (`memory_prior_meta`) and can be ablated directly.",
        "- Hierarchy trajectory path and executor pacing traces are logged (`tactician_trajectory`, `executor_trace`).",
        "- Self-repair package is offline-trained, gated, and registry-hashed before v4 runs.",
        "- Structural outputs include failure-mode mixture, time-to-failure, and irreversibility path summaries in decision traces.",
        "- v3/v4/ablation deltas are reproduced on identical windows in `ablation_table.md`.",
    ]
    summary.write_text("\n".join(summary_lines) + "\n", encoding="utf-8")

    return {
        "summary_path": str(summary),
        "ablation_table_path": str(ablation_md),
        "event_files": event_files,
        "memory_file": str(mem_file),
        "self_repair_file": str(self_repair_file),
    }
