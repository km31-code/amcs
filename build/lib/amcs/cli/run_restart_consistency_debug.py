"""Run single vs resumed-two-chunk replay and diff boundary/runtime determinism."""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd

from amcs.config.load import load_config
from amcs.learning_plane.evaluation.harness import _derive_features, _load_market_df, _warmup_index


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Restart-consistency debug drill (single vs resumed two-chunk)")
    p.add_argument("--config", required=True)
    p.add_argument("--output-root", required=True)
    p.add_argument("--agent", default="v5_amcs")
    p.add_argument("--start-ts", required=True)
    p.add_argument("--end-ts", required=True)
    p.add_argument("--epsilon", type=float, default=1e-8)
    p.add_argument("--deterministic", action="store_true")
    return p.parse_args()


def _run(cmd: list[str]) -> None:
    subprocess.check_call(cmd)


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k in sorted(obj.keys()):
            nxt = f"{prefix}.{k}" if prefix else str(k)
            out.update(_flatten(obj[k], nxt))
        return out
    if isinstance(obj, list):
        out: dict[str, Any] = {f"{prefix}.__len__": len(obj)}
        for i, v in enumerate(obj):
            out.update(_flatten(v, f"{prefix}[{i}]"))
        return out
    return {prefix: obj}


def _same(a: Any, b: Any, tol: float = 1e-12) -> bool:
    if isinstance(a, (int, float, np.number)) and isinstance(b, (int, float, np.number)):
        if np.isnan(float(a)) and np.isnan(float(b)):
            return True
        return abs(float(a) - float(b)) <= tol
    return a == b


def _state_diff(single: dict[str, Any], chunked: dict[str, Any], cap: int = 200) -> list[dict[str, Any]]:
    fa = _flatten(single)
    fb = _flatten(chunked)
    keys = sorted(set(fa.keys()) | set(fb.keys()))
    out: list[dict[str, Any]] = []
    for k in keys:
        va = fa.get(k, "__MISSING__")
        vb = fb.get(k, "__MISSING__")
        if not _same(va, vb):
            out.append({"path": k, "single": va, "chunked": vb})
            if len(out) >= cap:
                break
    return out


def _ts_metrics(ts: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    if ts.empty:
        return out
    if "drawdown" in ts.columns:
        out["max_drawdown"] = float(ts["drawdown"].astype(float).max())
    if "exposure" in ts.columns:
        ex = ts["exposure"].astype(float)
        out["flatness_ratio"] = float((np.abs(ex.to_numpy()) <= 1e-12).mean())
        out["mean_abs_exposure"] = float(np.abs(ex.to_numpy()).mean())
    if "immune_intervention" in ts.columns:
        out["immune_intervention_rate"] = float(ts["immune_intervention"].astype(bool).mean())
    if "pnl_delta" in ts.columns:
        pnl = ts["pnl_delta"].astype(float).to_numpy()
        out["tail_loss_probability"] = float((pnl <= np.quantile(pnl, 0.05)).mean())
    return out


def main() -> None:
    args = parse_args()
    loaded = load_config(args.config, require_recovery=True)
    cfg = loaded.cfg

    raw_df = _load_market_df(cfg)
    df = _derive_features(raw_df, cfg)
    s = pd.to_datetime(args.start_ts, utc=True)
    e = pd.to_datetime(args.end_ts, utc=True)
    df = df[(df["timestamp"] >= s) & (df["timestamp"] <= e)].copy().reset_index(drop=True)
    warmup = _warmup_index(cfg)
    if len(df) <= warmup + 2:
        raise ValueError("Insufficient rows for restart debug window")
    last_idx = len(df) - 1
    n_steps = last_idx - warmup
    boundary_t = int(warmup + (n_steps // 2))
    boundary_ts = pd.to_datetime(df.iloc[boundary_t]["timestamp"], utc=True)
    first_chunk_rows = int(max(1, boundary_t - warmup))
    one_chunk_rows = int(max(1, n_steps + 1))

    out_root = Path(args.output_root)
    single_dir = out_root / "single_run"
    chunked_dir = out_root / "chunked_run"
    single_boundary_path = out_root / "single_boundary_state.json"
    chunked_initial_path = out_root / "chunked_initial_state.json"
    report_path = out_root / "restart_debug_report.json"
    out_root.mkdir(parents=True, exist_ok=True)

    common = [
        sys.executable,
        "-m",
        "amcs.cli.run_v5_life_chunks",
        "--config",
        args.config,
        "--agent",
        args.agent,
        "--start-ts",
        str(s),
        "--end-ts",
        str(e),
        "--no-final-prints",
    ]
    if args.deterministic:
        common.append("--deterministic")

    _run(
        common
        + [
            "--output-root",
            str(single_dir),
            "--chunk-rows",
            str(one_chunk_rows),
            "--stop-after-chunk",
            "1",
            "--debug-boundary-ts",
            str(boundary_ts),
            "--debug-boundary-state-path",
            str(single_boundary_path),
        ]
    )

    _run(
        common
        + [
            "--output-root",
            str(chunked_dir),
            "--chunk-rows",
            str(first_chunk_rows),
            "--stop-after-chunk",
            "1",
        ]
    )

    _run(
        common
        + [
            "--output-root",
            str(chunked_dir),
            "--resume",
            "--chunk-rows",
            str(first_chunk_rows),
            "--stop-after-chunk",
            "2",
            "--debug-initial-state-path",
            str(chunked_initial_path),
        ]
    )

    single_boundary = json.loads(single_boundary_path.read_text(encoding="utf-8"))
    chunked_initial = json.loads(chunked_initial_path.read_text(encoding="utf-8"))
    state_diffs = _state_diff(single_boundary, chunked_initial)

    single_ts = pd.read_csv(
        single_dir / "results" / "run_full_history" / "base" / args.agent / "timeseries.csv",
        low_memory=False,
    )
    chunked_ts = pd.read_csv(
        chunked_dir / "results" / "run_full_history" / "base" / args.agent / "timeseries.csv",
        low_memory=False,
    )
    if len(single_ts) != len(chunked_ts):
        raise ValueError("single/chunked timeseries row-count mismatch")
    final_equity_diff = abs(
        float(single_ts["equity"].iloc[-1]) - float(chunked_ts["equity"].iloc[-1])
    )
    alpha_cols = [c for c in single_ts.columns if c.startswith("alpha_weight_")]
    if alpha_cols:
        weights_l1_diff = float(
            np.sum(
                np.abs(
                    single_ts[alpha_cols].iloc[-1].astype(float).to_numpy()
                    - chunked_ts[alpha_cols].iloc[-1].astype(float).to_numpy()
                )
            )
        )
    else:
        weights_l1_diff = 0.0

    single_metrics = _ts_metrics(single_ts)
    chunked_metrics = _ts_metrics(chunked_ts)
    metric_diffs = {
        k: float(chunked_metrics.get(k, 0.0) - single_metrics.get(k, 0.0))
        for k in sorted(set(single_metrics.keys()) | set(chunked_metrics.keys()))
    }
    metric_max_abs = max([abs(v) for v in metric_diffs.values()] + [0.0])

    match = bool(
        final_equity_diff <= float(args.epsilon)
        and weights_l1_diff <= float(args.epsilon)
        and metric_max_abs <= float(args.epsilon)
        and len(state_diffs) == 0
    )
    report = {
        "boundary_ts": str(boundary_ts),
        "epsilon": float(args.epsilon),
        "single_run_artifact_dir": str(single_dir),
        "chunked_run_artifact_dir": str(chunked_dir),
        "state_diff_summary": state_diffs,
        "final_diffs": {
            "equity_diff": float(final_equity_diff),
            "weights_l1_diff": float(weights_l1_diff),
            "metrics_diff": metric_diffs,
        },
        "match_within_epsilon": match,
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
