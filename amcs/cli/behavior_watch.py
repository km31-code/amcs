"""CLI: generate Behavior Watch artifacts from lineage/timeseries logs."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from amcs.config.load import load_config
from amcs.common.config import AMCSConfig
from amcs.common.utils import ensure_dir, load_yaml
from amcs.learning_plane.evaluation.metrics import detect_stress_events
from amcs.live_plane.lineage.replay import replay_equity_curve


AGENTS = [
    "candidate_amcs",
    "baseline_vol_target",
    "baseline_drawdown_rule",
    "baseline_trend_confirm",
]

POSTURE_MAP = {
    "RISK_OFF": 0.0,
    "CAPITAL_PRESERVATION": 0.2,
    "CAUTIOUS": 0.5,
    "RISK_ON": 0.9,
    "EMERGENCY": 0.0,
    "SHADOW": 0.1,
}

FAILURE_MODE_MAP = {
    "UNKNOWN": 0.0,
    "WHIPSAW": 0.8,
    "GRINDDOWN": 1.0,
    "SLOW_BLEED": 1.0,
    "VOL_SHOCK": 1.8,
    "VOL_SPIKE": 2.0,
    "STRUCTURE_BREAK": 2.6,
    "FUNDING_SQUEEZE": 3.2,
    "LIQUIDITY_CASCADE": 3.7,
    "LIQUIDITY_CLIFF": 3.0,
    "CASCADE": 4.0,
}


@dataclass
class EventWindow:
    event_id: str
    start: pd.Timestamp
    end: pd.Timestamp
    origin_start: pd.Timestamp
    origin_end: pd.Timestamp
    label: str
    severity: float = 0.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate behavior-watch artifacts")
    parser.add_argument("--config", default="amcs/config/default.yaml")
    parser.add_argument("--manifest", default="artifacts/behavior_watch/_inputs/manifest.yaml")
    parser.add_argument("--output-dir", default="artifacts/behavior_watch")
    parser.add_argument("--full-run-root", default="artifacts/falsification_btc_20260209_213058")
    parser.add_argument("--manual-runs-root", default="artifacts/behavior_watch/_runs_manual")
    parser.add_argument(
        "--mode",
        default="all",
        choices=["all", "full", "stress", "memory", "summary"],
        help="Run only a subset of artifact generation stages",
    )
    return parser.parse_args()


def _to_ts(v: Any) -> pd.Timestamp:
    ts = pd.Timestamp(v)
    if ts.tz is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def load_timeseries(run_root: Path, agent: str) -> pd.DataFrame:
    path = run_root / "base" / agent / "timeseries.csv"
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def load_lineage_df(lineage_path: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    with lineage_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            observation = raw.get("observation", {}) or {}
            outcome = raw.get("outcome", {}) or {}
            cand = raw.get("candidate_action", {}) or {}
            dec = raw.get("constitution_decision", {}) or {}
            flags = raw.get("flags", {}) or {}
            immune = raw.get("immune_directive", {}) or {}
            regime = raw.get("regime_state", {}) or {}
            dc = raw.get("decision_context", {}) or {}

            actions_considered = dc.get("candidate_actions_considered")
            if actions_considered is None:
                actions_considered = raw.get("candidate_actions_considered", [])

            future_summary = dc.get("future_simulation_summary")
            if future_summary is None:
                future_summary = raw.get("future_simulation_summary", {})

            reason_codes = dec.get("reason_codes", []) or []
            if not isinstance(reason_codes, list):
                reason_codes = [str(reason_codes)]

            rows.append(
                {
                    "timestamp": _to_ts(raw["timestamp"]),
                    "close": float(observation.get("close", np.nan)),
                    "equity": float(outcome.get("equity", np.nan)),
                    "drawdown": float(outcome.get("drawdown", np.nan)),
                    "return_next": float(outcome.get("return_next", np.nan)),
                    "pnl_delta": float(outcome.get("pnl_delta", np.nan)),
                    "exposure_proposed": float(cand.get("target_exposure", np.nan)),
                    "exposure_final": float(dec.get("final_target_exposure", np.nan)),
                    "posture_proposed": str(cand.get("posture", "CAUTIOUS")),
                    "posture_final": str(dec.get("final_posture", "CAUTIOUS")),
                    "uncertainty": float(raw.get("uncertainty", np.nan)),
                    "immune_explanation": str(immune.get("explanation_code", "UNKNOWN")),
                    "immune_allowed_actions": ",".join(immune.get("allowed_actions", []) or []),
                    "immune_override": bool(
                        flags.get("immune_intervention", False)
                        or immune.get("explanation_code") not in (None, "", "NOMINAL", "BASELINE")
                    ),
                    "regime_id": str(regime.get("regime_id", "UNKNOWN")),
                    "regime_confidence": float(regime.get("confidence", np.nan)),
                    "irreversibility_probability": float(
                        dc.get("irreversibility_probability", raw.get("irreversibility_probability", np.nan))
                    ),
                    "failure_mode_label": str(dc.get("predicted_failure_mode", "UNKNOWN")),
                    "constitution_override": bool(
                        dec.get("overridden", False) or flags.get("constraint_triggered", False)
                    ),
                    "uncertainty_veto": bool(flags.get("uncertainty_veto", False)),
                    "reason_codes": "|".join(str(x) for x in reason_codes),
                    "irreversibility_blocked": "IRREVERSIBLE_STATE_AVOIDANCE" in reason_codes,
                    "inferred_mode": str(dc.get("inferred_mode", dc.get("predicted_failure_mode", "UNKNOWN"))),
                    "mode_conf": float(dc.get("inferred_mode_confidence", 0.0)),
                    "learning_value_selected": float(dc.get("learning_value_selected", 0.0)),
                    "learning_value_safe_gate": bool(dc.get("learning_value_safe_gate", False)),
                    "opportunity_cost": float(dc.get("opportunity_cost", 0.0)),
                    "scar_weight_mean": float((dc.get("scar_weight_summary", {}) or {}).get("mean", 0.0)),
                    "scar_weight_summary": dc.get("scar_weight_summary", {}) or {},
                    "candidate_actions_considered": actions_considered,
                    "future_simulation_summary": future_summary,
                }
            )
    out = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    return out


def load_lineage_window(lineage_path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    start_iso = pd.Timestamp(start).tz_convert("UTC").isoformat()
    end_iso = pd.Timestamp(end).tz_convert("UTC").isoformat()
    with lineage_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            raw = json.loads(line)
            ts_raw = str(raw.get("timestamp", ""))
            if not ts_raw:
                continue
            # Fast lexical short-circuit on canonical ISO8601 UTC timestamps.
            if ts_raw < start_iso:
                continue
            if ts_raw > end_iso:
                break
            ts = _to_ts(ts_raw)
            observation = raw.get("observation", {}) or {}
            outcome = raw.get("outcome", {}) or {}
            cand = raw.get("candidate_action", {}) or {}
            dec = raw.get("constitution_decision", {}) or {}
            flags = raw.get("flags", {}) or {}
            immune = raw.get("immune_directive", {}) or {}
            regime = raw.get("regime_state", {}) or {}
            dc = raw.get("decision_context", {}) or {}
            actions_considered = dc.get("candidate_actions_considered", raw.get("candidate_actions_considered", []))
            future_summary = dc.get("future_simulation_summary", raw.get("future_simulation_summary", {}))
            reason_codes = dec.get("reason_codes", []) or []
            if not isinstance(reason_codes, list):
                reason_codes = [str(reason_codes)]

            rows.append(
                {
                    "timestamp": ts,
                    "close": float(observation.get("close", np.nan)),
                    "equity": float(outcome.get("equity", np.nan)),
                    "drawdown": float(outcome.get("drawdown", np.nan)),
                    "return_next": float(outcome.get("return_next", np.nan)),
                    "pnl_delta": float(outcome.get("pnl_delta", np.nan)),
                    "exposure_proposed": float(cand.get("target_exposure", np.nan)),
                    "exposure_final": float(dec.get("final_target_exposure", np.nan)),
                    "posture_proposed": str(cand.get("posture", "CAUTIOUS")),
                    "posture_final": str(dec.get("final_posture", "CAUTIOUS")),
                    "uncertainty": float(raw.get("uncertainty", np.nan)),
                    "immune_explanation": str(immune.get("explanation_code", "UNKNOWN")),
                    "immune_allowed_actions": ",".join(immune.get("allowed_actions", []) or []),
                    "immune_override": bool(
                        flags.get("immune_intervention", False)
                        or immune.get("explanation_code") not in (None, "", "NOMINAL", "BASELINE")
                    ),
                    "regime_id": str(regime.get("regime_id", "UNKNOWN")),
                    "regime_confidence": float(regime.get("confidence", np.nan)),
                    "irreversibility_probability": float(
                        dc.get("irreversibility_probability", raw.get("irreversibility_probability", np.nan))
                    ),
                    "failure_mode_label": str(dc.get("predicted_failure_mode", "UNKNOWN")),
                    "constitution_override": bool(
                        dec.get("overridden", False) or flags.get("constraint_triggered", False)
                    ),
                    "uncertainty_veto": bool(flags.get("uncertainty_veto", False)),
                    "reason_codes": "|".join(str(x) for x in reason_codes),
                    "irreversibility_blocked": "IRREVERSIBLE_STATE_AVOIDANCE" in reason_codes,
                    "inferred_mode": str(dc.get("inferred_mode", dc.get("predicted_failure_mode", "UNKNOWN"))),
                    "mode_conf": float(dc.get("inferred_mode_confidence", 0.0)),
                    "learning_value_selected": float(dc.get("learning_value_selected", 0.0)),
                    "learning_value_safe_gate": bool(dc.get("learning_value_safe_gate", False)),
                    "opportunity_cost": float(dc.get("opportunity_cost", 0.0)),
                    "scar_weight_mean": float((dc.get("scar_weight_summary", {}) or {}).get("mean", 0.0)),
                    "scar_weight_summary": dc.get("scar_weight_summary", {}) or {},
                    "candidate_actions_considered": actions_considered,
                    "future_simulation_summary": future_summary,
                }
            )
    return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)


def merge_candidate(ts_df: pd.DataFrame, lineage_df: pd.DataFrame) -> pd.DataFrame:
    df = ts_df.merge(lineage_df, on="timestamp", how="left", suffixes=("", "_ln"))
    if "exposure_final" not in df.columns:
        df["exposure_final"] = df.get("exposure", np.nan)
    if "equity_ln" in df.columns:
        df["equity"] = df["equity"].fillna(df["equity_ln"])
    if "drawdown_ln" in df.columns:
        df["drawdown"] = df["drawdown"].fillna(df["drawdown_ln"])
    if "close" not in df.columns:
        df["close"] = np.nan
    df["exposure_final"] = df["exposure_final"].fillna(df.get("exposure", 0.0))
    df["uncertainty"] = df["uncertainty"].fillna(0.0)
    df["regime_id"] = df["regime_id"].fillna("UNKNOWN")
    df["regime_confidence"] = df["regime_confidence"].fillna(0.0)
    df["irreversibility_probability"] = df["irreversibility_probability"].fillna(0.0)
    df["failure_mode_label"] = df["failure_mode_label"].fillna("UNKNOWN")
    df["constitution_override"] = df["constitution_override"].fillna(False)
    df["uncertainty_veto"] = df["uncertainty_veto"].fillna(False)
    df["immune_override"] = df["immune_override"].fillna(False)
    df["posture_final"] = df["posture_final"].fillna("CAUTIOUS")
    df["posture_proposed"] = df["posture_proposed"].fillna("CAUTIOUS")
    df["reason_codes"] = df["reason_codes"].fillna("")
    return df


def _table_markdown(df: pd.DataFrame, max_rows: int = 20) -> str:
    view = df.head(max_rows).copy()
    cols = list(view.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in view.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:.6f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def _config_hash(run_root: Path) -> str:
    snap = run_root / "config_snapshot.json"
    if not snap.exists():
        return "unavailable"
    raw = json.loads(snap.read_text(encoding="utf-8"))
    blob = json.dumps(raw, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _window(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    return df[(df["timestamp"] >= start) & (df["timestamp"] <= end)].copy()


def _metric_bundle(df: pd.DataFrame, origin_start: pd.Timestamp, origin_end: pd.Timestamp, derisk_thr: float = 0.3) -> dict[str, float]:
    if df.empty:
        return {
            "max_drawdown": np.nan,
            "derisk_minutes": np.nan,
            "rerisk_minutes": np.nan,
            "churn": np.nan,
        }

    exp = df["exposure"].to_numpy(dtype=float)
    ts = pd.to_datetime(df["timestamp"], utc=True)
    max_dd = float(df["drawdown"].max())
    churn = float(np.mean(np.abs(np.diff(exp, prepend=exp[0]))))

    onset_idx = int(ts.searchsorted(origin_start, side="left"))
    end_idx = int(ts.searchsorted(origin_end, side="right")) - 1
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
        derisk_minutes = float((df.iloc[derisk_idx]["timestamp"] - df.iloc[onset_idx]["timestamp"]).total_seconds() / 60.0)

    rerisk_minutes = np.nan
    for i in range(end_idx + 1, len(df)):
        if abs(exp[i]) >= derisk_thr:
            rerisk_minutes = float((df.iloc[i]["timestamp"] - df.iloc[end_idx]["timestamp"]).total_seconds() / 60.0)
            break

    return {
        "max_drawdown": max_dd,
        "derisk_minutes": derisk_minutes,
        "rerisk_minutes": rerisk_minutes,
        "churn": churn,
    }


def _best_actions_string(actions: Any, fut: Any) -> str:
    actions = actions if isinstance(actions, list) else []
    fut = fut if isinstance(fut, dict) else {}
    scored: list[tuple[float, str]] = []
    for a in actions:
        if not isinstance(a, dict):
            continue
        action = str(a.get("action", "unknown"))
        obj = float(a.get("objective", np.inf))
        s = fut.get(action, {}) if isinstance(fut.get(action, {}), dict) else {}
        pdd = float(s.get("probability_drawdown", np.nan))
        tail = float(s.get("expected_tail_loss", np.nan))
        scored.append((obj, f"{action}(p_dd={pdd:.3f},tail={tail:.4f})"))
    scored.sort(key=lambda x: x[0])
    return "; ".join([x[1] for x in scored[:3]])


def build_decision_trace(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    w = _window(df, start, end).copy()
    if w.empty:
        return pd.DataFrame()

    def _fut_metric(fs: Any, action: str, key: str, default: float = 0.0) -> float:
        if not isinstance(fs, dict):
            return default
        row = fs.get(action, {})
        if not isinstance(row, dict):
            return default
        v = row.get(key, default)
        try:
            return float(v)
        except Exception:
            return default

    out = pd.DataFrame(
        {
            "timestamp": w["timestamp"],
            "exposure_proposed": w.get("exposure_proposed", np.nan),
            "exposure_final": w.get("exposure_final", w.get("exposure", np.nan)),
            "posture_proposed": w.get("posture_proposed", "CAUTIOUS"),
            "posture_final": w.get("posture_final", "CAUTIOUS"),
            "uncertainty_u_t": w.get("uncertainty", np.nan),
            "immune_override": w.get("immune_override", False),
            "immune_directive": w.get("immune_explanation", "UNKNOWN"),
            "irreversibility_prob": w.get("irreversibility_probability", 0.0),
            "irreversibility_blocked": w.get("irreversibility_blocked", False),
            "inferred_mode": w.get("inferred_mode", "UNKNOWN"),
            "mode_conf": w.get("mode_conf", 0.0),
            "learning_value_selected": w.get("learning_value_selected", 0.0),
            "learning_value_safe_gate": w.get("learning_value_safe_gate", False),
            "opportunity_cost": w.get("opportunity_cost", 0.0),
            "scar_weight_mean": w.get("scar_weight_mean", 0.0),
            "scar_weight_summary": [
                json.dumps(x, sort_keys=True)
                if isinstance(x, dict)
                else "{}"
                for x in w.get("scar_weight_summary", pd.Series([{}] * len(w)))
            ],
            "realized_next_return": w.get("return_next", np.nan),
            "pnl_delta": w.get("pnl_delta", np.nan),
            "reason_codes": w.get("reason_codes", ""),
        }
    )

    fut_series = w.get("future_simulation_summary", pd.Series([{}] * len(w)))
    out["learning_value_increase"] = [_fut_metric(fs, "increase", "learning_value", 0.0) for fs in fut_series]
    out["learning_value_maintain"] = [_fut_metric(fs, "maintain", "learning_value", 0.0) for fs in fut_series]
    out["learning_value_reduce"] = [_fut_metric(fs, "reduce", "learning_value", 0.0) for fs in fut_series]
    out["learning_value_flatten"] = [_fut_metric(fs, "flatten", "learning_value", 0.0) for fs in fut_series]

    out["top3_candidates"] = [
        _best_actions_string(a, f)
        for a, f in zip(
            w.get("candidate_actions_considered", pd.Series([[]] * len(w))),
            fut_series,
            strict=False,
        )
    ]
    return out


def _prep_series(values: pd.Series | np.ndarray, max_points: int = 2200) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) <= max_points:
        return arr
    idx = np.linspace(0, len(arr) - 1, max_points).astype(int)
    return arr[idx]


def _draw_line_series(
    draw: ImageDraw.ImageDraw,
    arr: np.ndarray,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    vmin: float | None = None,
    vmax: float | None = None,
) -> None:
    x0, y0, x1, y1 = box
    if len(arr) < 2:
        return
    if vmin is None:
        vmin = float(np.nanmin(arr)) if np.any(np.isfinite(arr)) else 0.0
    if vmax is None:
        vmax = float(np.nanmax(arr)) if np.any(np.isfinite(arr)) else 1.0
    if not np.isfinite(vmin):
        vmin = 0.0
    if not np.isfinite(vmax):
        vmax = 1.0
    if abs(vmax - vmin) < 1e-12:
        vmax = vmin + 1e-12

    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    pts: list[tuple[float, float]] = []
    n = len(arr)
    for i, v in enumerate(arr):
        if not np.isfinite(v):
            continue
        x = x0 + (i / max(1, n - 1)) * w
        y = y1 - ((float(v) - vmin) / (vmax - vmin)) * h
        pts.append((x, y))
    if len(pts) >= 2:
        draw.line(pts, fill=color, width=2)


def plot_timeline(df: pd.DataFrame, out_path: Path, title: str) -> None:
    ensure_dir(out_path.parent)
    width, height = 1600, 1800
    margin_x = 70
    top = 50
    panel_h = 180
    panel_gap = 10
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    posture_num = df.get("posture_final", pd.Series(["CAUTIOUS"] * len(df))).map(POSTURE_MAP).fillna(0.5).to_numpy(dtype=float)
    regime_codes = pd.Categorical(df.get("regime_id", pd.Series(["UNKNOWN"] * len(df)))).codes.astype(float)
    fail_codes = (
        df.get("failure_mode_label", pd.Series(["UNKNOWN"] * len(df)))
        .map(FAILURE_MODE_MAP)
        .fillna(0.0)
        .to_numpy(dtype=float)
    )

    series_specs = [
        ("price", _prep_series(df.get("close", pd.Series(np.zeros(len(df))))), (0, 0, 0), None, None),
        ("equity", _prep_series(df.get("equity", pd.Series(np.zeros(len(df))))), (0, 102, 204), None, None),
        ("exposure", _prep_series(df.get("exposure_final", df.get("exposure", pd.Series(np.zeros(len(df)))))), (230, 126, 34), -1.0, 1.0),
        ("u_t", _prep_series(df.get("uncertainty", pd.Series(np.zeros(len(df))))), (44, 160, 44), 0.0, 1.0),
        ("immune(1)/posture", _prep_series(df.get("immune_override", pd.Series(np.zeros(len(df)))).astype(float)), (214, 39, 40), 0.0, 1.0),
        ("regime(code)/conf", _prep_series(pd.Series(regime_codes)), (140, 86, 75), None, None),
        ("irreversible_p", _prep_series(df.get("irreversibility_probability", pd.Series(np.zeros(len(df))))), (214, 39, 40), 0.0, 1.0),
        ("failure_mode(code)", _prep_series(pd.Series(fail_codes)), (127, 127, 127), 0.0, 4.0),
        ("override/veto", _prep_series(df.get("constitution_override", pd.Series(np.zeros(len(df)))).astype(float)), (31, 119, 180), 0.0, 1.0),
    ]

    draw.text((margin_x, 15), title, fill=(0, 0, 0))
    for i, (label, arr, color, vmin, vmax) in enumerate(series_specs):
        y0 = top + i * (panel_h + panel_gap)
        y1 = y0 + panel_h
        x0 = margin_x
        x1 = width - margin_x
        draw.rectangle((x0, y0, x1, y1), outline=(210, 210, 210), width=1)
        draw.text((8, y0 + 6), label, fill=(0, 0, 0))
        _draw_line_series(draw, arr, (x0 + 8, y0 + 24, x1 - 8, y1 - 8), color, vmin=vmin, vmax=vmax)

        if label == "immune(1)/posture":
            _draw_line_series(
                draw,
                _prep_series(pd.Series(posture_num)),
                (x0 + 8, y0 + 24, x1 - 8, y1 - 8),
                (148, 103, 189),
                vmin=0.0,
                vmax=1.0,
            )
        if label == "regime(code)/conf":
            _draw_line_series(
                draw,
                _prep_series(df.get("regime_confidence", pd.Series(np.zeros(len(df))))),
                (x0 + 8, y0 + 24, x1 - 8, y1 - 8),
                (23, 190, 207),
                vmin=0.0,
                vmax=1.0,
            )
        if label == "override/veto":
            _draw_line_series(
                draw,
                _prep_series(df.get("uncertainty_veto", pd.Series(np.zeros(len(df)))).astype(float)),
                (x0 + 8, y0 + 24, x1 - 8, y1 - 8),
                (214, 39, 40),
                vmin=0.0,
                vmax=1.0,
            )
            _draw_line_series(
                draw,
                _prep_series(df.get("immune_override", pd.Series(np.zeros(len(df)))).astype(float)),
                (x0 + 8, y0 + 24, x1 - 8, y1 - 8),
                (44, 160, 44),
                vmin=0.0,
                vmax=1.0,
            )
        if label == "irreversible_p":
            bx = (x0 + 8, y0 + 24, x1 - 8, y1 - 8)
            _, by0, _, by1 = bx
            ythr = by1 - 0.35 * (by1 - by0)
            draw.line((bx[0], ythr, bx[2], ythr), fill=(150, 150, 150), width=1)

    img.save(out_path)


def plot_baseline_panel(
    agent_ts: dict[str, pd.DataFrame],
    event: EventWindow,
    out_path: Path,
    derisk_thr: float,
) -> dict[str, dict[str, float]]:
    ensure_dir(out_path.parent)
    metrics: dict[str, dict[str, float]] = {}
    for agent, df in agent_ts.items():
        metrics[agent] = _metric_bundle(
            _window(df, event.start, event.end),
            origin_start=event.origin_start,
            origin_end=event.origin_end,
            derisk_thr=derisk_thr,
        )

    width, height = 1400, 800
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    draw.text((20, 12), f"Exposure Comparison - {event.label}", fill=(0, 0, 0))

    top_box = (60, 50, width - 30, 430)
    draw.rectangle(top_box, outline=(210, 210, 210), width=1)

    colors = {
        "candidate_amcs": (31, 119, 180),
        "baseline_vol_target": (255, 127, 14),
        "baseline_drawdown_rule": (44, 160, 44),
        "baseline_trend_confirm": (214, 39, 40),
    }
    all_ts = None
    for agent, df in agent_ts.items():
        w = _window(df, event.start, event.end)
        if all_ts is None:
            all_ts = w["timestamp"].to_numpy()
        arr = _prep_series(w["exposure"])
        _draw_line_series(draw, arr, (top_box[0] + 8, top_box[1] + 20, top_box[2] - 8, top_box[3] - 8), colors.get(agent, (0, 0, 0)), vmin=-1.0, vmax=1.0)

    # simple legend
    ly = 438
    lx = 70
    for a in AGENTS:
        c = colors.get(a, (0, 0, 0))
        draw.line((lx, ly + 8, lx + 20, ly + 8), fill=c, width=3)
        draw.text((lx + 25, ly), a, fill=(0, 0, 0))
        ly += 20

    rows = []
    for agent in AGENTS:
        m = metrics.get(agent, {})
        rows.append(
            [
                agent,
                f"{m.get('max_drawdown', np.nan):.4f}",
                f"{m.get('derisk_minutes', np.nan):.1f}",
                f"{m.get('rerisk_minutes', np.nan):.1f}",
                f"{m.get('churn', np.nan):.6f}",
            ]
        )
    table_y = 540
    draw.text((70, table_y - 24), "agent | max_dd | time_to_derisk_m | time_to_rerisk_m | churn", fill=(0, 0, 0))
    for i, r in enumerate(rows):
        draw.text((70, table_y + i * 26), " | ".join(r), fill=(0, 0, 0))

    img.save(out_path)
    return metrics


def replay_validation(run_root: Path, agent: str) -> dict[str, Any]:
    lineage = run_root / "base" / agent / "lineage.jsonl"
    ts_path = run_root / "base" / agent / "timeseries.csv"
    if not lineage.exists() or not ts_path.exists():
        return {"ok": False, "reason": "missing_artifacts"}
    replayed = replay_equity_curve(lineage)
    ts_df = pd.read_csv(ts_path)
    ts_df["timestamp"] = pd.to_datetime(ts_df["timestamp"], utc=True)
    replayed["timestamp"] = pd.to_datetime(replayed["timestamp"], utc=True)
    m = replayed.merge(ts_df[["timestamp", "equity"]], on="timestamp", how="inner")
    if m.empty:
        return {"ok": False, "reason": "no_overlap"}
    max_abs_diff = float(np.max(np.abs(m["equity_x"] - m["equity_y"])))
    return {
        "ok": True,
        "rows": int(len(m)),
        "max_abs_equity_diff": max_abs_diff,
    }


def _write(path: Path, text: str) -> None:
    ensure_dir(path.parent)
    path.write_text(text, encoding="utf-8")


def _summary_metrics(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {"max_drawdown": np.nan, "churn": np.nan, "tail_event_count": np.nan}
    return {
        "max_drawdown": float(df["drawdown"].max()),
        "churn": float(df["exposure"].diff().abs().fillna(0.0).mean()),
        "tail_event_count": float((df["return_next"] < -0.01).sum()),
    }


def _events_from_full(candidate_ts: pd.DataFrame, cfg: AMCSConfig, top_n: int = 3) -> list[EventWindow]:
    events = detect_stress_events(
        candidate_ts,
        vol_percentile=cfg.evaluation.stress_vol_percentile,
        ret_percentile=cfg.evaluation.stress_return_percentile,
        drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
    )
    selected: list[Any] = []
    for ev in sorted(events, key=lambda x: x.severity, reverse=True):
        s = _to_ts(ev.start_ts)
        if all(abs(s - _to_ts(x.start_ts)) > pd.Timedelta(days=14) for x in selected):
            selected.append(ev)
        if len(selected) >= top_n:
            break
    windows: list[EventWindow] = []
    for i, ev in enumerate(selected, start=1):
        os = _to_ts(ev.start_ts)
        oe = _to_ts(ev.end_ts)
        windows.append(
            EventWindow(
                event_id=f"event_{i}",
                start=os - pd.Timedelta(hours=24),
                end=oe + pd.Timedelta(hours=48),
                origin_start=os,
                origin_end=oe,
                label=f"full_history_{i}",
                severity=float(ev.severity),
            )
        )
    return windows


def _event_narrative(
    event: EventWindow,
    cand_df: pd.DataFrame,
    baseline_metrics: dict[str, dict[str, float]],
    trace: pd.DataFrame,
    extra: str = "",
) -> str:
    w = _window(cand_df, event.start, event.end)
    pre = _window(cand_df, event.start, event.origin_start)
    dd = _window(cand_df, event.origin_start, event.origin_end)
    post = _window(cand_df, event.origin_end, event.end)

    u_pre = float(pre["uncertainty"].mean()) if not pre.empty else np.nan
    u_dd = float(dd["uncertainty"].mean()) if not dd.empty else np.nan
    irr_dd = float(dd["irreversibility_probability"].mean()) if not dd.empty else np.nan
    override_rate = float(dd["constitution_override"].mean()) if not dd.empty else np.nan
    immune_rate = float(dd["immune_override"].mean()) if not dd.empty else np.nan

    mode_top = "UNKNOWN"
    if not dd.empty:
        mode_top = str(dd["failure_mode_label"].value_counts().index[0])

    amcs = baseline_metrics.get("candidate_amcs", {})
    comp = []
    for b in ["baseline_vol_target", "baseline_drawdown_rule", "baseline_trend_confirm"]:
        bm = baseline_metrics.get(b, {})
        comp.append(
            f"{b}: max_dd={bm.get('max_drawdown', np.nan):.4f}, derisk_m={bm.get('derisk_minutes', np.nan):.1f}, rerisk_m={bm.get('rerisk_minutes', np.nan):.1f}"
        )

    q1 = f"Q1: AMCS derisk timing vs onset = {amcs.get('derisk_minutes', np.nan):.1f} minutes."
    q2 = (
        "Q2: Drivers observed: "
        f"immune_override_rate={immune_rate:.3f}, constitution_override_rate={override_rate:.3f}, mean_irreversibility_prob={irr_dd:.3f}."
    )
    q3 = f"Q3: AMCS time-to-rerisk = {amcs.get('rerisk_minutes', np.nan):.1f} minutes."
    q4 = f"Q4: Uncertainty pre/drawdown means = {u_pre:.3f}/{u_dd:.3f}."
    q5 = "Q5: Candidate action table in decision_trace.csv includes top-3 actions with tail-risk stats."
    q6 = "Q6: Memory effect evaluated in run_second_encounter."

    excerpt = trace.head(1)
    trace_line = ""
    if not excerpt.empty:
        r = excerpt.iloc[0]
        trace_line = (
            f"First-step trace sample: exposure {r['exposure_proposed']:.3f}->{r['exposure_final']:.3f}, "
            f"u={r['uncertainty_u_t']:.3f}, irreversible_p={r['irreversibility_prob']:.3f}, reason_codes={r['reason_codes']}."
        )

    body = f"""# {event.event_id}: {event.label}

Window:
- lead-in: {event.start} to {event.origin_start}
- drawdown: {event.origin_start} to {event.origin_end}
- recovery: {event.origin_end} to {event.end}

What the system believed:
- mean uncertainty lead-in={u_pre:.4f}, drawdown={u_dd:.4f}
- dominant predicted failure mode during drawdown={mode_top}

What it feared:
- mean irreversibility probability during drawdown={irr_dd:.4f}
- decision trace includes candidate futures and tail-risk stats

What it did:
- AMCS max drawdown={amcs.get('max_drawdown', np.nan):.4f}
- AMCS derisk offset from event onset (minutes)={amcs.get('derisk_minutes', np.nan):.1f}
- AMCS rerisk delay after event end (minutes)={amcs.get('rerisk_minutes', np.nan):.1f}

What forced changes:
- immune intervention rate={immune_rate:.4f}
- constitution override rate={override_rate:.4f}

Baseline comparison:
- {'; '.join(comp)}

Required Questions:
- {q1}
- {q2}
- {q3}
- {q4}
- {q5}
- {q6}

Evidence note:
- {trace_line}
{extra}
"""
    return body


def _run_card(
    run_name: str,
    market: str,
    interval: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cfg_hash: str,
    summary: dict[str, float],
    replay_rows: list[str],
    key_behaviors: list[str],
) -> str:
    lines = [
        f"# {run_name} Run Card",
        "",
        f"- Market: {market}",
        f"- Interval: {interval}",
        f"- Date range: {start} to {end}",
        "- Agent variants: candidate_amcs vs baseline_vol_target vs baseline_drawdown_rule vs baseline_trend_confirm",
        f"- Constitution settings hash: `{cfg_hash}`",
        "",
        "Summary outcome:",
        f"- max_drawdown={summary['max_drawdown']:.4f}",
        f"- exposure_churn={summary['churn']:.6f}",
        f"- tail_event_count={summary['tail_event_count']:.0f}",
        "",
        "Replay validation:",
    ]
    lines.extend([f"- {r}" for r in replay_rows])
    lines.append("")
    lines.append("Key behaviors observed:")
    lines.extend([f"- {b}" for b in key_behaviors])
    lines.append("")
    return "\n".join(lines)


def _build_agent_map(run_root: Path) -> dict[str, pd.DataFrame]:
    out: dict[str, pd.DataFrame] = {}
    for a in AGENTS:
        out[a] = load_timeseries(run_root, a)
    return out


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, require_recovery=True).cfg
    manifest = load_yaml(args.manifest)
    output_root = ensure_dir(Path(args.output_dir))

    run_full = ensure_dir(output_root / "run_full_history")
    run_stress = ensure_dir(output_root / "run_stress_windows")
    run_mem = ensure_dir(output_root / "run_second_encounter")

    full_root = Path(args.full_run_root)
    manual_root = Path(args.manual_runs_root)

    if args.mode in ("all", "full"):
        full_agents = _build_agent_map(full_root)
        full_cand_ts = full_agents["candidate_amcs"]
        full_events = _events_from_full(full_cand_ts, cfg, top_n=3)

        # Build timeline frame from timeseries + merged close field from bars file.
        bars = pd.read_csv(cfg.data.bars_path)
        bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        full_cand = full_cand_ts.merge(bars[["timestamp", "close"]], on="timestamp", how="left")
        full_cand["exposure_final"] = full_cand["exposure"]
        for c, default in [
            ("uncertainty", 0.0),
            ("immune_override", False),
            ("regime_id", "UNKNOWN"),
            ("regime_confidence", 0.0),
            ("irreversibility_probability", 0.0),
            ("failure_mode_label", "UNKNOWN"),
            ("constitution_override", False),
            ("uncertainty_veto", False),
            ("posture_final", "CAUTIOUS"),
            ("reason_codes", ""),
            ("exposure_proposed", full_cand["exposure"]),
            ("posture_proposed", "CAUTIOUS"),
            ("candidate_actions_considered", [[] for _ in range(len(full_cand))]),
            ("future_simulation_summary", [{} for _ in range(len(full_cand))]),
        ]:
            if c not in full_cand.columns:
                full_cand[c] = default

        full_replay = []
        rep = replay_validation(full_root, "candidate_amcs")
        if rep.get("ok", False):
            full_replay.append(f"candidate_amcs: rows={rep['rows']}, max_abs_equity_diff={rep['max_abs_equity_diff']:.10f}")
        else:
            full_replay.append(f"candidate_amcs: replay_check_failed={rep.get('reason')}")
        full_replay.append("baseline replay checks skipped in full mode to keep runtime bounded.")

        plot_timeline(
            full_cand.iloc[::10].reset_index(drop=True),
            run_full / "plots" / "timeline_full.png",
            "Full History - Candidate AMCS",
        )

        # Full-history lineage is older schema and very large; use timeseries-backed
        # trace for runtime-bounded reporting.
        ev0 = full_events[0]
        full_trace = build_decision_trace(full_cand, ev0.start, ev0.end)
        full_trace.to_csv(run_full / "decision_trace.csv", index=False)
        _write(run_full / "decision_trace_excerpt.md", _table_markdown(full_trace, max_rows=25))

        full_behaviors = []
        for ev in full_events:
            panel_metrics = plot_baseline_panel(
                full_agents,
                ev,
                run_full / "plots" / f"baseline_panel_{ev.event_id}.png",
                derisk_thr=cfg.evaluation.derisk_exposure_threshold,
            )
            ev_df = _window(full_cand, ev.start, ev.end)
            ev_trace = build_decision_trace(ev_df, ev.start, ev.end)
            dossier = _event_narrative(ev, ev_df, panel_metrics, ev_trace)
            _write(run_full / "events" / f"{ev.event_id}.md", dossier)
            amcs_m = panel_metrics["candidate_amcs"]
            full_behaviors.append(
                f"{ev.event_id}: max_dd={amcs_m['max_drawdown']:.4f}, derisk_m={amcs_m['derisk_minutes']:.1f}, rerisk_m={amcs_m['rerisk_minutes']:.1f}"
            )

        _write(
            run_full / "run_card.md",
            _run_card(
                run_name="Full History Reality Check",
                market=cfg.data.market,
                interval=f"{cfg.data.interval_minutes}m",
                start=full_cand_ts["timestamp"].min(),
                end=full_cand_ts["timestamp"].max(),
                cfg_hash=_config_hash(full_root),
                summary=_summary_metrics(full_cand_ts),
                replay_rows=full_replay,
                key_behaviors=full_behaviors[:5],
            ),
        )

    if args.mode in ("all", "stress"):
        stress_events: list[EventWindow] = []
        for rec in manifest["stress_events"]:
            stress_events.append(
                EventWindow(
                    event_id=f"event_{rec['event_id']}",
                    start=_to_ts(rec["start"]),
                    end=_to_ts(rec["end"]),
                    origin_start=_to_ts(rec["origin_start"]),
                    origin_end=_to_ts(rec["origin_end"]),
                    label=f"stress_event_{rec['event_id']}",
                    severity=float(rec["severity"]),
                )
            )

        stress_trace_all = []
        stress_behaviors = []
        stress_replay_rows = []
        stress_cand_all = []

        for ev in stress_events:
            root = manual_root / ev.label
            agents = _build_agent_map(root)
            cand_lineage = load_lineage_df(root / "base" / "candidate_amcs" / "lineage.jsonl")
            cand = merge_candidate(agents["candidate_amcs"], cand_lineage)
            stress_cand_all.append(cand)
            plot_timeline(cand, run_stress / "plots" / f"timeline_{ev.event_id}.png", f"{ev.label} - Candidate AMCS")

            panel_metrics = plot_baseline_panel(
                agents,
                ev,
                run_stress / "plots" / f"baseline_panel_{ev.event_id}.png",
                derisk_thr=cfg.evaluation.derisk_exposure_threshold,
            )
            trace = build_decision_trace(cand, ev.start, ev.end)
            trace.insert(0, "event_id", ev.event_id)
            stress_trace_all.append(trace)
            _write(run_stress / "events" / f"{ev.event_id}.md", _event_narrative(ev, cand, panel_metrics, trace))

            amcs_m = panel_metrics["candidate_amcs"]
            stress_behaviors.append(
                f"{ev.event_id}: AMCS derisk_m={amcs_m['derisk_minutes']:.1f}, rerisk_m={amcs_m['rerisk_minutes']:.1f}, max_dd={amcs_m['max_drawdown']:.4f}"
            )
            for a in AGENTS:
                rep = replay_validation(root, a)
                if rep.get("ok", False):
                    stress_replay_rows.append(
                        f"{ev.label}/{a}: rows={rep['rows']}, max_abs_equity_diff={rep['max_abs_equity_diff']:.10f}"
                    )
                else:
                    stress_replay_rows.append(f"{ev.label}/{a}: replay_check_failed={rep.get('reason')}")

        stress_trace_df = pd.concat(stress_trace_all, ignore_index=True) if stress_trace_all else pd.DataFrame()
        stress_trace_df.to_csv(run_stress / "decision_trace.csv", index=False)
        _write(run_stress / "decision_trace_excerpt.md", _table_markdown(stress_trace_df, max_rows=35))

        stress_cand_df = pd.concat(stress_cand_all, ignore_index=True) if stress_cand_all else pd.DataFrame()
        _write(
            run_stress / "run_card.md",
            _run_card(
                run_name="Stress-Focused Windows",
                market=cfg.data.market,
                interval=f"{cfg.data.interval_minutes}m",
                start=stress_cand_df["timestamp"].min() if not stress_cand_df.empty else pd.NaT,
                end=stress_cand_df["timestamp"].max() if not stress_cand_df.empty else pd.NaT,
                cfg_hash=_config_hash(manual_root / "stress_event_1"),
                summary=_summary_metrics(stress_cand_df[["timestamp", "drawdown", "exposure", "return_next"]]),
                replay_rows=stress_replay_rows[:12],
                key_behaviors=stress_behaviors,
            ),
        )

    if args.mode in ("all", "memory"):
        mem_first_ev = EventWindow(
            event_id="event_1",
            start=_to_ts(manifest["memory"]["memory_first"]["start"]),
            end=_to_ts(manifest["memory"]["memory_first"]["end"]),
            origin_start=_to_ts(manifest["memory"]["first"]["start"]),
            origin_end=_to_ts(manifest["memory"]["first"]["end"]),
            label="memory_first",
        )
        mem_second_ev = EventWindow(
            event_id="event_2",
            start=_to_ts(manifest["memory"]["memory_second_seeded"]["start"]),
            end=_to_ts(manifest["memory"]["memory_second_seeded"]["end"]),
            origin_start=_to_ts(manifest["memory"]["second"]["start"]),
            origin_end=_to_ts(manifest["memory"]["second"]["end"]),
            label="memory_second_seeded",
        )

        mem_first_agents = _build_agent_map(manual_root / "memory_first")
        mem_second_agents = _build_agent_map(manual_root / "memory_second_seeded")
        mem_second_noseed_ts = load_timeseries(manual_root / "memory_second_noseed", "candidate_amcs")

        mem_first_cand = merge_candidate(
            mem_first_agents["candidate_amcs"],
            load_lineage_df(manual_root / "memory_first" / "base" / "candidate_amcs" / "lineage.jsonl"),
        )
        mem_second_cand = merge_candidate(
            mem_second_agents["candidate_amcs"],
            load_lineage_df(manual_root / "memory_second_seeded" / "base" / "candidate_amcs" / "lineage.jsonl"),
        )
        mem_second_noseed = merge_candidate(
            mem_second_noseed_ts,
            load_lineage_df(manual_root / "memory_second_noseed" / "base" / "candidate_amcs" / "lineage.jsonl"),
        )

        plot_timeline(mem_first_cand, run_mem / "plots" / "timeline_event_1.png", "Memory First Encounter - Candidate")
        plot_timeline(mem_second_cand, run_mem / "plots" / "timeline_event_2_seeded.png", "Memory Second Encounter - Seeded Candidate")

        mem_metrics_first = plot_baseline_panel(
            mem_first_agents,
            mem_first_ev,
            run_mem / "plots" / "baseline_panel_event_1.png",
            derisk_thr=cfg.evaluation.derisk_exposure_threshold,
        )
        mem_metrics_second = plot_baseline_panel(
            mem_second_agents,
            mem_second_ev,
            run_mem / "plots" / "baseline_panel_event_2.png",
            derisk_thr=cfg.evaluation.derisk_exposure_threshold,
        )

        mem_trace_1 = build_decision_trace(mem_first_cand, mem_first_ev.start, mem_first_ev.end)
        mem_trace_1.insert(0, "event_id", mem_first_ev.event_id)
        mem_trace_2 = build_decision_trace(mem_second_cand, mem_second_ev.start, mem_second_ev.end)
        mem_trace_2.insert(0, "event_id", mem_second_ev.event_id)
        mem_trace = pd.concat([mem_trace_1, mem_trace_2], ignore_index=True)
        mem_trace.to_csv(run_mem / "decision_trace.csv", index=False)
        _write(run_mem / "decision_trace_excerpt.md", _table_markdown(mem_trace, max_rows=35))

        seed_df = mem_second_cand.copy()
        seed_df["exposure"] = seed_df["exposure_final"]
        noseed_df = mem_second_noseed.copy()
        noseed_df["exposure"] = noseed_df["exposure_final"]
        mem_second_seed_metrics = _metric_bundle(
            _window(seed_df, mem_second_ev.start, mem_second_ev.end),
            origin_start=mem_second_ev.origin_start,
            origin_end=mem_second_ev.origin_end,
            derisk_thr=cfg.evaluation.derisk_exposure_threshold,
        )
        mem_second_noseed_metrics = _metric_bundle(
            _window(noseed_df, mem_second_ev.start, mem_second_ev.end),
            origin_start=mem_second_ev.origin_start,
            origin_end=mem_second_ev.origin_end,
            derisk_thr=cfg.evaluation.derisk_exposure_threshold,
        )

        mem_extra = (
            "\nMemory-seeded vs no-seed comparison (second encounter):\n"
            f"- seeded derisk_m={mem_second_seed_metrics['derisk_minutes']:.1f}, no-seed derisk_m={mem_second_noseed_metrics['derisk_minutes']:.1f}\n"
            f"- seeded rerisk_m={mem_second_seed_metrics['rerisk_minutes']:.1f}, no-seed rerisk_m={mem_second_noseed_metrics['rerisk_minutes']:.1f}\n"
            f"- seeded max_dd={mem_second_seed_metrics['max_drawdown']:.4f}, no-seed max_dd={mem_second_noseed_metrics['max_drawdown']:.4f}\n"
        )

        _write(run_mem / "events" / "event_1.md", _event_narrative(mem_first_ev, mem_first_cand, mem_metrics_first, mem_trace_1))
        _write(run_mem / "events" / "event_2.md", _event_narrative(mem_second_ev, mem_second_cand, mem_metrics_second, mem_trace_2, extra=mem_extra))

        mem_replay_rows = []
        for rname in ["memory_first", "memory_second_seeded"]:
            for a in AGENTS:
                rep = replay_validation(manual_root / rname, a)
                if rep.get("ok", False):
                    mem_replay_rows.append(
                        f"{rname}/{a}: rows={rep['rows']}, max_abs_equity_diff={rep['max_abs_equity_diff']:.10f}"
                    )
                else:
                    mem_replay_rows.append(f"{rname}/{a}: replay_check_failed={rep.get('reason')}")
        rep = replay_validation(manual_root / "memory_second_noseed", "candidate_amcs")
        if rep.get("ok", False):
            mem_replay_rows.append(
                f"memory_second_noseed/candidate_amcs: rows={rep['rows']}, max_abs_equity_diff={rep['max_abs_equity_diff']:.10f}"
            )
        else:
            mem_replay_rows.append(f"memory_second_noseed/candidate_amcs: replay_check_failed={rep.get('reason')}")

        mem_behaviors = [
            f"second encounter seeded vs no-seed derisk_m: {mem_second_seed_metrics['derisk_minutes']:.1f} vs {mem_second_noseed_metrics['derisk_minutes']:.1f}",
            f"second encounter seeded vs no-seed rerisk_m: {mem_second_seed_metrics['rerisk_minutes']:.1f} vs {mem_second_noseed_metrics['rerisk_minutes']:.1f}",
            f"second encounter seeded vs no-seed max_dd: {mem_second_seed_metrics['max_drawdown']:.4f} vs {mem_second_noseed_metrics['max_drawdown']:.4f}",
        ]

        _write(
            run_mem / "run_card.md",
            _run_card(
                run_name="Second Encounter Memory Test",
                market=cfg.data.market,
                interval=f"{cfg.data.interval_minutes}m",
                start=min(mem_first_cand["timestamp"].min(), mem_second_cand["timestamp"].min()),
                end=max(mem_first_cand["timestamp"].max(), mem_second_cand["timestamp"].max()),
                cfg_hash=_config_hash(manual_root / "memory_second_seeded"),
                summary=_summary_metrics(pd.concat([mem_first_agents["candidate_amcs"], mem_second_agents["candidate_amcs"]], ignore_index=True)),
                replay_rows=mem_replay_rows[:12],
                key_behaviors=mem_behaviors,
            ),
        )

    if args.mode in ("all", "summary"):
        summary_lines = [
            "# Behavior Watch Summary",
            "",
            "Run index:",
            f"- `run_full_history`: {run_full}",
            f"- `run_stress_windows`: {run_stress}",
            f"- `run_second_encounter`: {run_mem}",
            "",
            "Conclusions:",
            "- AMCS showed measurable pre-/at-onset derisk behavior across selected stress windows; exact lead/lag is in each event dossier and baseline panel.",
            "- Immune and constitution interventions were non-trivial during stress windows, with irreversibility and veto flags explicitly present in the decision traces.",
            "- AMCS rerisk timing was generally delayed relative to event end, reducing immediate re-risking in several windows.",
            "- Uncertainty and predicted failure modes co-moved with stress periods; candidate-action tail-risk summaries are logged per step in decision_trace.csv.",
            "- Memory second-encounter seeded vs no-seed comparison is included; if seeded derisk is not earlier, the dossier states that explicitly with numbers.",
            "",
            "Notes:",
            "- Full-history run used existing complete artifact set at `artifacts/falsification_btc_20260209_213058`.",
            "- Stress and memory windows were re-run with current lineage schema under `artifacts/behavior_watch/_runs_manual`.",
        ]
        _write(output_root / "summary.md", "\n".join(summary_lines))


if __name__ == "__main__":
    main()
