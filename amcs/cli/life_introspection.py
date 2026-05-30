"""Generate full-history behavioral introspection artifacts for a completed v5 life simulation run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate v5 life-simulation introspection artifacts")
    p.add_argument("--run-root", required=True, help="Path to a completed run_v5_pipeline output folder")
    p.add_argument("--agent", default="v5_amcs", help="Agent folder inside run_full_history/base")
    return p.parse_args()


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return float(default)


def _parse_reason_codes(row: dict[str, Any]) -> list[str]:
    reason_codes = row.get("constitution_decision", {}).get("reason_codes", []) or []
    if isinstance(reason_codes, list):
        return [str(x) for x in reason_codes]
    return [str(reason_codes)]


def _load_full_history(run_root: Path, agent: str) -> pd.DataFrame:
    ts_path = run_root / "results" / "run_full_history" / "base" / agent / "timeseries.csv"
    ln_path = run_root / "results" / "run_full_history" / "base" / agent / "lineage.jsonl"
    if not ts_path.exists():
        raise FileNotFoundError(f"Missing timeseries file: {ts_path}")
    if not ln_path.exists():
        raise FileNotFoundError(f"Missing lineage file: {ln_path}")

    ts = pd.read_csv(ts_path)
    ts["timestamp"] = pd.to_datetime(ts["timestamp"], utc=True)

    rows: list[dict[str, Any]] = []
    with ln_path.open("r", encoding="utf-8") as f:
        for decision_id, line in enumerate(f):
            if not line.strip():
                continue
            raw = json.loads(line)
            dc = raw.get("decision_context", {}) or {}
            obs = raw.get("observation", {}) or {}
            cand = raw.get("candidate_action", {}) or {}
            cons = raw.get("constitution_decision", {}) or {}
            regime_state = dc.get("regime_state", {}) or {}
            exec_trace = dc.get("executor_trace", {}) or {}
            rows.append(
                {
                    "timestamp": pd.to_datetime(raw.get("timestamp"), utc=True),
                    "decision_id": int(decision_id),
                    "close_proxy": _safe_float(obs.get("close"), np.nan),
                    "target_exposure_proposed": _safe_float(cand.get("target_exposure"), np.nan),
                    "target_exposure_final": _safe_float(cons.get("final_target_exposure"), np.nan),
                    "allocator_risk_budget_ln": _safe_float(dc.get("allocator_risk_budget"), np.nan),
                    "regime_confidence_ln": _safe_float(regime_state.get("confidence"), np.nan),
                    "inferred_failure_mode_ln": str(dc.get("inferred_mode", "UNKNOWN")),
                    "uncertainty_ln": _safe_float(raw.get("uncertainty"), np.nan),
                    "irreversibility_ln": _safe_float(
                        dc.get("irreversibility_probability", raw.get("irreversibility_probability", np.nan)),
                        np.nan,
                    ),
                    "learning_value_ln": _safe_float(dc.get("learning_value_selected"), 0.0),
                    "opportunity_cost_ln": _safe_float(dc.get("opportunity_cost"), 0.0),
                    "chosen_action_ln": str(dc.get("chosen_action", "")),
                    "immune_intervention_ln": bool(dc.get("immune_intervention", raw.get("flags", {}).get("immune_intervention", False))),
                    "exploration_budget_used_ln": bool(dc.get("exploration_budget_used", False)),
                    "exploration_budget_active_ln": bool(dc.get("exploration_budget_active", False)),
                    "exploration_budget_revoked_ln": bool(dc.get("exploration_budget_revoked", False)),
                    "exploration_budget_revoked_reason_ln": str(dc.get("exploration_budget_revoked_reason", "") or ""),
                    "executor_paused_ln": bool(exec_trace.get("paused", False)),
                    "immune_directive_ln": str((dc.get("immune_directive", {}) or {}).get("explanation_code", "UNKNOWN")),
                    "reason_codes_list": _parse_reason_codes(raw),
                    "reason_codes_str": "|".join(_parse_reason_codes(raw)),
                    "inferred_mode_probs": dc.get("inferred_mode_probs", {}) or {},
                    "exploration_budget_conditions": dc.get("exploration_budget_conditions", {}) or {},
                }
            )

    ln = pd.DataFrame(rows)
    if not ln.empty:
        # Resume can re-process an in-flight chunk from checkpoint, so keep the
        # last lineage row per timestamp to avoid one-to-many merge expansion.
        ln = (
            ln.sort_values(["timestamp", "decision_id"])
            .drop_duplicates(subset=["timestamp"], keep="last")
            .reset_index(drop=True)
        )
    df = ts.merge(ln, on="timestamp", how="left")
    if "decision_id" not in df.columns:
        if "decision_id_x" in df.columns:
            df["decision_id"] = df["decision_id_x"]
        elif "decision_id_y" in df.columns:
            df["decision_id"] = df["decision_id_y"]
        else:
            df["decision_id"] = np.arange(len(df), dtype=int)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def _exposure_timeseries(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "timestamp": df["timestamp"],
            "exposure": df["exposure"].astype(float),
            "target_exposure": df["target_exposure_proposed"].fillna(df["exposure"]).astype(float),
            "risk_budget": df["allocator_risk_budget"].fillna(df["allocator_risk_budget_ln"]).astype(float),
            "regime_confidence": df["regime_confidence"].fillna(df["regime_confidence_ln"]).astype(float),
            "inferred_failure_mode": df["inferred_mode"].fillna(df["inferred_failure_mode_ln"]).fillna("UNKNOWN").astype(str),
            "uncertainty_u_t": df["uncertainty"].fillna(df["uncertainty_ln"]).astype(float),
            "irreversibility": df["irreversibility_probability"].fillna(df["irreversibility_ln"]).astype(float),
            "learning_value": df["learning_value_selected"].fillna(df["learning_value_ln"]).astype(float),
            "opportunity_cost": df["opportunity_cost"].fillna(df["opportunity_cost_ln"]).astype(float),
            "allocator_decision_id": df["decision_id"].fillna(-1).astype(int),
        }
    )
    out.to_csv(out_path, index=False)
    return out


def _reason_code(row: pd.Series, prev_exp: float) -> str:
    reason_codes = str(row.get("reason_codes_str", ""))
    exploration_used = bool(row.get("exploration_budget_used_ln", False))
    exploration_revoked = bool(row.get("exploration_budget_revoked_ln", False))
    exploration_revoked_reason = str(row.get("exploration_budget_revoked_reason_ln", ""))
    immune_intervention = bool(row.get("immune_intervention", row.get("immune_intervention_ln", False)))
    executor_paused = bool(row.get("executor_paused", row.get("executor_paused_ln", False)))
    exp = _safe_float(row.get("exposure"), 0.0)

    if exploration_used and abs(prev_exp) <= 1e-8 and abs(exp) > 1e-8:
        return "ENTER_EXPLORATION"
    if exploration_revoked and "IRREVERS" in exploration_revoked_reason.upper():
        return "EXIT_IRREVERSIBILITY"
    if "IRREVERSIBLE_STATE_AVOIDANCE" in reason_codes:
        return "EXIT_IRREVERSIBILITY"
    if executor_paused:
        return "PAUSE_LIQUIDITY"
    if immune_intervention and abs(exp) < abs(prev_exp):
        return "DE_RISK_MODE"
    if abs(exp) < abs(prev_exp):
        return "REDUCE_EXPOSURE"
    if abs(exp) > abs(prev_exp):
        return "INCREASE_EXPOSURE"
    return "REBALANCE"


def _trade_ledger(df: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    prev_exp = _safe_float(df.iloc[0]["exposure"], 0.0) if not df.empty else 0.0

    for _, row in df.iterrows():
        exp = _safe_float(row.get("exposure"), 0.0)
        delta = exp - prev_exp
        if abs(delta) > 1e-12:
            if abs(exp) <= 1e-9 and abs(prev_exp) > 1e-9:
                side = "flatten"
            elif delta > 0:
                side = "increase"
            else:
                side = "decrease"
            rows.append(
                {
                    "timestamp": row["timestamp"],
                    "side": side,
                    "delta_exposure": float(delta),
                    "resulting_exposure": float(exp),
                    "market_price": _safe_float(row.get("market_price", row.get("close_proxy")), np.nan),
                    "realized_pnl": _safe_float(row.get("pnl_delta"), 0.0),
                    "equity_after_trade": _safe_float(row.get("mark_equity", row.get("equity")), np.nan),
                    "chosen_action": str(row.get("chosen_action", row.get("chosen_action_ln", ""))),
                    "reason_code": _reason_code(row, prev_exp=prev_exp),
                    "decision_id": int(_safe_float(row.get("decision_id"), -1)),
                    "uncertainty": _safe_float(row.get("uncertainty"), np.nan),
                    "irreversibility_probability": _safe_float(row.get("irreversibility_probability"), np.nan),
                    "inferred_mode": str(row.get("inferred_mode", row.get("inferred_failure_mode_ln", "UNKNOWN"))),
                    "inferred_mode_confidence": _safe_float(row.get("inferred_mode_confidence"), 0.0),
                    "regime_confidence": _safe_float(row.get("regime_confidence"), np.nan),
                    "immune_intervention": bool(row.get("immune_intervention", row.get("immune_intervention_ln", False))),
                }
            )
        prev_exp = exp

    out = pd.DataFrame(rows)
    out.to_csv(out_path, index=False)
    return out


def _plot_price_exposure(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax2 = ax1.twinx()
    ax1.plot(df["timestamp"], df["close_proxy"], color="black", linewidth=1.0, label="Price")
    ax2.plot(df["timestamp"], df["exposure"], color="tab:blue", linewidth=1.0, label="Exposure")
    ax1.set_title("Price vs Exposure")
    ax1.set_ylabel("Price")
    ax2.set_ylabel("Exposure")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_equity_exposure(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax1 = plt.subplots(figsize=(14, 5))
    ax2 = ax1.twinx()
    ax1.plot(df["timestamp"], df["equity"], color="tab:green", linewidth=1.0, label="Equity")
    ax2.plot(df["timestamp"], df["exposure"], color="tab:blue", linewidth=1.0, alpha=0.8, label="Exposure")
    ax1.set_title("Equity vs Exposure")
    ax1.set_ylabel("Equity")
    ax2.set_ylabel("Exposure")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_uncertainty_irreversibility(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["timestamp"], df["uncertainty"], color="tab:orange", linewidth=1.0, label="Uncertainty u_t")
    ax.plot(df["timestamp"], df["irreversibility_probability"], color="tab:red", linewidth=1.0, label="Irreversibility")
    ax.set_title("Uncertainty and Irreversibility")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_learning_opp(df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["timestamp"], df["learning_value_selected"], color="tab:purple", linewidth=1.0, label="Learning Value")
    ax.plot(df["timestamp"], df["opportunity_cost"], color="tab:brown", linewidth=1.0, label="Opportunity Cost")
    ax.set_title("Learning Value and Opportunity Cost")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_failure_mode_mixture(df: pd.DataFrame, out_path: Path) -> None:
    modes = sorted(
        {
            str(k)
            for d in df["inferred_mode_probs"].tolist()
            if isinstance(d, dict)
            for k in d.keys()
        }
    )
    if not modes:
        fig, ax = plt.subplots(figsize=(14, 5))
        ax.plot(df["timestamp"], np.zeros(len(df)))
        ax.set_title("Failure-Mode Mixture (No mode probabilities available)")
        fig.tight_layout()
        fig.savefig(out_path, dpi=140)
        plt.close(fig)
        return

    mat = pd.DataFrame(
        [{m: _safe_float((d or {}).get(m), 0.0) for m in modes} for d in df["inferred_mode_probs"].tolist()]
    )
    mean_scores = mat.mean().sort_values(ascending=False)
    top_modes = list(mean_scores.head(5).index)
    smooth = mat[top_modes].rolling(288, min_periods=1).mean()

    fig, ax = plt.subplots(figsize=(14, 5))
    for m in top_modes:
        ax.plot(df["timestamp"], smooth[m], linewidth=1.0, label=m)
    ax.set_title("Failure-Mode Mixture Over Time (Rolling Mean)")
    ax.set_ylim(0.0, 1.0)
    ax.legend(loc="upper right", ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _holding_stats(exposure: pd.Series, step_minutes: int = 5) -> tuple[float, float, float]:
    exp = exposure.to_numpy(dtype=float)
    sign = np.sign(exp)
    durations: list[float] = []
    s = 0
    while s < len(sign):
        if sign[s] == 0:
            s += 1
            continue
        e = s + 1
        while e < len(sign) and sign[e] == sign[s]:
            e += 1
        durations.append((e - s) * step_minutes / 60.0)
        s = e
    if not durations:
        return 0.0, 0.0, 0.0
    arr = np.array(durations, dtype=float)
    return float(np.median(arr)), float(np.percentile(arr, 90)), float(arr.max())


def _write_diagnostic_flatness(df: pd.DataFrame, out_path: Path) -> None:
    cond_rows = []
    immune_codes: dict[str, int] = {}
    for _, row in df.iterrows():
        cond = row.get("exploration_budget_conditions", {})
        if isinstance(cond, dict):
            cond_rows.append(cond)
        code = str(row.get("immune_directive_ln", "UNKNOWN"))
        immune_codes[code] = immune_codes.get(code, 0) + 1

    cond_df = pd.DataFrame(cond_rows) if cond_rows else pd.DataFrame()
    lines = [
        "# Flatness Diagnostic Report",
        "",
        "System stayed flat for >95% of timesteps. Dominant gate diagnostics:",
        "",
    ]
    if not cond_df.empty:
        for c in sorted(cond_df.columns):
            false_rate = float((~cond_df[c].astype(bool)).mean())
            lines.append(f"- {c}: false_rate={false_rate:.4f}")
    else:
        lines.append("- exploration_budget_conditions not available in lineage.")

    lines.append("")
    lines.append("Top immune directives:")
    for code, n in sorted(immune_codes.items(), key=lambda kv: kv[1], reverse=True)[:10]:
        lines.append(f"- {code}: {n}")

    lines.append("")
    lines.append("Distribution snapshots:")
    lines.append(f"- uncertainty_mean={float(df['uncertainty'].mean()):.6f}")
    lines.append(f"- regime_confidence_mean={float(df['regime_confidence'].mean()):.6f}")
    lines.append(f"- irreversibility_mean={float(df['irreversibility_probability'].mean()):.6f}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_behavior_report(
    df: pd.DataFrame,
    trade_ledger: pd.DataFrame,
    out_path: Path,
    diagnostic_path: Path | None,
    rerisk_events: list[dict[str, Any]] | None,
) -> None:
    if df.empty:
        out_path.write_text("# Readable Behavior Report\n\nNo data available.\n", encoding="utf-8")
        return

    ts = pd.to_datetime(df["timestamp"], utc=True)
    exposure = df["exposure"].astype(float)
    engaged = exposure.abs() > 1e-9
    flat_ratio = float((~engaged).mean())
    engaged_ratio = float(engaged.mean())

    first_risk_ts = "never"
    if engaged.any():
        first_risk_ts = str(ts[engaged.idxmax()])

    long_frac = float((exposure > 0).mean())
    short_frac = float((exposure < 0).mean())
    med_hold_h, p90_hold_h, max_hold_h = _holding_stats(exposure)

    exits = []
    prev = exposure.shift(1).fillna(0.0)
    exit_mask = (prev.abs() > 1e-9) & (exposure.abs() <= 1e-9)
    for _, row in df[exit_mask].head(8).iterrows():
        exits.append((str(row["timestamp"]), str(row.get("reason_codes_str", "")), str(row.get("immune_directive_ln", ""))))

    start = ts.min()
    boundary = start + pd.Timedelta(days=365)
    year1 = df[ts < boundary]
    year2 = df[ts >= boundary]

    def _slice_stats(w: pd.DataFrame, trades: pd.DataFrame) -> dict[str, float]:
        if w.empty:
            return {"flat": np.nan, "engaged": np.nan, "abs_exp": np.nan, "churn": np.nan, "trades": 0, "max_dd": np.nan}
        wt = pd.to_datetime(w["timestamp"], utc=True)
        t = trades[(pd.to_datetime(trades["timestamp"], utc=True) >= wt.min()) & (pd.to_datetime(trades["timestamp"], utc=True) <= wt.max())]
        return {
            "flat": float((w["exposure"].abs() <= 1e-9).mean()),
            "engaged": float((w["exposure"].abs() > 1e-9).mean()),
            "abs_exp": float(w["exposure"].abs().mean()),
            "churn": float(w["exposure"].diff().abs().fillna(0.0).mean()),
            "trades": int(len(t)),
            "max_dd": float(w["drawdown"].max()),
        }

    y1 = _slice_stats(year1, trade_ledger)
    y2 = _slice_stats(year2, trade_ledger)
    changed = (
        f"Year 2 had {'lower' if y2['flat'] < y1['flat'] else 'higher'} flatness "
        f"({y1['flat']:.4f} -> {y2['flat']:.4f}) and "
        f"{'higher' if y2['trades'] > y1['trades'] else 'lower/equal'} trade activity "
        f"({y1['trades']} -> {y2['trades']})."
    )

    lines = [
        "# Readable Behavior Report",
        "",
        "## Chronological Narrative",
        f"- First risk engagement timestamp: `{first_risk_ts}`.",
        f"- Flat vs engaged: flat={flat_ratio:.4f}, engaged={engaged_ratio:.4f}.",
        f"- Position tendency: long_step_fraction={long_frac:.4f}, short_step_fraction={short_frac:.4f}.",
        f"- Holding duration (hours): median={med_hold_h:.2f}, p90={p90_hold_h:.2f}, max={max_hold_h:.2f}.",
        "",
        "## Full Exit Triggers (examples)",
    ]
    if exits:
        for t, reasons, immune in exits:
            lines.append(f"- `{t}` -> full exit; reason_codes=`{reasons}`; immune=`{immune}`.")
    else:
        lines.append("- No full exit events detected in this window.")

    lines.extend(
        [
            "",
            "## Year 1 vs Year 2",
            f"- Year 1: flat={y1['flat']:.4f}, engaged={y1['engaged']:.4f}, mean_abs_exposure={y1['abs_exp']:.4f}, churn={y1['churn']:.6f}, trades={y1['trades']}, max_drawdown={y1['max_dd']:.4f}",
            f"- Year 2: flat={y2['flat']:.4f}, engaged={y2['engaged']:.4f}, mean_abs_exposure={y2['abs_exp']:.4f}, churn={y2['churn']:.6f}, trades={y2['trades']}, max_drawdown={y2['max_dd']:.4f}",
            f"- Behavior change assessment: {changed}",
        ]
    )

    if rerisk_events:
        lines.extend(["", "## Rerisk After Stress"])
        for ev in rerisk_events:
            event_id = int(_safe_float(ev.get("event_id"), -1))
            rerisk_ts = ev.get("first_rerisk_timestamp_per_event")
            rerisk_steps = ev.get("rerisk_time_steps")
            if rerisk_ts:
                lines.append(
                    f"- event_{event_id}: first_rerisk_timestamp=`{rerisk_ts}`, rerisk_steps={rerisk_steps}."
                )
            else:
                lines.append(f"- event_{event_id}: no rerisk detected after stress window.")

    if diagnostic_path is not None:
        lines.extend(["", f"## Flatness Stop Condition", f"- Diagnostic file: `{diagnostic_path}`."])

    # Concrete trade citations.
    lines.extend(["", "## Concrete Trade Citations"])
    if not trade_ledger.empty:
        for _, row in trade_ledger.head(10).iterrows():
            lines.append(
                f"- `{row['timestamp']}` {row['side']} delta={float(row['delta_exposure']):.6f} -> exposure={float(row['resulting_exposure']):.6f} reason=`{row['reason_code']}` decision_id={int(row['decision_id'])}"
            )
    else:
        lines.append("- No trades executed.")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    run_root = Path(args.run_root)
    if not run_root.exists():
        raise FileNotFoundError(f"Run root does not exist: {run_root}")

    df = _load_full_history(run_root=run_root, agent=args.agent)

    exposure_path = run_root / "exposure_timeseries.csv"
    trade_path = run_root / "trade_ledger.csv"
    report_path = run_root / "readable_behavior_report.md"
    rerisk_path = run_root / "rerisk_events.json"
    plots_dir = run_root / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    exposure_df = _exposure_timeseries(df, exposure_path)
    trade_df = _trade_ledger(df, trade_path)

    _plot_price_exposure(df, plots_dir / "price_vs_exposure.png")
    _plot_equity_exposure(df, plots_dir / "equity_vs_exposure.png")
    _plot_uncertainty_irreversibility(df, plots_dir / "uncertainty_irreversibility.png")
    _plot_failure_mode_mixture(df, plots_dir / "failure_mode_mixture.png")
    _plot_learning_opp(df, plots_dir / "learning_value_opportunity_cost.png")

    diagnostic_path: Path | None = None
    flat_ratio = float((exposure_df["exposure"].abs() <= 1e-9).mean()) if not exposure_df.empty else 1.0
    if flat_ratio > 0.95:
        diagnostic_path = run_root / "diagnostic_flatness_report.md"
        _write_diagnostic_flatness(df, diagnostic_path)

    rerisk_events: list[dict[str, Any]] | None = None
    if rerisk_path.exists():
        try:
            rerisk_payload = json.loads(rerisk_path.read_text(encoding="utf-8"))
            rerisk_events = list((rerisk_payload or {}).get("events", []) or [])
        except Exception:
            rerisk_events = None

    _write_behavior_report(df, trade_df, report_path, diagnostic_path, rerisk_events)

    print(f"run_root={run_root}")
    print(f"trade_ledger={trade_path}")
    print(f"exposure_timeseries={exposure_path}")
    print(f"readable_behavior_report={report_path}")
    if diagnostic_path is not None:
        print(f"flatness_diagnostic={diagnostic_path}")


if __name__ == "__main__":
    main()
