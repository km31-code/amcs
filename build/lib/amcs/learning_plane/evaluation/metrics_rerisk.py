"""Canonical rerisk metrics used across summaries and acceptance checks."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from amcs.learning_plane.evaluation.metrics_consistency import build_stress_mask


def _contiguous_regions(mask: np.ndarray) -> list[tuple[int, int]]:
    if mask.size == 0:
        return []
    regions: list[tuple[int, int]] = []
    start: int | None = None
    for idx, val in enumerate(mask):
        if val and start is None:
            start = idx
        elif (not val) and start is not None:
            regions.append((start, idx - 1))
            start = None
    if start is not None:
        regions.append((start, len(mask) - 1))
    return regions


def _timestamp_at(run_df: pd.DataFrame, idx: int) -> str:
    if idx < 0 or idx >= len(run_df) or "timestamp" not in run_df.columns:
        return ""
    raw = run_df.iloc[idx]["timestamp"]
    try:
        ts = pd.to_datetime(raw, utc=True, errors="coerce")
        if pd.isna(ts):
            return str(raw)
        return ts.isoformat()
    except Exception:
        return str(raw)


def _derive_stress_mask_from_timeseries(run_df: pd.DataFrame, stress_irr_threshold: float) -> np.ndarray:
    n = len(run_df)
    mask = np.zeros(n, dtype=bool)

    if "binding_gate" in run_df.columns:
        mask |= run_df["binding_gate"].astype(str).str.upper().ne("NONE").to_numpy(dtype=bool)
    if "immune_reason_code" in run_df.columns:
        reason = run_df["immune_reason_code"].astype(str).str.upper().fillna("NONE")
        mask |= reason.str.contains(
            "STRESS|EXIT|IMMUNE|WOUND|DRAWDOWN|SHADOW|QUARANTINE|CAPITAL",
            regex=True,
            na=False,
        ).to_numpy(dtype=bool)
    if "irreversibility_probability" in run_df.columns:
        irr = run_df["irreversibility_probability"].astype(float).to_numpy(dtype=float)
        mask |= irr > float(stress_irr_threshold)
    return mask


def derive_stress_windows(
    run_df: pd.DataFrame,
    events: list[Any] | None,
    *,
    stress_irr_threshold: float,
) -> list[dict[str, Any]]:
    windows: list[dict[str, Any]] = []
    n = len(run_df)
    if events:
        for idx, ev in enumerate(events):
            s = int(getattr(ev, "start_idx", -1))
            e = int(getattr(ev, "end_idx", -1))
            if s < 0 or e < s:
                continue
            s = max(0, min(s, n - 1))
            e = max(0, min(e, n - 1))
            windows.append(
                {
                    "event_id": int(idx),
                    "start_idx": s,
                    "end_idx": e,
                    "start_timestamp": _timestamp_at(run_df, s),
                    "end_timestamp": _timestamp_at(run_df, e),
                }
            )
        return windows

    stress_mask = _derive_stress_mask_from_timeseries(run_df, stress_irr_threshold=stress_irr_threshold)
    for idx, (s, e) in enumerate(_contiguous_regions(stress_mask)):
        windows.append(
            {
                "event_id": int(idx),
                "start_idx": int(s),
                "end_idx": int(e),
                "start_timestamp": _timestamp_at(run_df, int(s)),
                "end_timestamp": _timestamp_at(run_df, int(e)),
            }
        )
    return windows


def _first_calm_search_start(
    stress_mask: np.ndarray,
    end_idx: int,
    cooldown_steps: int,
) -> int | None:
    n = len(stress_mask)
    i = int(end_idx) + 1
    if i >= n:
        return None
    if cooldown_steps <= 0:
        return i
    last = n - int(cooldown_steps)
    while i <= last:
        if not bool(stress_mask[i : i + cooldown_steps].any()):
            return i + int(cooldown_steps)
        i += 1
    return None


def _next_true_index(mask: np.ndarray) -> np.ndarray:
    n = len(mask)
    out = np.full(n + 1, -1, dtype=int)
    nxt = -1
    for i in range(n - 1, -1, -1):
        if bool(mask[i]):
            nxt = i
        out[i] = nxt
    return out


def _calm_search_lookup(stress_mask: np.ndarray, cooldown_steps: int) -> np.ndarray:
    """Return lookup table for first calm-search start after any lower bound."""
    n = len(stress_mask)
    if cooldown_steps <= 0:
        out = np.full(n + 1, -1, dtype=int)
        for i in range(n):
            out[i] = i
        return out

    c = int(cooldown_steps)
    stress_i = stress_mask.astype(np.int32)
    pref = np.zeros(n + 1, dtype=np.int64)
    pref[1:] = np.cumsum(stress_i, dtype=np.int64)

    valid_j = np.zeros(n + 1, dtype=bool)
    # j is the exclusive endpoint; [j-c, j) must be calm.
    for j in range(c, n + 1):
        valid_j[j] = (pref[j] - pref[j - c]) == 0

    next_valid = np.full(n + 2, -1, dtype=int)
    nxt = -1
    for j in range(n, -1, -1):
        if bool(valid_j[j]):
            nxt = j
        next_valid[j] = nxt
    return next_valid


def _exposure_k_ready(abs_exposure: np.ndarray, k: int, eps: float) -> np.ndarray:
    """Mask of starts i where abs_exposure[i:i+k] >= eps elementwise."""
    n = len(abs_exposure)
    out = np.zeros(n, dtype=bool)
    if n == 0:
        return out
    if k <= 1:
        out = abs_exposure >= eps
        return out
    if k > n:
        return out

    hit = (abs_exposure >= eps).astype(np.int32)
    pref = np.zeros(n + 1, dtype=np.int64)
    pref[1:] = np.cumsum(hit, dtype=np.int64)
    win_count = pref[k:] - pref[:-k]  # len n-k+1
    out[: n - k + 1] = win_count == k
    return out


def _recovery_ready_mask(run_df: pd.DataFrame, wounded_in_window: bool) -> np.ndarray:
    n = len(run_df)
    has_recovery_fields = any(
        c in run_df.columns for c in ("recovery_enabled", "recovery_active", "drawdown_state")
    )
    if not has_recovery_fields:
        return np.ones(n, dtype=bool)

    if "recovery_enabled" in run_df.columns:
        enabled = run_df["recovery_enabled"].astype(bool).to_numpy(dtype=bool)
    else:
        enabled = np.ones(n, dtype=bool)

    if "recovery_active" in run_df.columns:
        active = run_df["recovery_active"].astype(bool).to_numpy(dtype=bool)
    else:
        active = np.zeros(n, dtype=bool)

    transitioned = np.zeros(n, dtype=bool)
    if wounded_in_window and "drawdown_state" in run_df.columns:
        state = run_df["drawdown_state"].astype(str).str.upper().fillna("UNKNOWN").to_numpy(dtype=object)
        transitioned = np.isin(state, ["PROBATION", "NORMAL"])

    return enabled & (active | transitioned)


def compute_rerisk_metrics(
    run_df: pd.DataFrame,
    events: list[Any] | None,
    *,
    rerisk_exposure_epsilon: float,
    rerisk_k_consecutive: int,
    stress_end_cooldown_steps: int,
    stress_irr_threshold: float,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    stress_windows = derive_stress_windows(
        run_df,
        events,
        stress_irr_threshold=stress_irr_threshold,
    )
    stress_mask = build_stress_mask(len(run_df), stress_windows)
    exposure = (
        run_df["exposure"].astype(float).to_numpy(dtype=float)
        if "exposure" in run_df.columns
        else np.zeros(len(run_df), dtype=float)
    )
    abs_exposure = np.abs(exposure)
    k = max(1, int(rerisk_k_consecutive))
    eps = max(0.0, float(rerisk_exposure_epsilon))
    cooldown = max(0, int(stress_end_cooldown_steps))
    n = len(run_df)

    exp_ok = _exposure_k_ready(abs_exposure, k=k, eps=eps)
    calm_lookup = _calm_search_lookup(stress_mask, cooldown_steps=cooldown)
    next_eligible_cache: dict[bool, np.ndarray] = {}

    rows: list[dict[str, Any]] = []
    for w in stress_windows:
        s = int(w["start_idx"])
        e = int(w["end_idx"])
        wounded_in_window = False
        if "drawdown_state" in run_df.columns and e >= s:
            state = run_df.iloc[s : e + 1]["drawdown_state"].astype(str).str.upper()
            wounded_in_window = bool(state.eq("WOUNDED").any())
        key = bool(wounded_in_window)
        next_eligible = next_eligible_cache.get(key)
        if next_eligible is None:
            recovery_ok = _recovery_ready_mask(run_df, wounded_in_window=key)
            eligible = exp_ok & recovery_ok
            next_eligible = _next_true_index(eligible)
            next_eligible_cache[key] = next_eligible

        rerisk_idx: int | None = None
        if cooldown <= 0:
            search_start = e + 1 if (e + 1) <= n else None
        else:
            min_j = e + 1 + cooldown
            if min_j > n:
                search_start = None
            else:
                j = int(calm_lookup[min_j]) if min_j < len(calm_lookup) else -1
                search_start = None if j < 0 else j

        if search_start is not None and search_start <= n:
            cand = int(next_eligible[search_start]) if search_start < len(next_eligible) else -1
            if cand >= 0:
                rerisk_idx = cand

        rerisk_steps = int(rerisk_idx - e) if rerisk_idx is not None else None
        rerisk_ts = _timestamp_at(run_df, rerisk_idx) if rerisk_idx is not None else None
        rows.append(
            {
                "event_id": int(w["event_id"]),
                "start_idx": s,
                "end_idx": e,
                "start_timestamp": w.get("start_timestamp", _timestamp_at(run_df, s)),
                "end_timestamp": w.get("end_timestamp", _timestamp_at(run_df, e)),
                "rerisk_time_steps": rerisk_steps,
                "first_rerisk_timestamp_per_event": rerisk_ts,
                "rerisk_detected": bool(rerisk_idx is not None),
            }
        )

    rerisk_steps_all = [int(r["rerisk_time_steps"]) for r in rows if r["rerisk_time_steps"] is not None]
    rerisk_num = int(sum(1 for r in rows if bool(r.get("rerisk_detected", False))))
    rerisk_denom = int(len(rows))
    rerisk_rate = float(rerisk_num / rerisk_denom) if rerisk_denom > 0 else None
    rerisk_mean_steps = float(np.mean(np.array(rerisk_steps_all, dtype=float))) if rerisk_steps_all else None

    metrics = {
        "stress_window_count": int(rerisk_denom),
        "rerisk_time_mean_steps": rerisk_mean_steps,
        "rerisk_time_mean": rerisk_mean_steps,
        "rerisk_success_rate": rerisk_rate,
        "rerisk_success_rate_num": int(rerisk_num),
        "rerisk_success_rate_denom": int(rerisk_denom),
    }
    return metrics, rows, stress_windows
