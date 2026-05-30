"""Irreversibility dynamics helpers."""

from __future__ import annotations

import numpy as np


def summarize_irreversibility_paths(paths: list[list[float]]) -> dict[str, float | list[float]]:
    if not paths:
        return {
            "mean_path": [],
            "max_mean": 0.0,
            "final_mean": 0.0,
            "time_above_35_mean": 0.0,
        }

    arrs = [np.array(p, dtype=float) for p in paths if p]
    if not arrs:
        return {
            "mean_path": [],
            "max_mean": 0.0,
            "final_mean": 0.0,
            "time_above_35_mean": 0.0,
        }

    max_len = max(len(a) for a in arrs)
    padded = np.zeros((len(arrs), max_len), dtype=float)
    for i, a in enumerate(arrs):
        padded[i, : len(a)] = a
        if len(a) < max_len:
            padded[i, len(a) :] = a[-1]

    mean_path = padded.mean(axis=0)
    time_above = (padded >= 0.35).sum(axis=1)

    return {
        "mean_path": mean_path.astype(float).tolist(),
        "max_mean": float(mean_path.max()),
        "final_mean": float(mean_path[-1]),
        "time_above_35_mean": float(np.mean(time_above)),
    }


def irreversibility_calibration(
    predicted: np.ndarray,
    realized_severity: np.ndarray,
    threshold: float = 0.35,
) -> dict[str, float]:
    if predicted.size == 0 or realized_severity.size == 0:
        return {
            "high_vs_low_severity_gap": 0.0,
            "corr": 0.0,
        }

    n = min(predicted.size, realized_severity.size)
    p = predicted[:n].astype(float)
    y = realized_severity[:n].astype(float)

    hi = y[p >= threshold]
    lo = y[p < threshold]
    gap = float(np.mean(hi) - np.mean(lo)) if len(hi) > 0 and len(lo) > 0 else 0.0

    if float(np.std(p)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        corr = 0.0
    else:
        corr = float(np.corrcoef(p, y)[0, 1])

    return {
        "high_vs_low_severity_gap": gap,
        "corr": corr,
    }
