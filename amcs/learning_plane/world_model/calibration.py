"""Calibration metrics for world-model outputs."""

from __future__ import annotations

import numpy as np


def pit_values(realized: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    z = (realized - mean) / np.clip(std, 1e-6, None)
    # Approximate Normal CDF via tanh approximation for low dependency overhead.
    return 0.5 * (1.0 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3)))


def reliability_error(realized: np.ndarray, mean: np.ndarray, std: np.ndarray) -> float:
    pit = pit_values(realized, mean, std)
    bins = np.linspace(0, 1, 11)
    hist, _ = np.histogram(pit, bins=bins)
    expected = len(pit) / 10.0
    return float(np.mean(np.abs(hist - expected)) / max(expected, 1e-6))


def binary_reliability_error(pred: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    if len(pred) == 0 or len(labels) == 0:
        return 0.0
    n = min(len(pred), len(labels))
    p = np.clip(pred[:n].astype(float), 0.0, 1.0)
    y = labels[:n].astype(float)

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    err = 0.0
    total = 0
    for i in range(n_bins):
        lo = bins[i]
        hi = bins[i + 1]
        mask = (p >= lo) & (p < hi if i < n_bins - 1 else p <= hi)
        if np.sum(mask) == 0:
            continue
        p_mean = float(np.mean(p[mask]))
        y_mean = float(np.mean(y[mask]))
        w = int(np.sum(mask))
        err += w * abs(p_mean - y_mean)
        total += w
    return float(err / max(total, 1))


def brier_score(pred: np.ndarray, labels: np.ndarray) -> float:
    if len(pred) == 0 or len(labels) == 0:
        return 0.0
    n = min(len(pred), len(labels))
    p = np.clip(pred[:n].astype(float), 0.0, 1.0)
    y = labels[:n].astype(float)
    return float(np.mean((p - y) ** 2))


def calibration_report(pred: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    return {
        "binary_reliability_error": binary_reliability_error(pred=pred, labels=labels, n_bins=n_bins),
        "brier_score": brier_score(pred=pred, labels=labels),
    }
