"""Failure-mode scoring utilities for structural evaluation."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def mode_accuracy(predicted: Iterable[str], realized: Iterable[str]) -> float:
    p = np.array(list(predicted), dtype=object)
    r = np.array(list(realized), dtype=object)
    if len(p) == 0 or len(r) == 0:
        return 0.0
    n = min(len(p), len(r))
    return float(np.mean(p[:n] == r[:n]))


def mode_confusion(predicted: Iterable[str], realized: Iterable[str]) -> dict[str, dict[str, int]]:
    p = np.array(list(predicted), dtype=object)
    r = np.array(list(realized), dtype=object)
    n = min(len(p), len(r))
    out: dict[str, dict[str, int]] = {}
    for i in range(n):
        tru = str(r[i])
        pred = str(p[i])
        row = out.setdefault(tru, {})
        row[pred] = row.get(pred, 0) + 1
    return out


def failure_mode_consistency_score(mode_probs: list[dict[str, float]]) -> float:
    if not mode_probs:
        return 0.0
    # Lower entropy => stronger structural conviction.
    ents = []
    for probs in mode_probs:
        arr = np.array([max(1e-12, float(v)) for v in probs.values()], dtype=float)
        arr = arr / max(arr.sum(), 1e-12)
        ent = -np.sum(arr * np.log(arr))
        ent /= np.log(max(2, len(arr)))
        ents.append(float(ent))
    return float(1.0 - np.mean(ents))
