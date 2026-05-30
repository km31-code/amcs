"""Train simple calibrators for tail/irreversibility probabilities."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from amcs.common.utils import ensure_dir
from amcs.learning_plane.world_model.calibration import calibration_report


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _fit_affine_prob(pred: np.ndarray, target: np.ndarray) -> dict[str, float]:
    p = np.clip(pred.astype(float), 1e-6, 1.0 - 1e-6)
    y = target.astype(float)
    logit = np.log(p / (1.0 - p))

    best = {"a": 1.0, "b": 0.0, "loss": float(np.mean((p - y) ** 2))}
    a_grid = np.linspace(0.5, 2.0, 19)
    b_grid = np.linspace(-1.0, 1.0, 41)
    for a in a_grid:
        for b in b_grid:
            cal = _sigmoid(a * logit + b)
            loss = float(np.mean((cal - y) ** 2))
            if loss < best["loss"]:
                best = {"a": float(a), "b": float(b), "loss": loss}
    return best


def _apply_affine_prob(pred: np.ndarray, a: float, b: float) -> np.ndarray:
    p = np.clip(pred.astype(float), 1e-6, 1.0 - 1e-6)
    logit = np.log(p / (1.0 - p))
    return _sigmoid(a * logit + b)


def train_calibrators(dataset: pd.DataFrame, output_dir: str | Path) -> dict:
    if dataset.empty:
        raise ValueError("dataset is empty")

    y_tail = dataset["realized_tail"].to_numpy(dtype=float)
    p_tail = np.clip(dataset["pred_tail_prob"].to_numpy(dtype=float), 0.0, 1.0)

    y_irr = dataset["realized_tail"].to_numpy(dtype=float)
    p_irr = np.clip(dataset["pred_irreversibility"].to_numpy(dtype=float), 0.0, 1.0)

    tail_fit = _fit_affine_prob(p_tail, y_tail)
    irr_fit = _fit_affine_prob(p_irr, y_irr)

    p_tail_cal = _apply_affine_prob(p_tail, tail_fit["a"], tail_fit["b"])
    p_irr_cal = _apply_affine_prob(p_irr, irr_fit["a"], irr_fit["b"])

    report = {
        "tail": {
            "a": tail_fit["a"],
            "b": tail_fit["b"],
            "metrics_pre": calibration_report(p_tail, y_tail),
            "metrics_post": calibration_report(p_tail_cal, y_tail),
        },
        "irreversibility": {
            "a": irr_fit["a"],
            "b": irr_fit["b"],
            "metrics_pre": calibration_report(p_irr, y_irr),
            "metrics_post": calibration_report(p_irr_cal, y_irr),
        },
        "rows": int(len(dataset)),
    }

    out_dir = ensure_dir(output_dir)
    path = out_dir / "calibrator_package.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    report["artifact_path"] = str(path)
    return report
