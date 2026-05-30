"""Train failure-mode residual adjuster from focused self-repair data."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from amcs.common.utils import ensure_dir
from amcs.learning_plane.world_model.failure_modes import mode_accuracy, mode_confusion


def train_failure_mode_adjuster(dataset: pd.DataFrame, output_dir: str | Path) -> dict:
    if dataset.empty:
        raise ValueError("dataset is empty")

    pred = dataset["pred_failure_mode"].astype(str).fillna("UNKNOWN")
    real = dataset["realized_failure_mode"].astype(str).fillna("UNKNOWN")

    confusion = mode_confusion(predicted=pred, realized=real)
    mapping: dict[str, dict[str, float | str]] = {}
    for pred_mode, group in dataset.groupby("pred_failure_mode"):
        vals = group["realized_failure_mode"].astype(str)
        vc = vals.value_counts()
        best = str(vc.index[0]) if len(vc) else "UNKNOWN"
        conf = float(vc.iloc[0] / max(vc.sum(), 1)) if len(vc) else 0.0
        mapping[str(pred_mode)] = {
            "mapped_mode": best,
            "confidence": conf,
            "count": int(vc.sum()),
        }

    summary = {
        "rows": int(len(dataset)),
        "accuracy_pre": mode_accuracy(predicted=pred, realized=real),
        "confusion": confusion,
        "mapping": mapping,
        "class_balance": {
            k: float(v)
            for k, v in (dataset["realized_failure_mode"].value_counts(normalize=True).sort_index().to_dict()).items()
        },
    }

    out_dir = ensure_dir(output_dir)
    path = out_dir / "failure_mode_package.json"
    path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    summary["artifact_path"] = str(path)
    return summary
