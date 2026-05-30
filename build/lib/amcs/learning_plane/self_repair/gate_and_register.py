"""Gate self-repair package and register immutable manifest."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from amcs.model_registry.registry import ModelRegistry, file_sha256


def _leakage_check(dataset: pd.DataFrame) -> dict[str, Any]:
    if dataset.empty:
        return {"ok": False, "reason": "empty_dataset"}

    ts = pd.to_datetime(dataset["timestamp"], utc=True, errors="coerce")
    if ts.isna().any():
        return {"ok": False, "reason": "timestamp_parse_failed"}

    monotonic = bool(ts.is_monotonic_increasing)
    row_id_monotonic = bool(dataset.get("row_id", pd.Series(range(len(dataset)))).is_monotonic_increasing)
    ok = monotonic and row_id_monotonic
    return {
        "ok": ok,
        "reason": "ok" if ok else "non_monotonic_order",
    }


def _calibration_gate(calib_report: dict[str, Any]) -> dict[str, Any]:
    tail_pre = float(calib_report["tail"]["metrics_pre"]["binary_reliability_error"])
    tail_post = float(calib_report["tail"]["metrics_post"]["binary_reliability_error"])
    irr_pre = float(calib_report["irreversibility"]["metrics_pre"]["binary_reliability_error"])
    irr_post = float(calib_report["irreversibility"]["metrics_post"]["binary_reliability_error"])

    ok = (tail_post <= tail_pre + 1e-9) and (irr_post <= irr_pre + 1e-9)
    quality = float(max(0.0, tail_pre - tail_post) + max(0.0, irr_pre - irr_post))
    return {
        "ok": ok,
        "tail_pre": tail_pre,
        "tail_post": tail_post,
        "irr_pre": irr_pre,
        "irr_post": irr_post,
        "quality": quality,
    }


def _uncertainty_regression_gate(unc_before: np.ndarray | None, unc_after: np.ndarray | None) -> dict[str, Any]:
    if unc_before is None or unc_after is None or len(unc_before) == 0 or len(unc_after) == 0:
        return {"ok": True, "reason": "not_provided"}

    before = float(np.mean(unc_before))
    after = float(np.mean(unc_after))
    ok = after <= (before * 1.2 + 1e-9)
    return {
        "ok": ok,
        "before_mean": before,
        "after_mean": after,
    }


def gate_and_register_package(
    dataset: pd.DataFrame,
    calibrator_report: dict[str, Any],
    failure_mode_report: dict[str, Any],
    package_name: str,
    metadata: dict[str, Any],
    registry_root: str | Path = "amcs/model_registry/manifests",
    uncertainty_before: np.ndarray | None = None,
    uncertainty_after: np.ndarray | None = None,
) -> dict[str, Any]:
    leak = _leakage_check(dataset)
    cal = _calibration_gate(calibrator_report)
    unc = _uncertainty_regression_gate(uncertainty_before, uncertainty_after)

    pass_flags = {
        "leakage": bool(leak["ok"]),
        "calibration": bool(cal["ok"]),
        "uncertainty_regression": bool(unc["ok"]),
    }
    passed = bool(all(pass_flags.values()))

    out = {
        "pass": passed,
        "pass_flags": pass_flags,
        "checks": {
            "leakage": leak,
            "calibration": cal,
            "uncertainty_regression": unc,
        },
        "calibration_quality": float(cal.get("quality", 0.0)),
        "registry": None,
    }

    if not passed:
        return out

    components = {}
    for name, report in [
        ("calibrator", calibrator_report),
        ("failure_mode", failure_mode_report),
    ]:
        path = report.get("artifact_path")
        if path and Path(path).exists():
            components[name] = {
                "artifact_path": str(path),
                "artifact_hash": file_sha256(path),
            }
        else:
            components[name] = {
                "artifact_path": str(path) if path else "",
                "artifact_hash": "missing",
            }

    registry = ModelRegistry(root=registry_root)
    reg = registry.register(
        package_name=package_name,
        metadata={**metadata, "calibration_quality": float(cal.get("quality", 0.0))},
        components=components,
    )
    out["registry"] = reg
    return out
