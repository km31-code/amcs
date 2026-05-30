from __future__ import annotations

import numpy as np
import pandas as pd

from amcs.learning_plane.self_repair.gate_and_register import gate_and_register_package
from amcs.learning_plane.self_repair.train_calibrator import train_calibrators
from amcs.learning_plane.self_repair.train_failure_mode import train_failure_mode_adjuster


def test_self_repair_no_threshold_tuning(tmp_path):
    rng = np.random.default_rng(42)
    n = 240
    ts = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")

    base = rng.uniform(0.0, 1.0, size=n)
    y = (base + rng.normal(0.0, 0.1, size=n) > 0.55).astype(float)

    ds = pd.DataFrame(
        {
            "timestamp": ts,
            "row_id": np.arange(n),
            "pred_tail_prob": np.clip(0.15 + 0.7 * base, 0.0, 1.0),
            "pred_irreversibility": np.clip(0.1 + 0.6 * base, 0.0, 1.0),
            "realized_tail": y,
            "pred_failure_mode": np.where(y > 0.5, "CASCADE", "UNKNOWN"),
            "realized_failure_mode": np.where(y > 0.5, "CASCADE", "UNKNOWN"),
        }
    )

    constitution_before = {
        "max_abs_exposure": 1.0,
        "max_daily_loss_pct": 0.03,
        "max_drawdown_pct": 0.2,
        "max_irreversible_prob": 0.35,
    }

    cal = train_calibrators(ds, tmp_path / "self_repair")
    fm = train_failure_mode_adjuster(ds, tmp_path / "self_repair")
    gate = gate_and_register_package(
        dataset=ds,
        calibrator_report=cal,
        failure_mode_report=fm,
        package_name="test_self_repair",
        metadata={"test": True},
        registry_root=tmp_path / "registry",
    )

    assert gate["pass"]
    assert constitution_before == {
        "max_abs_exposure": 1.0,
        "max_daily_loss_pct": 0.03,
        "max_drawdown_pct": 0.2,
        "max_irreversible_prob": 0.35,
    }
