from __future__ import annotations

import numpy as np
import pandas as pd

from amcs.cli.run_v5_life_chunks import _trade_ledger_from_timeseries


def test_price_equity_logging_integrity() -> None:
    ts = pd.DataFrame(
        [
            {
                "timestamp": "2024-08-20T00:00:00Z",
                "decision_id": 1,
                "exposure": 0.00,
                "chosen_action": "maintain",
                "binding_gate": "NONE",
                "immune_reason_code": "NONE",
                "constraint_clip_mask": "NONE",
                "market_price": 60000.0,
                "pnl_delta": 0.0,
                "mark_equity": 1.0,
                "cumulative_pnl": 0.0,
                "uncertainty": 0.2,
                "irreversibility_probability": 0.05,
                "inferred_mode": "GRINDDOWN",
                "inferred_mode_confidence": 0.6,
                "regime_confidence": 0.8,
                "immune_intervention": False,
            },
            {
                "timestamp": "2024-08-20T00:05:00Z",
                "decision_id": 2,
                "exposure": 0.04,
                "chosen_action": "increase",
                "binding_gate": "NONE",
                "immune_reason_code": "NONE",
                "constraint_clip_mask": "NONE",
                "market_price": 60100.0,
                "pnl_delta": 0.002,
                "mark_equity": 1.002,
                "cumulative_pnl": 0.002,
                "uncertainty": 0.18,
                "irreversibility_probability": 0.06,
                "inferred_mode": "GRINDDOWN",
                "inferred_mode_confidence": 0.62,
                "regime_confidence": 0.82,
                "immune_intervention": False,
            },
            {
                "timestamp": "2024-08-20T00:10:00Z",
                "decision_id": 3,
                "exposure": 0.00,
                "chosen_action": "flatten",
                "binding_gate": "IMMUNE_THROTTLE",
                "immune_reason_code": "CAPITAL_PRESERVATION",
                "constraint_clip_mask": "IMMUNE_ACTION_SET",
                "market_price": 59950.0,
                "pnl_delta": -0.001,
                "mark_equity": 1.001,
                "cumulative_pnl": 0.001,
                "uncertainty": 0.3,
                "irreversibility_probability": 0.14,
                "inferred_mode": "VOL_SHOCK",
                "inferred_mode_confidence": 0.55,
                "regime_confidence": 0.75,
                "immune_intervention": True,
            },
        ]
    )

    ledger = _trade_ledger_from_timeseries(ts)

    assert len(ledger) == 2
    assert {
        "market_price",
        "realized_pnl",
        "equity_after_trade",
        "delta_exposure",
        "resulting_exposure",
    }.issubset(set(ledger.columns))

    first = ledger.iloc[0]
    second = ledger.iloc[1]

    assert first["side"] == "increase"
    assert second["side"] == "flatten"
    assert np.isclose(float(first["market_price"]), 60100.0)
    assert np.isclose(float(first["realized_pnl"]), 0.002)
    assert np.isclose(float(first["equity_after_trade"]), 1.002)
    assert np.isclose(float(second["market_price"]), 59950.0)
    assert np.isclose(float(second["realized_pnl"]), -0.001)
    assert np.isclose(float(second["equity_after_trade"]), 1.001)

    # Consistency check: mark equity should track cumulative pnl from a 1.0 base.
    for _, r in ts.iterrows():
        assert np.isclose(float(r["mark_equity"]), 1.0 + float(r["cumulative_pnl"]))
