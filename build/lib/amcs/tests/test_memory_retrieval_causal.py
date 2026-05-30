from __future__ import annotations

import pandas as pd

from amcs.learning_plane.memory.retrieval_index import MemoryRetrievalIndex


def test_memory_retrieval_causal():
    ts = pd.date_range("2024-01-01", periods=120, freq="5min", tz="UTC")
    regime = ["R0"] * 40 + ["R1"] * 40 + ["R0"] * 40
    df = pd.DataFrame(
        {
            "timestamp": ts,
            "regime_id": regime,
            "regime_confidence": 0.8,
            "uncertainty": 0.2,
            "realized_vol": [0.01] * 40 + [0.03] * 40 + [0.011] * 40,
            "liquidity_proxy": [0.2] * 40 + [0.7] * 40 + [0.22] * 40,
            "trend_proxy": [0.002] * 40 + [-0.001] * 40 + [0.002] * 40,
            "drawdown": [0.01] * 120,
            "pnl_delta": [0.001] * 120,
            "return_next": [0.0005] * 120,
            "irreversibility_probability": [0.1] * 120,
            "immune_override": [False] * 120,
            "failure_mode_label": ["UNKNOWN"] * 120,
            "chosen_action": ["maintain"] * 120,
        }
    )

    idx = MemoryRetrievalIndex.from_lineage_df(df, min_episode_len=20)
    assert len(idx.episodes) >= 3

    query = idx.query_from_row(df.iloc[90].to_dict())
    as_of = df.iloc[90]["timestamp"]
    retrieved = idx.retrieve(query=query, top_k=5, as_of_ts=as_of)

    assert retrieved
    assert all(pd.to_datetime(x.episode.end_ts, utc=True) < as_of for x in retrieved)
