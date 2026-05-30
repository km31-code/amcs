from __future__ import annotations

import pandas as pd

from amcs.live_plane.data.live_feed import BaseLiveFeed, backfill_missing_bars


class _MockFeed(BaseLiveFeed):
    def __init__(self) -> None:
        super().__init__(symbol="BTCUSDT", interval="5m")
        self.calls: list[tuple[pd.Timestamp, pd.Timestamp]] = []

    def get_latest_timestamp(self) -> pd.Timestamp:
        return pd.Timestamp("2024-01-01 00:20:00+00:00")

    def fetch_bars(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp, interval: str | None = None) -> pd.DataFrame:
        ts = pd.date_range(start_ts, end_ts, freq="5min", tz="UTC")
        return pd.DataFrame(
            {
                "timestamp": ts,
                "open": [100.0] * len(ts),
                "high": [101.0] * len(ts),
                "low": [99.0] * len(ts),
                "close": [100.5] * len(ts),
                "volume": [1000.0] * len(ts),
                "bid_ask_spread": [0.0] * len(ts),
            }
        )

    def fetch_funding(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
        _ = (start_ts, end_ts)
        return pd.DataFrame(columns=["timestamp", "funding_rate"])

    def fetch_window(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
        self.calls.append((pd.to_datetime(start_ts, utc=True), pd.to_datetime(end_ts, utc=True)))
        bars = self.fetch_bars(start_ts, end_ts, self.interval)
        bars["funding_rate"] = 0.0
        return bars


def test_live_feed_gap_backfill_small() -> None:
    base = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2024-01-01 00:00:00+00:00",
                    "2024-01-01 00:05:00+00:00",
                    "2024-01-01 00:20:00+00:00",
                ],
                utc=True,
            ),
            "open": [100.0, 100.0, 100.0],
            "high": [101.0, 101.0, 101.0],
            "low": [99.0, 99.0, 99.0],
            "close": [100.5, 100.5, 100.5],
            "volume": [1000.0, 1000.0, 1000.0],
            "funding_rate": [0.0, 0.0, 0.0],
            "bid_ask_spread": [0.0, 0.0, 0.0],
        }
    )
    feed = _MockFeed()
    out = backfill_missing_bars(
        df=base,
        feed=feed,
        interval_minutes=5,
        max_backfill_days=7,
        now_ts=pd.Timestamp("2024-01-01 00:30:00+00:00"),
    )
    ts = pd.to_datetime(out["timestamp"], utc=True).dt.strftime("%Y-%m-%d %H:%M:%S%z").tolist()
    assert ts == [
        "2024-01-01 00:00:00+0000",
        "2024-01-01 00:05:00+0000",
        "2024-01-01 00:10:00+0000",
        "2024-01-01 00:15:00+0000",
        "2024-01-01 00:20:00+0000",
    ]
    assert len(feed.calls) == 1
    c0 = feed.calls[0]
    assert c0[0] == pd.Timestamp("2024-01-01 00:10:00+00:00")
    assert c0[1] == pd.Timestamp("2024-01-01 00:15:00+00:00")
