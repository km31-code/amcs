from __future__ import annotations

from urllib.error import HTTPError

import pandas as pd

from amcs.live_plane.data import live_feed


def test_live_feed_fallback_on_451(monkeypatch) -> None:
    calls: list[str] = []
    sleep_calls: list[float] = []

    def _mock_request_json(*, url: str, params=None, retry=None):
        _ = (params, retry)
        calls.append(url)
        if "fapi.binance.com" in url:
            raise HTTPError(url=url, code=451, msg="Unavailable For Legal Reasons", hdrs=None, fp=None)
        if "api.exchange.coinbase.com" in url:
            return [
                [1704067800, 42000.0, 42100.0, 42050.0, 42090.0, 10.0],
                [1704067500, 41950.0, 42080.0, 42000.0, 42050.0, 12.0],
                [1704067200, 41900.0, 42020.0, 41950.0, 42000.0, 8.0],
            ]
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(live_feed, "_request_json", _mock_request_json)
    monkeypatch.setattr(live_feed.time, "sleep", lambda seconds: sleep_calls.append(float(seconds)))

    feed = live_feed.build_live_feed(exchange="binance", symbol="BTCUSDT", interval="5m")
    bars = feed.fetch_bars(
        pd.Timestamp("2024-01-01 00:00:00+00:00"),
        pd.Timestamp("2024-01-01 00:10:00+00:00"),
    )

    assert not bars.empty
    assert list(pd.to_datetime(bars["timestamp"], utc=True)) == [
        pd.Timestamp("2024-01-01 00:00:00+00:00"),
        pd.Timestamp("2024-01-01 00:05:00+00:00"),
        pd.Timestamp("2024-01-01 00:10:00+00:00"),
    ]
    assert getattr(feed, "active_provider_name", "") == "coinbase"
    assert any("fapi.binance.com" in url for url in calls)
    assert any("api.exchange.coinbase.com" in url for url in calls)
    assert sleep_calls == [5.0]
