from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd

from amcs.cli.run_paper_live_daemon import DaemonMeta, PaperLiveDaemon


class _FakeStopEvent:
    def __init__(self) -> None:
        self.wait_calls: list[float] = []
        self._set = False

    def is_set(self) -> bool:
        return self._set

    def wait(self, timeout: float | None = None) -> bool:
        self.wait_calls.append(float(timeout or 0.0))
        return self._set

    def set(self) -> None:
        self._set = True


def test_daemon_does_not_exit_on_fetch_error(tmp_path) -> None:
    daemon = PaperLiveDaemon.__new__(PaperLiveDaemon)
    daemon.stop_event = _FakeStopEvent()
    daemon.meta = DaemonMeta()
    daemon.meta_path = tmp_path / "daemon_meta.json"
    daemon.raw_df = pd.DataFrame(
        columns=["timestamp", "open", "high", "low", "close", "volume", "funding_rate", "bid_ask_spread"]
    )
    daemon.args = SimpleNamespace(exchange="binance")
    daemon.feed = SimpleNamespace(active_provider_name="coinbase")
    daemon.consecutive_data_fetch_failures = 0

    alerts: list[tuple[str, dict[str, str]]] = []
    daemon._send_alert = lambda event_type, fields: alerts.append((event_type, fields))

    attempts = {"n": 0}
    success_ts = pd.Timestamp("2024-01-01 00:10:00+00:00")

    def _fake_fetch_incremental() -> pd.Timestamp:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError(f"transient failure {attempts['n']}")
        daemon.raw_df = pd.DataFrame(
            [
                {
                    "timestamp": success_ts,
                    "open": 100.0,
                    "high": 101.0,
                    "low": 99.0,
                    "close": 100.5,
                    "volume": 1000.0,
                    "funding_rate": 0.0,
                    "bid_ask_spread": 0.0,
                }
            ]
        )
        return success_ts

    daemon._fetch_incremental = _fake_fetch_incremental

    latest = daemon._fetch_incremental_with_retry()

    assert latest == success_ts
    assert attempts["n"] == 3
    assert daemon.stop_event.wait_calls == [5.0, 10.0]
    assert daemon.consecutive_data_fetch_failures == 0
    assert daemon.meta.last_successful_bar_ts == str(success_ts)
    assert daemon.meta_path.exists()
    meta_payload = json.loads(daemon.meta_path.read_text(encoding="utf-8"))
    assert meta_payload["last_successful_bar_ts"] == str(success_ts)

    error_alerts = [evt for evt, _ in alerts if evt == "DATA_FETCH_ERROR"]
    recovery_alerts = [evt for evt, _ in alerts if evt == "DATA_FETCH_RECOVERED"]
    assert len(error_alerts) == 2
    assert len(recovery_alerts) == 1
