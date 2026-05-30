"""Live market data ingestion adapters with retry/backfill support."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


_INTERVAL_TO_MINUTES = {
    "1m": 1,
    "3m": 3,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "2h": 120,
    "4h": 240,
}


def interval_to_minutes(interval: str) -> int:
    key = str(interval).strip().lower()
    if key not in _INTERVAL_TO_MINUTES:
        raise ValueError(f"Unsupported interval: {interval}")
    return int(_INTERVAL_TO_MINUTES[key])


def _to_utc_timestamp(ts: Any) -> pd.Timestamp:
    return pd.to_datetime(ts, utc=True)


def _ms(ts: pd.Timestamp) -> int:
    return int(_to_utc_timestamp(ts).timestamp() * 1000)


@dataclass
class HttpRetryConfig:
    timeout_seconds: float = 10.0
    max_retries: int = 5
    backoff_seconds: float = 1.0
    max_backoff_seconds: float = 30.0


def _request_json(
    *,
    url: str,
    params: dict[str, Any] | None = None,
    retry: HttpRetryConfig | None = None,
) -> Any:
    cfg = retry or HttpRetryConfig()
    attempt = 0
    query = urlencode({k: v for k, v in (params or {}).items() if v is not None})
    target = url if not query else f"{url}?{query}"
    while True:
        attempt += 1
        req = Request(
            target,
            method="GET",
            headers={
                "User-Agent": "amcs-paper-live-daemon/1.0",
                "Accept": "application/json",
            },
        )
        try:
            with urlopen(req, timeout=float(cfg.timeout_seconds)) as resp:
                raw = resp.read().decode("utf-8")
            return json.loads(raw)
        except HTTPError as exc:
            status = int(getattr(exc, "code", 0))
            retryable = status in (408, 429, 500, 502, 503, 504)
            if (not retryable) or attempt >= int(cfg.max_retries):
                raise
        except URLError:
            if attempt >= int(cfg.max_retries):
                raise
        delay = min(
            float(cfg.max_backoff_seconds),
            float(cfg.backoff_seconds) * (2 ** (attempt - 1)),
        )
        time.sleep(delay)


class BaseLiveFeed:
    """Unified interface for exchange adapters."""

    def __init__(
        self,
        *,
        symbol: str,
        interval: str,
        retry: HttpRetryConfig | None = None,
    ) -> None:
        self.symbol = str(symbol).upper()
        self.interval = str(interval).lower()
        self.interval_minutes = interval_to_minutes(self.interval)
        self._retry = retry or HttpRetryConfig()

    def get_latest_timestamp(self) -> pd.Timestamp:
        raise NotImplementedError

    def fetch_bars(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp, interval: str | None = None) -> pd.DataFrame:
        raise NotImplementedError

    def fetch_funding(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
        raise NotImplementedError

    def fetch_window(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
        """Fetch bars + funding and normalize into AMCS expected columns."""
        bars = self.fetch_bars(start_ts, end_ts, self.interval)
        if bars.empty:
            return bars
        funding = self.fetch_funding(start_ts, end_ts)
        out = bars.copy()
        if funding.empty:
            out["funding_rate"] = out.get("funding_rate", 0.0).fillna(0.0)
        else:
            f = funding.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
            out = pd.merge_asof(
                out.sort_values("timestamp"),
                f[["timestamp", "funding_rate"]],
                on="timestamp",
                direction="backward",
            )
            out["funding_rate"] = out["funding_rate"].fillna(0.0)
        if "bid_ask_spread" not in out.columns:
            out["bid_ask_spread"] = 0.0
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
        out = out.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        return out[
            [
                "timestamp",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "funding_rate",
                "bid_ask_spread",
            ]
        ]


class BinanceLiveFeed(BaseLiveFeed):
    """Binance futures feed using public REST endpoints."""

    _BASE = "https://fapi.binance.com"

    def get_latest_timestamp(self) -> pd.Timestamp:
        now = pd.Timestamp.now(tz="UTC")
        start = now - pd.Timedelta(minutes=max(10, self.interval_minutes * 4))
        bars = self.fetch_bars(start, now, self.interval)
        if bars.empty:
            raise RuntimeError("No bars returned by Binance")
        return pd.to_datetime(bars["timestamp"].iloc[-1], utc=True)

    def fetch_bars(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp, interval: str | None = None) -> pd.DataFrame:
        interval = str(interval or self.interval)
        start = _to_utc_timestamp(start_ts)
        end = _to_utc_timestamp(end_ts)
        start_ms = _ms(start)
        end_ms = _ms(end)
        if end_ms < start_ms:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "bid_ask_spread"])

        rows: list[dict[str, Any]] = []
        cursor = start_ms
        interval_ms = int(self.interval_minutes * 60_000)
        while cursor <= end_ms:
            payload = _request_json(
                url=f"{self._BASE}/fapi/v1/klines",
                params={
                    "symbol": self.symbol,
                    "interval": interval,
                    "startTime": cursor,
                    "endTime": end_ms,
                    "limit": 1000,
                },
                retry=self._retry,
            )
            if not isinstance(payload, list) or len(payload) == 0:
                break
            for row in payload:
                if not isinstance(row, list) or len(row) < 6:
                    continue
                open_ms = int(row[0])
                if open_ms < start_ms or open_ms > end_ms:
                    continue
                rows.append(
                    {
                        "timestamp": pd.to_datetime(open_ms, unit="ms", utc=True),
                        "open": float(row[1]),
                        "high": float(row[2]),
                        "low": float(row[3]),
                        "close": float(row[4]),
                        "volume": float(row[5]),
                        "bid_ask_spread": 0.0,
                    }
                )
            last_open = int(payload[-1][0])
            nxt = last_open + interval_ms
            if nxt <= cursor:
                break
            cursor = nxt
            if len(payload) < 1000:
                break

        out = pd.DataFrame(rows)
        if out.empty:
            return out
        out = out.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        return out

    def fetch_funding(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
        start = _to_utc_timestamp(start_ts)
        end = _to_utc_timestamp(end_ts)
        start_ms = _ms(start)
        end_ms = _ms(end)
        if end_ms < start_ms:
            return pd.DataFrame(columns=["timestamp", "funding_rate"])

        rows: list[dict[str, Any]] = []
        cursor = start_ms
        while cursor <= end_ms:
            payload = _request_json(
                url=f"{self._BASE}/fapi/v1/fundingRate",
                params={
                    "symbol": self.symbol,
                    "startTime": cursor,
                    "endTime": end_ms,
                    "limit": 1000,
                },
                retry=self._retry,
            )
            if not isinstance(payload, list) or len(payload) == 0:
                break
            for row in payload:
                if not isinstance(row, dict):
                    continue
                ts = int(row.get("fundingTime", 0))
                if ts < start_ms or ts > end_ms:
                    continue
                rows.append(
                    {
                        "timestamp": pd.to_datetime(ts, unit="ms", utc=True),
                        "funding_rate": float(row.get("fundingRate", 0.0)),
                    }
                )
            last_ts = int(payload[-1].get("fundingTime", 0))
            nxt = last_ts + 1
            if nxt <= cursor:
                break
            cursor = nxt
            if len(payload) < 1000:
                break

        out = pd.DataFrame(rows)
        if out.empty:
            return out
        out = out.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        return out


class BybitLiveFeed(BaseLiveFeed):
    """Bybit linear-contract feed using public REST endpoints."""

    _BASE = "https://api.bybit.com"

    def get_latest_timestamp(self) -> pd.Timestamp:
        now = pd.Timestamp.now(tz="UTC")
        start = now - pd.Timedelta(minutes=max(15, self.interval_minutes * 6))
        bars = self.fetch_bars(start, now, self.interval)
        if bars.empty:
            raise RuntimeError("No bars returned by Bybit")
        return pd.to_datetime(bars["timestamp"].iloc[-1], utc=True)

    def _bybit_interval(self, interval: str) -> str:
        m = interval_to_minutes(interval)
        if m == 60:
            return "60"
        return str(m)

    def fetch_bars(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp, interval: str | None = None) -> pd.DataFrame:
        interval = str(interval or self.interval)
        start = _to_utc_timestamp(start_ts)
        end = _to_utc_timestamp(end_ts)
        start_ms = _ms(start)
        end_ms = _ms(end)
        if end_ms < start_ms:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "bid_ask_spread"])

        rows: list[dict[str, Any]] = []
        cursor = start_ms
        interval_ms = int(self.interval_minutes * 60_000)
        while cursor <= end_ms:
            payload = _request_json(
                url=f"{self._BASE}/v5/market/kline",
                params={
                    "category": "linear",
                    "symbol": self.symbol,
                    "interval": self._bybit_interval(interval),
                    "start": cursor,
                    "end": end_ms,
                    "limit": 1000,
                },
                retry=self._retry,
            )
            result = (payload or {}).get("result", {}) if isinstance(payload, dict) else {}
            data = result.get("list", []) if isinstance(result, dict) else []
            if not isinstance(data, list) or len(data) == 0:
                break
            for row in data:
                if not isinstance(row, list) or len(row) < 6:
                    continue
                open_ms = int(row[0])
                if open_ms < start_ms or open_ms > end_ms:
                    continue
                rows.append(
                    {
                        "timestamp": pd.to_datetime(open_ms, unit="ms", utc=True),
                        "open": float(row[1]),
                        "high": float(row[2]),
                        "low": float(row[3]),
                        "close": float(row[4]),
                        "volume": float(row[5]),
                        "bid_ask_spread": 0.0,
                    }
                )
            # Bybit returns descending by default; find max timestamp.
            last_open = max(int(r[0]) for r in data if isinstance(r, list) and r)
            nxt = last_open + interval_ms
            if nxt <= cursor:
                break
            cursor = nxt
            if len(data) < 1000:
                break

        out = pd.DataFrame(rows)
        if out.empty:
            return out
        out = out.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        return out

    def fetch_funding(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
        start = _to_utc_timestamp(start_ts)
        end = _to_utc_timestamp(end_ts)
        start_ms = _ms(start)
        end_ms = _ms(end)
        if end_ms < start_ms:
            return pd.DataFrame(columns=["timestamp", "funding_rate"])

        rows: list[dict[str, Any]] = []
        cursor = start_ms
        while cursor <= end_ms:
            payload = _request_json(
                url=f"{self._BASE}/v5/market/funding/history",
                params={
                    "category": "linear",
                    "symbol": self.symbol,
                    "startTime": cursor,
                    "endTime": end_ms,
                    "limit": 200,
                },
                retry=self._retry,
            )
            result = (payload or {}).get("result", {}) if isinstance(payload, dict) else {}
            data = result.get("list", []) if isinstance(result, dict) else []
            if not isinstance(data, list) or len(data) == 0:
                break
            for row in data:
                if not isinstance(row, dict):
                    continue
                ts = int(row.get("fundingRateTimestamp", 0))
                if ts < start_ms or ts > end_ms:
                    continue
                rows.append(
                    {
                        "timestamp": pd.to_datetime(ts, unit="ms", utc=True),
                        "funding_rate": float(row.get("fundingRate", 0.0)),
                    }
                )
            last_ts = max(int(r.get("fundingRateTimestamp", 0)) for r in data if isinstance(r, dict))
            nxt = last_ts + 1
            if nxt <= cursor:
                break
            cursor = nxt
            if len(data) < 200:
                break

        out = pd.DataFrame(rows)
        if out.empty:
            return out
        out = out.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        return out


def build_live_feed(
    *,
    exchange: str,
    symbol: str,
    interval: str,
    retry: HttpRetryConfig | None = None,
) -> BaseLiveFeed:
    ex = str(exchange).strip().lower()
    if ex == "binance":
        return BinanceLiveFeed(symbol=symbol, interval=interval, retry=retry)
    if ex == "bybit":
        return BybitLiveFeed(symbol=symbol, interval=interval, retry=retry)
    raise ValueError(f"Unsupported exchange: {exchange}")


def detect_gap_ranges(df: pd.DataFrame, interval_minutes: int) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if df.empty or "timestamp" not in df.columns:
        return []
    ts = pd.to_datetime(df["timestamp"], utc=True).sort_values().drop_duplicates().to_list()
    if len(ts) < 2:
        return []
    step = pd.Timedelta(minutes=int(interval_minutes))
    gaps: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for prev, curr in zip(ts[:-1], ts[1:]):
        if curr - prev <= step:
            continue
        gap_start = prev + step
        gap_end = curr - step
        if gap_start <= gap_end:
            gaps.append((gap_start, gap_end))
    return gaps


def backfill_missing_bars(
    *,
    df: pd.DataFrame,
    feed: BaseLiveFeed,
    interval_minutes: int,
    max_backfill_days: int = 7,
    now_ts: pd.Timestamp | None = None,
) -> pd.DataFrame:
    if df.empty:
        return df
    now = _to_utc_timestamp(now_ts or pd.Timestamp.now(tz="UTC"))
    out = df.copy()
    ranges = detect_gap_ranges(out, interval_minutes=int(interval_minutes))
    if not ranges:
        out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
        return out.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)

    max_horizon = pd.Timedelta(days=int(max_backfill_days))
    for gap_start, gap_end in ranges:
        if now - gap_start > max_horizon:
            continue
        fetched = feed.fetch_window(gap_start, gap_end)
        if fetched.empty:
            continue
        out = pd.concat([out, fetched], ignore_index=True)

    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    out = out.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    return out


def data_lag_seconds(*, last_bar_ts: pd.Timestamp | None, now_ts: pd.Timestamp | None = None) -> float:
    if last_bar_ts is None:
        return float("inf")
    now = _to_utc_timestamp(now_ts or pd.Timestamp.now(tz="UTC"))
    lag = (now - _to_utc_timestamp(last_bar_ts)).total_seconds()
    return float(max(0.0, lag if math.isfinite(lag) else float("inf")))
