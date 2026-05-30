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

from amcs.common.logging import get_logger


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

LOGGER = get_logger("amcs.live_feed")


def interval_to_minutes(interval: str) -> int:
    key = str(interval).strip().lower()
    if key not in _INTERVAL_TO_MINUTES:
        raise ValueError(f"Unsupported interval: {interval}")
    return int(_INTERVAL_TO_MINUTES[key])


def _to_utc_timestamp(ts: Any) -> pd.Timestamp:
    return pd.to_datetime(ts, utc=True)


def _ms(ts: pd.Timestamp) -> int:
    return int(_to_utc_timestamp(ts).timestamp() * 1000)


def _iso8601_z(ts: pd.Timestamp) -> str:
    return _to_utc_timestamp(ts).isoformat().replace("+00:00", "Z")


def _split_symbol(symbol: str) -> tuple[str, str]:
    raw = str(symbol).upper().replace("-", "").replace("/", "")
    for quote in ("USDT", "USDC", "USD"):
        if raw.endswith(quote) and len(raw) > len(quote):
            return raw[: -len(quote)], quote
    raise ValueError(f"Unsupported symbol format for live feed provider mapping: {symbol}")


@dataclass
class HttpRetryConfig:
    timeout_seconds: float = 10.0
    max_retries: int = 5
    backoff_seconds: float = 1.0
    max_backoff_seconds: float = 30.0


@dataclass
class ProviderRetryConfig:
    max_retries: int = 6
    backoff_seconds: float = 5.0
    max_backoff_seconds: float = 60.0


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
            if "funding_rate" in out.columns:
                out["funding_rate"] = pd.to_numeric(out["funding_rate"], errors="coerce").fillna(0.0)
            else:
                out["funding_rate"] = 0.0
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


class CoinbaseLiveFeed(BaseLiveFeed):
    """Coinbase Exchange spot feed using public candles endpoint."""

    _BASE = "https://api.exchange.coinbase.com"
    _MAX_CANDLES = 300

    def _product_id(self) -> str:
        base, quote = _split_symbol(self.symbol)
        # Prefer USD spot products for fallback when primary is USDT perpetuals.
        quote = {"USDT": "USD"}.get(quote, quote)
        return f"{base}-{quote}"

    def _granularity_seconds(self, interval: str) -> int:
        minutes = interval_to_minutes(interval)
        granularity = {
            1: 60,
            5: 300,
            15: 900,
            60: 3600,
            360: 21600,
            1440: 86400,
        }.get(minutes)
        if granularity is None:
            raise ValueError(f"Unsupported Coinbase interval: {interval}")
        return int(granularity)

    def get_latest_timestamp(self) -> pd.Timestamp:
        now = pd.Timestamp.now(tz="UTC")
        start = now - pd.Timedelta(minutes=max(10, self.interval_minutes * 4))
        bars = self.fetch_bars(start, now, self.interval)
        if bars.empty:
            raise RuntimeError("No bars returned by Coinbase")
        return pd.to_datetime(bars["timestamp"].iloc[-1], utc=True)

    def fetch_bars(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp, interval: str | None = None) -> pd.DataFrame:
        interval = str(interval or self.interval)
        start = _to_utc_timestamp(start_ts)
        end = _to_utc_timestamp(end_ts)
        if end < start:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "bid_ask_spread"])

        granularity = self._granularity_seconds(interval)
        interval_ms = int(granularity * 1000)
        chunk_span = pd.Timedelta(seconds=granularity * (self._MAX_CANDLES - 1))
        product = self._product_id()
        start_ms = _ms(start)
        end_ms = _ms(end)

        rows: list[dict[str, Any]] = []
        cursor = start
        while cursor <= end:
            chunk_end = min(end, cursor + chunk_span)
            payload = _request_json(
                url=f"{self._BASE}/products/{product}/candles",
                params={
                    "granularity": granularity,
                    "start": _iso8601_z(cursor),
                    "end": _iso8601_z(chunk_end),
                },
                retry=self._retry,
            )
            if not isinstance(payload, list) or len(payload) == 0:
                break
            for row in payload:
                if not isinstance(row, list) or len(row) < 6:
                    continue
                open_ms = int(row[0]) * 1000
                if open_ms < start_ms or open_ms > end_ms:
                    continue
                rows.append(
                    {
                        "timestamp": pd.to_datetime(open_ms, unit="ms", utc=True),
                        "open": float(row[3]),
                        "high": float(row[2]),
                        "low": float(row[1]),
                        "close": float(row[4]),
                        "volume": float(row[5]),
                        "bid_ask_spread": 0.0,
                    }
                )
            last_open_ms = max(int(row[0]) * 1000 for row in payload if isinstance(row, list) and len(row) >= 1)
            nxt_ms = last_open_ms + interval_ms
            if nxt_ms <= _ms(cursor):
                break
            cursor = pd.to_datetime(nxt_ms, unit="ms", utc=True)
            if chunk_end >= end:
                break

        out = pd.DataFrame(rows)
        if out.empty:
            return out
        out = out.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        return out

    def fetch_funding(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
        _ = (start_ts, end_ts)
        return pd.DataFrame(columns=["timestamp", "funding_rate"])


class KrakenLiveFeed(BaseLiveFeed):
    """Kraken spot feed using public OHLC endpoint."""

    _BASE = "https://api.kraken.com"

    def _pair(self) -> str:
        base, quote = _split_symbol(self.symbol)
        base = {"BTC": "XBT"}.get(base, base)
        quote = {"USDT": "USD"}.get(quote, quote)
        return f"{base}{quote}"

    def get_latest_timestamp(self) -> pd.Timestamp:
        now = pd.Timestamp.now(tz="UTC")
        start = now - pd.Timedelta(minutes=max(10, self.interval_minutes * 4))
        bars = self.fetch_bars(start, now, self.interval)
        if bars.empty:
            raise RuntimeError("No bars returned by Kraken")
        return pd.to_datetime(bars["timestamp"].iloc[-1], utc=True)

    def fetch_bars(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp, interval: str | None = None) -> pd.DataFrame:
        interval = str(interval or self.interval)
        minutes = interval_to_minutes(interval)
        start = _to_utc_timestamp(start_ts)
        end = _to_utc_timestamp(end_ts)
        if end < start:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume", "bid_ask_spread"])

        start_s = int(start.timestamp())
        end_s = int(end.timestamp())
        interval_s = int(minutes * 60)
        rows: list[dict[str, Any]] = []
        cursor_s = start_s
        while cursor_s <= end_s:
            payload = _request_json(
                url=f"{self._BASE}/0/public/OHLC",
                params={
                    "pair": self._pair(),
                    "interval": minutes,
                    "since": cursor_s,
                },
                retry=self._retry,
            )
            result = (payload or {}).get("result", {}) if isinstance(payload, dict) else {}
            series_key = next((k for k in result.keys() if k != "last"), None) if isinstance(result, dict) else None
            data = result.get(series_key, []) if series_key else []
            if not isinstance(data, list) or len(data) == 0:
                break
            for row in data:
                if not isinstance(row, list) or len(row) < 7:
                    continue
                open_s = int(float(row[0]))
                if open_s < start_s or open_s > end_s:
                    continue
                rows.append(
                    {
                        "timestamp": pd.to_datetime(open_s, unit="s", utc=True),
                        "open": float(row[1]),
                        "high": float(row[2]),
                        "low": float(row[3]),
                        "close": float(row[4]),
                        "volume": float(row[6]),
                        "bid_ask_spread": 0.0,
                    }
                )
            last_open_s = max(int(float(row[0])) for row in data if isinstance(row, list) and len(row) >= 1)
            nxt_s = last_open_s + interval_s
            if nxt_s <= cursor_s:
                break
            cursor_s = nxt_s
            if last_open_s >= end_s:
                break

        out = pd.DataFrame(rows)
        if out.empty:
            return out
        out = out.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        return out

    def fetch_funding(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
        _ = (start_ts, end_ts)
        return pd.DataFrame(columns=["timestamp", "funding_rate"])


class ResilientLiveFeed(BaseLiveFeed):
    """Provider wrapper with failover and retry for live ingestion."""

    def __init__(
        self,
        *,
        primary_provider: str,
        symbol: str,
        interval: str,
        retry: HttpRetryConfig | None = None,
        fallback_provider: str | None = None,
        provider_retry: ProviderRetryConfig | None = None,
    ) -> None:
        super().__init__(symbol=symbol, interval=interval, retry=retry)
        primary = str(primary_provider).strip().lower()
        fallback = str(fallback_provider).strip().lower() if fallback_provider else ""
        self._provider_retry = provider_retry or ProviderRetryConfig()
        self._providers: dict[str, BaseLiveFeed] = {
            primary: _build_single_live_feed(provider=primary, symbol=symbol, interval=interval, retry=self._retry)
        }
        self._primary_provider = primary
        self._active_provider = primary
        self._fallback_provider = ""
        if fallback and fallback != primary:
            self._providers[fallback] = _build_single_live_feed(
                provider=fallback,
                symbol=symbol,
                interval=interval,
                retry=self._retry,
            )
            self._fallback_provider = fallback

    @property
    def active_provider_name(self) -> str:
        return self._active_provider

    @property
    def fallback_provider_name(self) -> str:
        return self._fallback_provider

    def _maybe_switch_to_fallback(self, *, current_provider: str, reason: str) -> bool:
        if not self._fallback_provider:
            return False
        if self._active_provider != current_provider:
            return False
        if self._active_provider == self._fallback_provider:
            return False
        self._active_provider = self._fallback_provider
        LOGGER.warning(
            "live_feed_provider_switch from_provider=%s to_provider=%s reason=%s",
            current_provider,
            self._fallback_provider,
            reason,
        )
        return True

    def _provider_delay_seconds(self, attempt: int) -> float:
        return min(
            float(self._provider_retry.max_backoff_seconds),
            float(self._provider_retry.backoff_seconds) * (2 ** max(0, int(attempt) - 1)),
        )

    def _call_with_failover(self, method_name: str, *args: Any, **kwargs: Any) -> Any:
        attempt = 0
        last_exc: Exception | None = None
        while True:
            attempt += 1
            provider_name = self._active_provider
            provider = self._providers[provider_name]
            try:
                return getattr(provider, method_name)(*args, **kwargs)
            except HTTPError as exc:
                last_exc = exc
                status = int(getattr(exc, "code", 0) or 0)
                LOGGER.warning(
                    "live_feed_provider_http_error provider=%s status_code=%s method=%s attempt=%s",
                    provider_name,
                    status,
                    method_name,
                    attempt,
                )
                if 400 <= status < 600:
                    self._maybe_switch_to_fallback(current_provider=provider_name, reason=f"http_{status}")
            except Exception as exc:
                last_exc = exc
                LOGGER.warning(
                    "live_feed_provider_error provider=%s method=%s attempt=%s err=%s",
                    provider_name,
                    method_name,
                    attempt,
                    exc,
                )
            if attempt >= int(self._provider_retry.max_retries):
                if last_exc is not None:
                    raise last_exc
                raise RuntimeError(f"provider retry exhausted for {method_name}")
            time.sleep(self._provider_delay_seconds(attempt))

    def get_latest_timestamp(self) -> pd.Timestamp:
        return self._call_with_failover("get_latest_timestamp")

    def fetch_bars(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp, interval: str | None = None) -> pd.DataFrame:
        return self._call_with_failover("fetch_bars", start_ts, end_ts, interval)

    def fetch_funding(self, start_ts: pd.Timestamp, end_ts: pd.Timestamp) -> pd.DataFrame:
        return self._call_with_failover("fetch_funding", start_ts, end_ts)


def _build_single_live_feed(
    *,
    provider: str,
    symbol: str,
    interval: str,
    retry: HttpRetryConfig | None = None,
) -> BaseLiveFeed:
    ex = str(provider).strip().lower()
    if ex == "binance":
        return BinanceLiveFeed(symbol=symbol, interval=interval, retry=retry)
    if ex == "bybit":
        return BybitLiveFeed(symbol=symbol, interval=interval, retry=retry)
    if ex == "coinbase":
        return CoinbaseLiveFeed(symbol=symbol, interval=interval, retry=retry)
    if ex == "kraken":
        return KrakenLiveFeed(symbol=symbol, interval=interval, retry=retry)
    raise ValueError(f"Unsupported exchange/provider: {provider}")


def build_live_feed(
    *,
    exchange: str,
    symbol: str,
    interval: str,
    retry: HttpRetryConfig | None = None,
) -> BaseLiveFeed:
    ex = str(exchange).strip().lower()
    fallback_provider = "coinbase" if ex == "binance" else None
    return ResilientLiveFeed(
        primary_provider=ex,
        fallback_provider=fallback_provider,
        symbol=symbol,
        interval=interval,
        retry=retry,
    )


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
