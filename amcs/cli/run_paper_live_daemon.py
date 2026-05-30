"""24/7 paper-live daemon with restart-safe state, health, and alerts."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from email.message import EmailMessage
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import pickle
import signal
import smtplib
import threading
import time
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd

from amcs.cli.run_v5_life_chunks import _capture_runtime_state, _restore_runtime_state
from amcs.common.config import AMCSConfig
from amcs.common.logging import get_logger
from amcs.common.types import ConstitutionDecision, InternalState, Outcome
from amcs.common.utils import ensure_dir, hash_dict, set_global_seed
from amcs.config.load import load_config
from amcs.learning_plane.control.hierarchical.agent import CandidateAMCSAgent
from amcs.learning_plane.evaluation.ablations import _candidate_cfg
from amcs.learning_plane.evaluation.harness import (
    _build_observation,
    _default_immune,
    _derive_features,
    _warmup_index,
)
from amcs.live_plane.constitution.constraints import ConstitutionLayer
from amcs.live_plane.data.live_feed import (
    backfill_missing_bars,
    build_live_feed,
    data_lag_seconds,
    interval_to_minutes,
)
from amcs.live_plane.decision.decision_loop import DecisionLoop
from amcs.live_plane.restart_state import ChunkRuntimeState
from amcs.live_plane.risk.exposure import transaction_cost_proxy
from amcs.live_plane.risk.real_time_metrics import update_internal_state
from amcs.live_plane.health_http import start_health_server


LOGGER = get_logger("amcs.paper_live_daemon")

FROZEN_ADVISORS = [
    "trend",
    "carry",
    "vol",
    "mean_reversion",
    "chop_detector",
    "downside_volatility",
    "vol_risk_premia",
    "skew_asymmetry",
    "funding_pressure",
]

EXPOSURE_ALERT_THRESHOLD = 0.05
DD_VELOCITY_SPIKE_THRESHOLD = 0.002
CHECKPOINT_EVERY_STEPS_DEFAULT = 12
DATA_STALE_MULTIPLIER = 2
MAX_BACKFILL_DAYS_DEFAULT = 7
RAW_BUFFER_MAX_ROWS = 30_000
HEALTH_HTTP_DEFAULT_PORT = 8000
DATA_FETCH_RETRY_BASE_SECONDS = 5.0
DATA_FETCH_RETRY_MAX_SECONDS = 120.0
DEFAULT_CONFIG_NAME = "paper_live"
CONFIG_NAME_TO_PATH = {
    "paper_live": "amcs/config/paper_live.yaml",
    "default": "amcs/config/default.yaml",
    "diagnostic_v5": "amcs/config/diagnostic_v5.yaml",
}


def _resolve_repo_config_path(path: str | Path) -> str:
    raw = str(path)
    candidate_paths: list[Path] = [
        Path(raw),
        Path.cwd() / raw,
        Path(__file__).resolve().parents[2] / raw,
    ]
    if raw.startswith("amcs/config/"):
        suffix = raw.split("amcs/config/", 1)[1]
        candidate_paths.append(Path(__file__).resolve().parents[1] / "config" / suffix)
    for candidate in candidate_paths:
        if candidate.exists():
            return str(candidate)
    return raw


def _resolve_config_path(*, config: str | None, config_name: str | None) -> str:
    if config is None:
        chosen_name = str(config_name or DEFAULT_CONFIG_NAME)
        if chosen_name not in CONFIG_NAME_TO_PATH:
            raise ValueError(f"Unsupported --config_name: {chosen_name}")
        config = CONFIG_NAME_TO_PATH[chosen_name]
    return _resolve_repo_config_path(config)


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _ts(value: Any) -> pd.Timestamp:
    return pd.to_datetime(value, utc=True)


def _to_bool(text: str) -> bool:
    return str(text).strip().lower() in {"1", "true", "yes", "y", "on"}


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, default=str))
        f.write("\n")


def _advisor_rankings(scores: dict[str, float], top_k: int = 3) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    items = [(str(k), float(v)) for k, v in scores.items()]
    if not items:
        return ([], [])
    top = sorted(items, key=lambda kv: (-kv[1], kv[0]))[:top_k]
    bottom = sorted(items, key=lambda kv: (kv[1], kv[0]))[:top_k]
    return (
        [{"advisor": k, "value": float(v)} for k, v in top],
        [{"advisor": k, "value": float(v)} for k, v in bottom],
    )


def _rolling_usefulness(
    history: deque[tuple[pd.Timestamp, dict[str, float]]],
    *,
    advisors: list[str],
    horizon: pd.Timedelta,
    now_ts: pd.Timestamp,
) -> dict[str, float]:
    cutoff = _ts(now_ts) - horizon
    vals: dict[str, list[float]] = {aid: [] for aid in advisors}
    for ts, scores in history:
        if _ts(ts) < cutoff:
            continue
        for aid in advisors:
            vals[aid].append(float((scores or {}).get(aid, 0.0)))
    return {
        aid: float(np.mean(v)) if v else 0.0
        for aid, v in vals.items()
    }


def _side(prev_exposure: float, new_exposure: float) -> str:
    if abs(new_exposure) < 1e-12:
        return "flatten"
    if abs(new_exposure) > abs(prev_exposure):
        return "increase"
    if abs(new_exposure) < abs(prev_exposure):
        return "reduce"
    return "maintain"


class AlertSender:
    def send(self, text: str) -> None:
        raise NotImplementedError


class NullAlertSender(AlertSender):
    def send(self, text: str) -> None:
        _ = text


class TelegramAlertSender(AlertSender):
    def __init__(self, *, token: str, chat_id: str) -> None:
        if not token or not chat_id:
            raise ValueError("Telegram alerts require bot token and chat id")
        self.token = str(token)
        self.chat_id = str(chat_id)

    def send(self, text: str) -> None:
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        body = urlencode({"chat_id": self.chat_id, "text": text}).encode("utf-8")
        req = Request(url, data=body, method="POST")
        with urlopen(req, timeout=10) as _:
            return


class EmailAlertSender(AlertSender):
    def __init__(
        self,
        *,
        host: str,
        port: int,
        username: str,
        password: str,
        sender: str,
        recipient: str,
        starttls: bool = True,
    ) -> None:
        if not host or not sender or not recipient:
            raise ValueError("Email alerts require SMTP host/from/to")
        self.host = str(host)
        self.port = int(port)
        self.username = str(username or "")
        self.password = str(password or "")
        self.sender = str(sender)
        self.recipient = str(recipient)
        self.starttls = bool(starttls)

    def send(self, text: str) -> None:
        msg = EmailMessage()
        msg["Subject"] = "AMCS Paper Live Alert"
        msg["From"] = self.sender
        msg["To"] = self.recipient
        msg.set_content(text)
        with smtplib.SMTP(self.host, self.port, timeout=20) as smtp:
            if self.starttls:
                smtp.starttls()
            if self.username:
                smtp.login(self.username, self.password)
            smtp.send_message(msg)


def _build_alert_sender(args: argparse.Namespace) -> AlertSender:
    channel = str(args.alerts).strip().lower()
    if channel == "none":
        return NullAlertSender()
    if channel == "telegram":
        return TelegramAlertSender(
            token=str(args.telegram_bot_token or ""),
            chat_id=str(args.telegram_chat_id or ""),
        )
    if channel == "email":
        return EmailAlertSender(
            host=str(args.smtp_host or ""),
            port=int(args.smtp_port),
            username=str(args.smtp_username or ""),
            password=str(args.smtp_password or ""),
            sender=str(args.smtp_from or ""),
            recipient=str(args.smtp_to or ""),
            starttls=_to_bool(str(args.smtp_starttls)),
        )
    raise ValueError(f"Unsupported alert channel: {args.alerts}")


def _format_alert(event_type: str, *, symbol: str, now_ts: pd.Timestamp, fields: dict[str, Any]) -> str:
    head = f"[AMCS][{event_type}] {str(_ts(now_ts))} {symbol}"
    parts = [f"{k}={v}" for k, v in fields.items()]
    return " ".join([head] + parts)


class _HealthHandler(BaseHTTPRequestHandler):
    health_path: Path | None = None

    def do_GET(self) -> None:  # noqa: N802
        path = str(getattr(self, "path", "/"))
        if path not in {"/", "/health", "/health.json"}:
            self.send_response(404)
            self.end_headers()
            return
        hp = self.health_path
        if hp is None or not hp.exists():
            self.send_response(503)
            self.end_headers()
            return
        raw = hp.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
        _ = (format, args)


def _start_health_server(health_path: Path, *, port: int) -> ThreadingHTTPServer:
    _HealthHandler.health_path = health_path
    srv = ThreadingHTTPServer(("127.0.0.1", int(port)), _HealthHandler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv


class BinanceWebsocketTimestampHint:
    """Optional websocket timestamp hint for Binance kline stream."""

    def __init__(self, *, symbol: str, interval: str) -> None:
        self.symbol = str(symbol).lower()
        self.interval = str(interval).lower()
        self.latest_closed_ts: pd.Timestamp | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._enabled = False
        try:
            import websocket  # type: ignore

            self._websocket = websocket
            self._enabled = True
        except Exception:
            self._websocket = None

    @property
    def enabled(self) -> bool:
        return bool(self._enabled)

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return

        def _run() -> None:
            ws_mod = self._websocket
            if ws_mod is None:
                return
            url = f"wss://fstream.binance.com/ws/{self.symbol}@kline_{self.interval}"
            while not self._stop.is_set():
                try:
                    ws = ws_mod.create_connection(url, timeout=20)
                    while not self._stop.is_set():
                        raw = ws.recv()
                        if not raw:
                            continue
                        msg = json.loads(raw)
                        k = (msg or {}).get("k", {}) if isinstance(msg, dict) else {}
                        if bool(k.get("x", False)):
                            open_ms = int(k.get("t", 0))
                            self.latest_closed_ts = pd.to_datetime(open_ms, unit="ms", utc=True)
                    ws.close()
                except Exception:
                    time.sleep(2.0)

        self._thread = threading.Thread(target=_run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()


@dataclass
class DaemonMeta:
    last_processed_obs_ts: str = ""
    last_successful_bar_ts: str = ""
    last_mode: str = "NORMAL"
    last_daily_report_date: str = ""
    stale_alert_active: bool = False
    processed_steps: int = 0
    last_dd_spike_alert_ts: str = ""
    last_checkpoint_path: str = ""
    last_tail_alert_ts: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "last_processed_obs_ts": str(self.last_processed_obs_ts),
            "last_successful_bar_ts": str(self.last_successful_bar_ts),
            "last_mode": str(self.last_mode),
            "last_daily_report_date": str(self.last_daily_report_date),
            "stale_alert_active": bool(self.stale_alert_active),
            "processed_steps": int(self.processed_steps),
            "last_dd_spike_alert_ts": str(self.last_dd_spike_alert_ts),
            "last_checkpoint_path": str(self.last_checkpoint_path),
            "last_tail_alert_ts": str(self.last_tail_alert_ts),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "DaemonMeta":
        p = payload or {}
        return cls(
            last_processed_obs_ts=str(p.get("last_processed_obs_ts", "")),
            last_successful_bar_ts=str(p.get("last_successful_bar_ts", "")),
            last_mode=str(p.get("last_mode", "NORMAL")),
            last_daily_report_date=str(p.get("last_daily_report_date", "")),
            stale_alert_active=bool(p.get("stale_alert_active", False)),
            processed_steps=int(p.get("processed_steps", 0)),
            last_dd_spike_alert_ts=str(p.get("last_dd_spike_alert_ts", "")),
            last_checkpoint_path=str(p.get("last_checkpoint_path", "")),
            last_tail_alert_ts=str(p.get("last_tail_alert_ts", "")),
        )


class PaperLiveEngine:
    """Step-by-step AMCS execution state for daemon runtime."""

    def __init__(self, cfg: AMCSConfig, *, agent_name: str = "v5_amcs") -> None:
        if agent_name != "v5_amcs":
            raise ValueError("Paper-live daemon currently supports agent=v5_amcs only")
        self.cfg = cfg
        self.agent = CandidateAMCSAgent(_candidate_cfg(cfg))
        self.agent.name = "v5_amcs"
        self.constitution = ConstitutionLayer(cfg.constitution)
        self.loop = DecisionLoop(self.constitution)
        self.internal = InternalState(
            equity=1.0,
            peak_equity=1.0,
            drawdown=0.0,
            day_start_equity=1.0,
        )
        self.daily_loss_pct = 0.0
        self.drawdown_velocity = 0.0
        self.max_drawdown_so_far = 0.0
        self.next_chunk_idx = 0
        self.replay_step_count = 0

    def restore(self, runtime: ChunkRuntimeState) -> None:
        (
            self.internal,
            self.daily_loss_pct,
            self.drawdown_velocity,
            self.max_drawdown_so_far,
            self.next_chunk_idx,
            self.replay_step_count,
        ) = _restore_runtime_state(agent=self.agent, state=runtime)

    def checkpoint(self, *, config_hash: str) -> ChunkRuntimeState:
        return _capture_runtime_state(
            config_hash=config_hash,
            agent=self.agent,
            next_chunk_idx=int(self.next_chunk_idx),
            replay_step_count=int(self.replay_step_count),
            internal=self.internal,
            daily_loss_pct=float(self.daily_loss_pct),
            drawdown_velocity=float(self.drawdown_velocity),
            max_drawdown_so_far=float(self.max_drawdown_so_far),
        )

    def step(self, *, row: pd.Series, next_row: pd.Series, symbol: str, dry_run: bool) -> dict[str, Any]:
        obs = _build_observation(row)
        prev_exposure = float(self.internal.exposure)
        self.agent.observe(obs, self.internal)
        proposal = self.agent.propose_action()
        immune = self.agent.immune_signal() if hasattr(self.agent, "immune_signal") else _default_immune(proposal)
        decision_ctx = self.agent.decision_context() if hasattr(self.agent, "decision_context") else {}

        step = self.loop.step(
            proposal=proposal,
            observation=obs,
            internal=self.internal,
            immune_signal=immune,
            drawdown_velocity=self.drawdown_velocity,
            daily_loss_pct=self.daily_loss_pct,
        )
        decision: ConstitutionDecision = step.decision

        spread = float(row.get("bid_ask_spread", 0.0))
        cost_proxy = transaction_cost_proxy(
            prev_exposure=float(self.internal.exposure),
            next_exposure=float(decision.final_target_exposure),
            spread=spread,
            urgency=proposal.urgency,
        )
        return_next = float(row["return_next"])
        funding_rate = float(row.get("funding_rate", 0.0))
        pnl_delta = (
            decision.final_target_exposure * return_next
            - cost_proxy
            - decision.final_target_exposure * funding_rate
        )
        risk_upd = update_internal_state(
            internal=self.internal,
            timestamp=next_row["timestamp"].to_pydatetime(),
            pnl_delta=pnl_delta,
            new_exposure=decision.final_target_exposure,
        )
        updated_internal = risk_upd.internal.model_copy(
            update={
                "posture": decision.final_posture,
                "kill_switch_engaged": decision.kill_switch_engaged,
                "risk_budget": immune.throttle,
            }
        )
        outcome = Outcome(
            timestamp=next_row["timestamp"].to_pydatetime(),
            return_next=return_next,
            pnl_delta=pnl_delta,
            cost_proxy=cost_proxy,
            equity=updated_internal.equity,
            drawdown=updated_internal.drawdown,
        )
        self.agent.update(outcome)

        self.replay_step_count += 1
        self.internal = updated_internal
        self.daily_loss_pct = risk_upd.daily_loss_pct
        self.drawdown_velocity = risk_upd.drawdown_velocity
        self.max_drawdown_so_far = max(self.max_drawdown_so_far, float(updated_internal.drawdown))

        new_exposure = float(decision.final_target_exposure)
        delta_exposure = float(new_exposure - prev_exposure)
        intended_order: dict[str, Any] | None = None
        if abs(delta_exposure) > 1e-12:
            intended_order = {
                "timestamp": str(_ts(row["timestamp"])),
                "symbol": str(symbol),
                "side": _side(prev_exposure, new_exposure),
                "prev_exposure": float(prev_exposure),
                "new_exposure": float(new_exposure),
                "delta_exposure": float(delta_exposure),
                "dry_run": bool(dry_run),
                "reason": str(decision_ctx.get("chosen_action", "maintain")),
            }

        usefulness = (decision_ctx.get("alpha_usefulness_scores", {}) or {}) if isinstance(decision_ctx, dict) else {}
        usefulness = {str(k): float(v) for k, v in usefulness.items()}
        weights = (decision_ctx.get("alpha_weights", {}) or {}) if isinstance(decision_ctx, dict) else {}
        weights = {str(k): float(v) for k, v in weights.items()}
        mode = str(decision_ctx.get("drawdown_state", "NORMAL"))
        chosen_tail_prob = float(decision_ctx.get("chosen_tail_probability", 0.0))
        immune_reason = str(decision_ctx.get("immune_reason_code", ""))
        immune_diag = (
            ((decision_ctx.get("immune_directive", {}) or {}).get("diagnostics", []))
            if isinstance(decision_ctx, dict)
            else []
        )
        tail_event = bool(
            chosen_tail_prob >= 0.5
            or "TAIL" in immune_reason.upper()
            or any("TAIL" in str(x).upper() for x in immune_diag)
        )

        return {
            "timestamp": _ts(row["timestamp"]),
            "equity": float(updated_internal.equity),
            "drawdown": float(updated_internal.drawdown),
            "exposure": float(new_exposure),
            "delta_exposure": float(delta_exposure),
            "pnl_delta": float(pnl_delta),
            "immune_intervention": bool(decision_ctx.get("immune_intervention", False)),
            "mode": mode,
            "recovery_active": bool(decision_ctx.get("recovery_active", False)),
            "chosen_tail_probability": float(chosen_tail_prob),
            "tail_event": bool(tail_event),
            "alpha_usefulness_scores": usefulness,
            "alpha_weights": weights,
            "intended_order": intended_order,
            "decision_context": decision_ctx,
        }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AMCS paper-live daemon (paper trading only)")
    p.add_argument("--config", default=None)
    p.add_argument("--config_name", choices=sorted(CONFIG_NAME_TO_PATH.keys()), default=None)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--bar_interval", default="5m")
    p.add_argument("--exchange", default="binance", choices=["binance", "coinbase", "kraken", "bybit"])
    p.add_argument("--mode", default=None, choices=["polling", "websocket"])
    p.add_argument("--state_dir", default=None)
    p.add_argument("--artifact_dir", default=None)
    p.add_argument("--alerts", default="none", choices=["telegram", "email", "none"])
    p.add_argument("--telegram_bot_token", default=os.getenv("TELEGRAM_BOT_TOKEN", ""))
    p.add_argument("--telegram_chat_id", default=os.getenv("TELEGRAM_CHAT_ID", ""))
    p.add_argument("--smtp_host", default=os.getenv("SMTP_HOST", ""))
    p.add_argument("--smtp_port", type=int, default=int(os.getenv("SMTP_PORT", "587")))
    p.add_argument("--smtp_username", default=os.getenv("SMTP_USERNAME", ""))
    p.add_argument("--smtp_password", default=os.getenv("SMTP_PASSWORD", ""))
    p.add_argument("--smtp_from", default=os.getenv("SMTP_FROM", ""))
    p.add_argument("--smtp_to", default=os.getenv("SMTP_TO", ""))
    p.add_argument("--smtp_starttls", default=os.getenv("SMTP_STARTTLS", "true"))
    p.add_argument("--dry_run", default="true")
    p.add_argument("--checkpoint_every_steps", type=int, default=None)
    p.add_argument("--max_backfill_days", type=int, default=None)
    p.add_argument("--poll_seconds", type=float, default=None)
    p.add_argument("--health_http", action="store_true")
    p.add_argument("--health_port", type=int, default=None)
    p.add_argument("--max_loops", type=int, default=0, help="For test/debug only. 0 means forever.")
    args = p.parse_args()
    args.config = _resolve_config_path(config=args.config, config_name=args.config_name)
    return args


class PaperLiveDaemon:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        if not _to_bool(str(args.dry_run)):
            raise ValueError("Paper-live daemon only supports --dry_run true")

        loaded = load_config(args.config, require_recovery=True)
        self.cfg = loaded.cfg
        paper_live_cfg_raw = loaded.raw.get("paper_live", {})
        paper_live_cfg = dict(paper_live_cfg_raw) if isinstance(paper_live_cfg_raw, dict) else {}

        if args.mode is None:
            args.mode = str(paper_live_cfg.get("mode", "polling"))
        if args.state_dir is None:
            args.state_dir = str(paper_live_cfg.get("state_dir", "./state"))
        if args.checkpoint_every_steps is None:
            args.checkpoint_every_steps = int(
                paper_live_cfg.get("checkpoint_every_steps", CHECKPOINT_EVERY_STEPS_DEFAULT)
            )
        if args.max_backfill_days is None:
            args.max_backfill_days = int(paper_live_cfg.get("max_backfill_days", MAX_BACKFILL_DAYS_DEFAULT))
        if args.poll_seconds is None:
            args.poll_seconds = float(paper_live_cfg.get("poll_seconds", 15.0))
        if args.health_port is None:
            args.health_port = int(paper_live_cfg.get("health_port", HEALTH_HTTP_DEFAULT_PORT))
        if not bool(args.health_http):
            args.health_http = _to_bool(str(paper_live_cfg.get("health_http_enabled", False)))
        if args.artifact_dir is None:
            now_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            artifact_root = str(paper_live_cfg.get("artifact_root", "./artifacts/amcs_paper_live"))
            args.artifact_dir = f"{artifact_root}_{now_tag}"

        cfg_frozen = paper_live_cfg.get("frozen_advisors")
        if isinstance(cfg_frozen, list) and cfg_frozen:
            cfg_frozen_advisors = [str(x) for x in cfg_frozen]
            if cfg_frozen_advisors != FROZEN_ADVISORS:
                raise ValueError(
                    f"paper_live.frozen_advisors mismatch. expected={FROZEN_ADVISORS} got={cfg_frozen_advisors}"
                )

        set_global_seed(int(self.cfg.run.seed))

        self.interval_minutes = interval_to_minutes(args.bar_interval)
        cfg_interval = int(self.cfg.data.interval_minutes)
        if cfg_interval != self.interval_minutes:
            LOGGER.warning(
                "interval_mismatch config=%s cli=%s; daemon will use cli interval for ingest",
                cfg_interval,
                self.interval_minutes,
            )

        self.feed = build_live_feed(
            exchange=args.exchange,
            symbol=args.symbol,
            interval=args.bar_interval,
        )
        self.alert_sender = _build_alert_sender(args)
        self.engine = PaperLiveEngine(self.cfg, agent_name="v5_amcs")
        self.advisors = self.engine.agent.alpha_advisor.advisor_ids()
        if set(self.advisors) != set(FROZEN_ADVISORS):
            raise ValueError(f"Advisor set mismatch. expected={FROZEN_ADVISORS} got={self.advisors}")

        self.config_hash = hash_dict(self.cfg.model_dump(mode="python"))
        self.state_dir = ensure_dir(args.state_dir)
        self.artifact_dir = ensure_dir(args.artifact_dir)
        self.logs_dir = ensure_dir(self.artifact_dir / "logs")
        self.reports_dir = ensure_dir(self.artifact_dir / "reports")
        self.snapshots_dir = ensure_dir(self.artifact_dir / "snapshots")

        self.restart_path = self.state_dir / "restart_state.pkl"
        self.meta_path = self.state_dir / "daemon_meta.json"
        self.raw_cache_path = self.state_dir / "raw_buffer.csv"
        self.health_path = self.state_dir / "health.json"

        self.events_path = self.logs_dir / "events.jsonl"
        self.orders_path = self.logs_dir / "intended_orders.jsonl"
        self.timeseries_path = self.logs_dir / "timeseries.csv"

        self.raw_df = pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume", "funding_rate", "bid_ask_spread"]
        )
        self.meta = DaemonMeta()
        self.usefulness_history: deque[tuple[pd.Timestamp, dict[str, float]]] = deque(maxlen=20_000)
        self.drawdown_history: deque[tuple[pd.Timestamp, float]] = deque(maxlen=2_000)
        self.daily_records: dict[str, list[dict[str, Any]]] = {}
        self.last_tail_prob = 0.0
        self.stop_event = threading.Event()
        self.health_http_srv: ThreadingHTTPServer | None = None
        self.ws_hint: BinanceWebsocketTimestampHint | None = None
        self.steps_since_checkpoint = 0
        self.consecutive_data_fetch_failures = 0

    def _install_signal_handlers(self) -> None:
        def _handle(signum: int, frame: Any) -> None:
            _ = frame
            LOGGER.info("received_signal=%s; shutting_down=true", signum)
            self.stop_event.set()

        signal.signal(signal.SIGTERM, _handle)
        signal.signal(signal.SIGINT, _handle)

    def _send_alert(self, event_type: str, fields: dict[str, Any]) -> None:
        now_ts = _utc_now()
        text = _format_alert(
            event_type,
            symbol=self.args.symbol,
            now_ts=now_ts,
            fields=fields,
        )
        try:
            self.alert_sender.send(text)
        except Exception as exc:
            LOGGER.exception("alert_send_failed event=%s err=%s", event_type, exc)
        _append_jsonl(
            self.events_path,
            {"timestamp": str(now_ts), "event_type": event_type, "symbol": self.args.symbol, "fields": fields},
        )

    def _load_state(self) -> None:
        if self.meta_path.exists():
            self.meta = DaemonMeta.from_dict(json.loads(self.meta_path.read_text(encoding="utf-8")))
        if self.raw_cache_path.exists():
            df = pd.read_csv(self.raw_cache_path)
            if not df.empty:
                df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
                self.raw_df = df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)
        if self.restart_path.exists():
            payload = pickle.loads(self.restart_path.read_bytes())
            runtime = ChunkRuntimeState.from_payload(payload)
            self.engine.restore(runtime)
            self.steps_since_checkpoint = 0
            LOGGER.info("checkpoint_loaded path=%s replay_steps=%s", self.restart_path, runtime.replay_step_count)

    def _persist_state(self) -> None:
        runtime = self.engine.checkpoint(config_hash=self.config_hash)
        self.restart_path.write_bytes(pickle.dumps(runtime.to_payload()))
        self.meta.last_checkpoint_path = str(self.restart_path)
        _write_json_atomic(self.meta_path, self.meta.to_dict())
        if not self.raw_df.empty:
            keep = self.raw_df.tail(RAW_BUFFER_MAX_ROWS).copy()
            keep.to_csv(self.raw_cache_path, index=False)
        self.steps_since_checkpoint = 0

    def _persist_meta_only(self) -> None:
        _write_json_atomic(self.meta_path, self.meta.to_dict())

    def _record_last_successful_bar_ts(self) -> None:
        if self.raw_df.empty:
            return
        last_bar_ts = _ts(self.raw_df["timestamp"].iloc[-1])
        last_bar_str = str(last_bar_ts)
        if self.meta.last_successful_bar_ts == last_bar_str:
            return
        self.meta.last_successful_bar_ts = last_bar_str
        self._persist_meta_only()

    def _data_fetch_backoff_seconds(self, failures: int) -> float:
        return min(
            float(DATA_FETCH_RETRY_MAX_SECONDS),
            float(DATA_FETCH_RETRY_BASE_SECONDS) * (2 ** max(0, int(failures) - 1)),
        )

    def _feed_provider_name(self) -> str:
        provider_name = getattr(self.feed, "active_provider_name", "")
        if provider_name:
            return str(provider_name)
        return str(self.args.exchange)

    def _fetch_incremental_with_retry(self) -> pd.Timestamp | None:
        while not self.stop_event.is_set():
            try:
                latest = self._fetch_incremental()
                self._record_last_successful_bar_ts()
                if self.consecutive_data_fetch_failures > 0:
                    self._send_alert(
                        "DATA_FETCH_RECOVERED",
                        {
                            "provider": self._feed_provider_name(),
                            "consecutive_failures": str(self.consecutive_data_fetch_failures),
                            "last_successful_bar_ts": str(self.meta.last_successful_bar_ts or ""),
                        },
                    )
                self.consecutive_data_fetch_failures = 0
                return latest
            except Exception as exc:
                self.consecutive_data_fetch_failures += 1
                backoff_seconds = self._data_fetch_backoff_seconds(self.consecutive_data_fetch_failures)
                provider_name = self._feed_provider_name()
                LOGGER.exception(
                    "data_fetch_failed provider=%s consecutive_failures=%s backoff_seconds=%.1f err=%s",
                    provider_name,
                    self.consecutive_data_fetch_failures,
                    backoff_seconds,
                    exc,
                )
                self._send_alert(
                    "DATA_FETCH_ERROR",
                    {
                        "provider": provider_name,
                        "consecutive_failures": str(self.consecutive_data_fetch_failures),
                        "backoff_seconds": f"{backoff_seconds:.1f}",
                        "error": str(exc),
                        "last_successful_bar_ts": str(self.meta.last_successful_bar_ts or ""),
                    },
                )
                if self.stop_event.wait(backoff_seconds):
                    return None
        return None

    def _bootstrap_if_needed(self) -> None:
        if not self.raw_df.empty:
            return
        latest = self.feed.get_latest_timestamp()
        warmup = int(_warmup_index(self.cfg))
        bootstrap_steps = max(int((7 * 24 * 60) / self.interval_minutes), warmup + 20)
        start = latest - pd.Timedelta(minutes=self.interval_minutes * bootstrap_steps)
        self.raw_df = self.feed.fetch_window(start, latest)
        self.raw_df = backfill_missing_bars(
            df=self.raw_df,
            feed=self.feed,
            interval_minutes=self.interval_minutes,
            max_backfill_days=int(self.args.max_backfill_days),
            now_ts=latest,
        )
        self.raw_df = self.raw_df.sort_values("timestamp").drop_duplicates("timestamp", keep="last").reset_index(drop=True)

    def _fetch_incremental(self) -> pd.Timestamp:
        latest = self.feed.get_latest_timestamp()
        if self.raw_df.empty:
            self._bootstrap_if_needed()
            return latest

        last_ts = _ts(self.raw_df["timestamp"].iloc[-1])
        step = pd.Timedelta(minutes=self.interval_minutes)
        if latest >= last_ts + step:
            new_df = self.feed.fetch_window(last_ts + step, latest)
            if not new_df.empty:
                self.raw_df = pd.concat([self.raw_df, new_df], ignore_index=True)

        self.raw_df = backfill_missing_bars(
            df=self.raw_df,
            feed=self.feed,
            interval_minutes=self.interval_minutes,
            max_backfill_days=int(self.args.max_backfill_days),
            now_ts=latest,
        )
        self.raw_df = (
            self.raw_df.sort_values("timestamp")
            .drop_duplicates("timestamp", keep="last")
            .tail(RAW_BUFFER_MAX_ROWS)
            .reset_index(drop=True)
        )
        return latest

    def _next_t(self, feat_df: pd.DataFrame) -> int:
        warmup = int(_warmup_index(self.cfg))
        if not self.meta.last_processed_obs_ts:
            return warmup
        last_obs_ts = _ts(self.meta.last_processed_obs_ts)
        idx = feat_df.index[feat_df["timestamp"] > last_obs_ts]
        if len(idx) == 0:
            return len(feat_df) - 1
        return max(warmup, int(idx.min()))

    def _update_timeseries_log(self, rec: dict[str, Any]) -> None:
        row = {
            "timestamp": str(_ts(rec["timestamp"])),
            "equity": float(rec["equity"]),
            "drawdown": float(rec["drawdown"]),
            "exposure": float(rec["exposure"]),
            "pnl_delta": float(rec["pnl_delta"]),
            "mode": str(rec["mode"]),
            "immune_intervention": bool(rec["immune_intervention"]),
            "chosen_tail_probability": float(rec["chosen_tail_probability"]),
        }
        for aid in self.advisors:
            row[f"alpha_usefulness_{aid}"] = float((rec["alpha_usefulness_scores"] or {}).get(aid, 0.0))
        df = pd.DataFrame([row])
        df.to_csv(
            self.timeseries_path,
            mode="a" if self.timeseries_path.exists() else "w",
            index=False,
            header=not self.timeseries_path.exists(),
        )

    def _maybe_daily_report(self) -> None:
        now = _utc_now()
        if now.hour != 0 or now.minute < 5:
            return
        target = (now - pd.Timedelta(days=1)).date().isoformat()
        if self.meta.last_daily_report_date == target:
            return

        rows = self.daily_records.get(target, [])
        if not rows:
            self.meta.last_daily_report_date = target
            return
        day_df = pd.DataFrame(rows)
        day_df["timestamp"] = pd.to_datetime(day_df["timestamp"], utc=True)
        day_df = day_df.sort_values("timestamp").reset_index(drop=True)

        mode_col = day_df["mode"].astype(str)
        state_breakdown = {
            "NORMAL": float((mode_col == "NORMAL").mean()),
            "WOUNDED": float((mode_col == "WOUNDED").mean()),
            "PROBATION": float((mode_col == "PROBATION").mean()),
            "RECOVERY": float(day_df["recovery_active"].astype(bool).mean()),
        }
        use_1d = _rolling_usefulness(
            self.usefulness_history,
            advisors=self.advisors,
            horizon=pd.Timedelta(days=1),
            now_ts=day_df["timestamp"].iloc[-1],
        )
        top3, bottom3 = _advisor_rankings(use_1d)
        report = {
            "date": target,
            "pnl_day": float(day_df["equity"].iloc[-1] - day_df["equity"].iloc[0]),
            "equity": float(day_df["equity"].iloc[-1]),
            "max_dd_to_date": float(day_df["drawdown"].max()),
            "state_time_breakdown": state_breakdown,
            "avg_exposure": float(day_df["exposure"].astype(float).mean()),
            "pct_flat": float((np.abs(day_df["exposure"].astype(float).to_numpy()) <= 1e-12).mean()),
            "top_3_advisors_by_usefulness": top3,
            "bottom_3_advisors_by_usefulness": bottom3,
            "immune_interventions_count": int(day_df["immune_intervention"].astype(bool).sum()),
        }
        daily_path = self.reports_dir / f"daily_report_{target}.json"
        _write_json_atomic(daily_path, report)

        list_path = self.reports_dir / "daily_reports.json"
        if list_path.exists():
            payload = json.loads(list_path.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                payload = []
        else:
            payload = []
        payload.append(report)
        _write_json_atomic(list_path, {"days": payload})

        self._send_alert(
            "DAILY_SUMMARY",
            {
                "date": target,
                "equity": f"{report['equity']:.6f}",
                "pnl_day": f"{report['pnl_day']:.6f}",
                "max_dd": f"{report['max_dd_to_date']:.6f}",
                "pct_flat": f"{report['pct_flat']:.3f}",
            },
        )
        self.meta.last_daily_report_date = target

    def _update_health(self, *, last_bar_ts: pd.Timestamp | None, checkpoint_path: Path) -> None:
        now = _utc_now()
        use_1d = _rolling_usefulness(
            self.usefulness_history,
            advisors=self.advisors,
            horizon=pd.Timedelta(days=1),
            now_ts=now,
        )
        top1d, bottom1d = _advisor_rankings(use_1d)
        payload = {
            "timestamp": str(now),
            "symbol": self.args.symbol,
            "mode": self.meta.last_mode,
            "equity": float(self.engine.internal.equity),
            "exposure": float(self.engine.internal.exposure),
            "max_dd_to_date": float(self.engine.max_drawdown_so_far),
            "tail_prob_estimate": float(self.last_tail_prob),
            "last_bar_ts": str(last_bar_ts) if last_bar_ts is not None else "",
            "last_successful_bar_ts": str(self.meta.last_successful_bar_ts or ""),
            "data_lag_seconds": float(data_lag_seconds(last_bar_ts=last_bar_ts, now_ts=now)),
            "top_advisors_1d": top1d,
            "bottom_advisors_1d": bottom1d,
            "checkpoint_path": str(checkpoint_path),
        }
        _write_json_atomic(self.health_path, payload)

    def _write_snapshot(self, rec: dict[str, Any], checkpoint_path: Path) -> None:
        now = _utc_now()
        use_1d = _rolling_usefulness(
            self.usefulness_history,
            advisors=self.advisors,
            horizon=pd.Timedelta(days=1),
            now_ts=now,
        )
        use_7d = _rolling_usefulness(
            self.usefulness_history,
            advisors=self.advisors,
            horizon=pd.Timedelta(days=7),
            now_ts=now,
        )
        top1d, bottom1d = _advisor_rankings(use_1d)
        top7d, bottom7d = _advisor_rankings(use_7d)
        snap = {
            "timestamp": str(now),
            "symbol": self.args.symbol,
            "exchange": self.args.exchange,
            "mode": str(rec["mode"]),
            "equity": float(rec["equity"]),
            "drawdown": float(rec["drawdown"]),
            "exposure": float(rec["exposure"]),
            "chosen_tail_probability": float(rec["chosen_tail_probability"]),
            "tail_event": bool(rec["tail_event"]),
            "intended_order": rec.get("intended_order"),
            "top_advisors_1d": top1d,
            "bottom_advisors_1d": bottom1d,
            "top_advisors_7d": top7d,
            "bottom_advisors_7d": bottom7d,
            "checkpoint_path": str(checkpoint_path),
        }
        _write_json_atomic(self.snapshots_dir / "current_snapshot.json", snap)

    def run(self) -> None:
        self._install_signal_handlers()
        self._load_state()

        if bool(self.args.health_http):
            self.health_http_srv = _start_health_server(self.health_path, port=int(self.args.health_port))

        if self.args.mode == "websocket" and self.args.exchange == "binance":
            self.ws_hint = BinanceWebsocketTimestampHint(
                symbol=self.args.symbol,
                interval=self.args.bar_interval,
            )
            if self.ws_hint.enabled:
                self.ws_hint.start()
            else:
                LOGGER.warning("websocket_mode_requested_but_dependency_missing; falling back to polling")

        loops = 0
        checkpoint_every = max(1, int(self.args.checkpoint_every_steps))
        interval_seconds = float(self.interval_minutes * 60)
        stale_threshold = interval_seconds * float(DATA_STALE_MULTIPLIER)

        while not self.stop_event.is_set():
            loops += 1
            latest_bar_ts = self._fetch_incremental_with_retry()
            if latest_bar_ts is None:
                break

            last_bar_ts = _ts(self.raw_df["timestamp"].iloc[-1]) if not self.raw_df.empty else None
            lag_seconds = data_lag_seconds(last_bar_ts=last_bar_ts, now_ts=_utc_now())
            if lag_seconds > stale_threshold and not self.meta.stale_alert_active:
                self.meta.stale_alert_active = True
                self._send_alert(
                    "DATA_STALE",
                    {
                        "lag_seconds": f"{lag_seconds:.1f}",
                        "threshold_seconds": f"{stale_threshold:.1f}",
                        "last_bar_ts": str(last_bar_ts) if last_bar_ts is not None else "",
                    },
                )
            if lag_seconds <= stale_threshold:
                self.meta.stale_alert_active = False

            feat_df = _derive_features(self.raw_df.copy(), self.cfg)
            if len(feat_df) < 3:
                self._update_health(last_bar_ts=last_bar_ts, checkpoint_path=self.restart_path)
                if self.args.max_loops > 0 and loops >= int(self.args.max_loops):
                    break
                time.sleep(float(self.args.poll_seconds))
                continue

            next_t = self._next_t(feat_df)
            end_exclusive = len(feat_df) - 1
            processed = 0
            for t in range(next_t, end_exclusive):
                row = feat_df.iloc[t]
                next_row = feat_df.iloc[t + 1]
                rec = self.engine.step(row=row, next_row=next_row, symbol=self.args.symbol, dry_run=True)
                processed += 1
                self.steps_since_checkpoint += 1
                self.meta.processed_steps += 1
                self.meta.last_processed_obs_ts = str(_ts(rec["timestamp"]))

                mode = str(rec["mode"])
                if mode != self.meta.last_mode:
                    self._send_alert(
                        "MODE_CHANGE",
                        {
                            "from_mode": self.meta.last_mode,
                            "to_mode": mode,
                            "equity": f"{rec['equity']:.6f}",
                            "drawdown": f"{rec['drawdown']:.6f}",
                        },
                    )
                    self.meta.last_mode = mode

                delta_exposure = float(rec["delta_exposure"])
                if abs(delta_exposure) > float(EXPOSURE_ALERT_THRESHOLD):
                    self._send_alert(
                        "EXPOSURE_CHANGE",
                        {
                            "delta_exposure": f"{delta_exposure:.6f}",
                            "new_exposure": f"{rec['exposure']:.6f}",
                        },
                    )

                self.drawdown_history.append((rec["timestamp"], float(rec["drawdown"])))
                one_hour_ago = _ts(rec["timestamp"]) - pd.Timedelta(hours=1)
                while self.drawdown_history and _ts(self.drawdown_history[0][0]) < one_hour_ago:
                    self.drawdown_history.popleft()
                if self.drawdown_history:
                    min_dd = min(float(x[1]) for x in self.drawdown_history)
                    dd_increment = float(rec["drawdown"]) - min_dd
                    last_alert = _ts(self.meta.last_dd_spike_alert_ts) if self.meta.last_dd_spike_alert_ts else None
                    cooldown_ok = last_alert is None or (_ts(rec["timestamp"]) - last_alert) >= pd.Timedelta(hours=1)
                    if dd_increment > DD_VELOCITY_SPIKE_THRESHOLD and cooldown_ok:
                        self._send_alert(
                            "DRAWDOWN_VELOCITY_SPIKE",
                            {
                                "dd_increment_1h": f"{dd_increment:.6f}",
                                "threshold": f"{DD_VELOCITY_SPIKE_THRESHOLD:.6f}",
                            },
                        )
                        self.meta.last_dd_spike_alert_ts = str(_ts(rec["timestamp"]))

                if bool(rec["tail_event"]):
                    last_tail = _ts(self.meta.last_tail_alert_ts) if self.meta.last_tail_alert_ts else None
                    cooldown_ok = last_tail is None or (_ts(rec["timestamp"]) - last_tail) >= pd.Timedelta(minutes=30)
                    if cooldown_ok:
                        self._send_alert(
                            "TAIL_EVENT",
                            {
                                "tail_probability": f"{rec['chosen_tail_probability']:.6f}",
                                "mode": mode,
                            },
                        )
                        self.meta.last_tail_alert_ts = str(_ts(rec["timestamp"]))

                self.last_tail_prob = float(rec["chosen_tail_probability"])
                self.usefulness_history.append((_ts(rec["timestamp"]), dict(rec["alpha_usefulness_scores"])))

                day_key = _ts(rec["timestamp"]).date().isoformat()
                self.daily_records.setdefault(day_key, []).append(
                    {
                        "timestamp": str(_ts(rec["timestamp"])),
                        "equity": float(rec["equity"]),
                        "drawdown": float(rec["drawdown"]),
                        "exposure": float(rec["exposure"]),
                        "pnl_delta": float(rec["pnl_delta"]),
                        "mode": str(rec["mode"]),
                        "recovery_active": bool(rec["recovery_active"]),
                        "immune_intervention": bool(rec["immune_intervention"]),
                    }
                )

                self._update_timeseries_log(rec)
                if rec.get("intended_order") is not None:
                    _append_jsonl(self.orders_path, rec["intended_order"])
                self._write_snapshot(rec, checkpoint_path=self.restart_path)

                if self.steps_since_checkpoint >= checkpoint_every:
                    self._persist_state()

            self._maybe_daily_report()
            self._update_health(last_bar_ts=last_bar_ts, checkpoint_path=self.restart_path)

            if self.steps_since_checkpoint >= checkpoint_every:
                self._persist_state()

            if self.args.max_loops > 0 and loops >= int(self.args.max_loops):
                break

            if processed == 0:
                time.sleep(float(self.args.poll_seconds))

        self._persist_state()
        if self.ws_hint is not None:
            self.ws_hint.stop()
        if self.health_http_srv is not None:
            self.health_http_srv.shutdown()


def main() -> None:
    args = parse_args()
    # Fly deploys can probe ports very quickly. A lightweight wrapper module
    # (`amcs.cli.fly_entrypoint`) may start the health server earlier to avoid
    # deploy-time warnings. Keep this default-on for non-Fly runs.
    if not _to_bool(str(os.environ.get("AMCS_DISABLE_PAPER_LIVE_BOOT_HEALTH", "false"))):
        threading.Thread(target=start_health_server, daemon=True).start()
    daemon = PaperLiveDaemon(args)
    daemon.run()


if __name__ == "__main__":
    main()
