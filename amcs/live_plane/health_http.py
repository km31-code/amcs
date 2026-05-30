"""Minimal HTTP health endpoint for Fly.io.

Uses only the Python standard library.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import metadata
from pathlib import Path
from typing import Any


_DEFAULT_META_PATHS = (
    Path("/data/state/daemon_meta.json"),
    Path("./state/daemon_meta.json"),
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_version() -> str:
    env_version = str(os.environ.get("AMCS_VERSION", "")).strip()
    if env_version:
        return env_version
    try:
        return str(metadata.version("amcs"))
    except Exception:
        return "unknown"


def _candidate_meta_paths() -> list[Path]:
    paths: list[Path] = list(_DEFAULT_META_PATHS)
    for key in ("AMCS_STATE_DIR", "STATE_DIR"):
        raw = str(os.environ.get(key, "")).strip()
        if raw:
            paths.insert(0, Path(raw) / "daemon_meta.json")
    # Deduplicate preserving order
    out: list[Path] = []
    seen: set[str] = set()
    for p in paths:
        sp = str(p)
        if sp in seen:
            continue
        seen.add(sp)
        out.append(p)
    return out


def _read_daemon_meta() -> dict[str, Any]:
    for path in _candidate_meta_paths():
        try:
            if not path.exists():
                continue
            raw = path.read_text(encoding="utf-8")
            payload = json.loads(raw)
            if isinstance(payload, dict):
                return payload
        except Exception:
            continue
    return {}


class _HealthHandler(BaseHTTPRequestHandler):
    server_version = "amcs-health"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_GET(self) -> None:  # noqa: N802
        path = str(self.path or "").split("?", 1)[0]
        if path not in {"/", "/healthz"}:
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"status": "not_found"}).encode("utf-8"))
            return

        meta = _read_daemon_meta()
        payload = {
            "status": "ok",
            "utc_now": _utc_now_iso(),
            "last_successful_bar_ts": str(meta.get("last_successful_bar_ts", "")),
            "active_provider": str(
                meta.get(
                    "active_provider",
                    meta.get("active_provider_name", ""),
                )
                or ""
            ),
            "version": _resolve_version(),
        }

        body = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def start_health_server() -> None:
    """Start the health server and block forever.

    Binds to 0.0.0.0 and uses Fly's PORT env var (default 8080).
    """

    host = "0.0.0.0"
    port = int(str(os.environ.get("PORT", "8080")).strip() or "8080")
    srv = ThreadingHTTPServer((host, port), _HealthHandler)
    srv.serve_forever(poll_interval=0.5)
