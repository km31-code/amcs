"""Simple hash-addressed model registry manifests."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

from amcs.common.utils import ensure_dir


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: str | Path) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(8192)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def json_sha256(payload: dict[str, Any]) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


class ModelRegistry:
    """Writes immutable manifests with component hashes."""

    def __init__(self, root: str | Path = "amcs/model_registry/manifests") -> None:
        self.root = ensure_dir(Path(root))

    def register(
        self,
        package_name: str,
        metadata: dict[str, Any],
        components: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        payload = {
            "package_name": package_name,
            "created_at": _now_iso(),
            "metadata": metadata,
            "components": components,
        }
        digest = json_sha256(payload)
        payload["package_hash"] = digest

        short = digest[:12]
        out_path = self.root / f"{package_name}_{short}.json"
        out_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

        return {
            "package_hash": digest,
            "manifest_path": str(out_path),
            "manifest": payload,
        }

    def latest(self, package_name: str) -> dict[str, Any] | None:
        matches = sorted(self.root.glob(f"{package_name}_*.json"))
        if not matches:
            return None
        p = matches[-1]
        return json.loads(p.read_text(encoding="utf-8"))
