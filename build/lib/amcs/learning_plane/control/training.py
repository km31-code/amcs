"""Controller training scaffold."""

from __future__ import annotations

from pathlib import Path

import json


def train_controller_stub(output_path: str | Path) -> dict:
    """Writes a placeholder controller artifact for v0 scaffold."""

    payload = {
        "status": "placeholder",
        "note": "Controller is rule-based in v0; RL training planned in roadmap.",
    }
    p = Path(output_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
