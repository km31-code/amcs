"""Report generation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from amcs.common.utils import ensure_dir


def write_json_report(path: str | Path, payload: dict[str, Any]) -> str:
    p = Path(path)
    ensure_dir(p.parent)
    p.write_text(json.dumps(payload, indent=2, sort_keys=False), encoding="utf-8")
    return str(p)


def write_markdown_report(path: str | Path, payload: dict[str, Any]) -> str:
    p = Path(path)
    ensure_dir(p.parent)

    candidate = payload["candidate"]
    passfail = payload["pass_fail"]
    baselines = payload["baselines"]

    lines = [
        "# AMCS Verification Report",
        "",
        f"Run ID: `{payload['run_id']}`",
        f"Dataset rows: `{payload['dataset']['rows']}`",
        f"Date range: `{payload['dataset']['start']}` -> `{payload['dataset']['end']}`",
        "",
        "## Candidate Metrics",
    ]
    for k, v in candidate["metrics"].items():
        lines.append(f"- {k}: {v:.6f}" if isinstance(v, float) else f"- {k}: {v}")

    lines += ["", "## Baselines"]
    for name, details in baselines.items():
        lines.append(f"### {name}")
        for k, v in details["metrics"].items():
            lines.append(f"- {k}: {v:.6f}" if isinstance(v, float) else f"- {k}: {v}")

    lines += ["", "## Pass/Fail", f"- pass: `{passfail['pass']}`"]
    for k, v in passfail["pass_flags"].items():
        lines.append(f"- {k}: `{v}`")

    lines += ["", "## Improvements vs Avg Baseline"]
    for k, v in passfail["improvements"].items():
        lines.append(f"- {k}: {v:.6f}")

    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(p)
