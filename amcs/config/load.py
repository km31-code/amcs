"""Shared config loading with schema validation and loud recovery checks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from amcs.common.config import AMCSConfig
from amcs.common.utils import load_yaml


MISSING_RECOVERY_MSG = (
    "Missing recovery config section. Add recovery:{enabled:true,...} to config YAML."
)


@dataclass
class LoadedConfig:
    path: Path
    raw: dict[str, Any]
    cfg: AMCSConfig
    snapshot: dict[str, Any]


def _required_sections() -> tuple[str, ...]:
    return (
        "run",
        "data",
        "features",
        "constitution",
        "baselines",
        "candidate",
        "immune",
        "recovery",
        "evaluation",
        "models",
        "adversarial",
    )


def load_config(path: str | Path, *, require_recovery: bool = True) -> LoadedConfig:
    p = Path(path)
    raw = load_yaml(p)
    if not isinstance(raw, dict):
        raise ValueError(f"Config at {p} must be a mapping.")

    missing = [k for k in _required_sections() if k not in raw]
    if require_recovery and "recovery" in missing:
        raise ValueError(MISSING_RECOVERY_MSG)
    if missing:
        raise ValueError(f"Config missing required sections: {', '.join(missing)}")

    cfg = AMCSConfig(**raw)
    if require_recovery and cfg.recovery.enabled:
        if float(cfg.recovery.target_exposure_cap) <= 0.0:
            raise ValueError(
                "Recovery enabled but target_exposure_cap <= 0. Set recovery.target_exposure_cap > 0."
            )
        if float(cfg.recovery.ramp_rate) <= 0.0:
            raise ValueError(
                "Recovery enabled but ramp_rate <= 0. Set recovery.ramp_rate > 0."
            )

    # Snapshot with defaults materialized for known schema while preserving extra sections.
    snapshot = dict(raw)
    snapshot.update(cfg.model_dump(mode="python"))
    return LoadedConfig(path=p, raw=raw, cfg=cfg, snapshot=snapshot)

