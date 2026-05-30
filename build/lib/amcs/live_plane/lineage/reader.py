"""Lineage reader utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator


def iter_lineage(path: str | Path) -> Iterator[dict]:
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            yield json.loads(line)


def read_all(path: str | Path) -> list[dict]:
    return list(iter_lineage(path))
