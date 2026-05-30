"""Append-only lineage writer."""

from __future__ import annotations

import json
from pathlib import Path

from amcs.common.types import LineageRecord


class LineageWriter:
    """Writes lineage records as append-only JSONL."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")

    def write(self, record: LineageRecord) -> None:
        self._fh.write(json.dumps(record.model_dump(mode="json"), ensure_ascii=True) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> "LineageWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
