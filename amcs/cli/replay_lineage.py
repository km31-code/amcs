"""CLI: deterministic replay of lineage logs."""

from __future__ import annotations

import argparse
from pathlib import Path

from amcs.common.logging import get_logger
from amcs.live_plane.lineage.replay import replay_equity_curve


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Replay AMCS lineage log")
    parser.add_argument("--log", required=True, help="Path to lineage JSONL")
    parser.add_argument("--out", default=None, help="Optional CSV output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    curve = replay_equity_curve(args.log)
    out = args.out or str(Path(args.log).with_name("replayed_equity.csv"))
    curve.to_csv(out, index=False)
    LOGGER.info("Replayed %d rows", len(curve))
    LOGGER.info("Output: %s", out)


if __name__ == "__main__":
    main()
