"""CLI: train controller scaffold (placeholder in v0)."""

from __future__ import annotations

import argparse

from amcs.common.logging import get_logger
from amcs.learning_plane.control.training import train_controller_stub


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AMCS controller scaffold")
    parser.add_argument("--output", default="artifacts/models/controller/controller_v0.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifact = train_controller_stub(args.output)
    LOGGER.info("Controller artifact saved: %s", args.output)
    LOGGER.info("Details: %s", artifact)


if __name__ == "__main__":
    main()
