"""CLI: run full AMCS verification evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from amcs.config.load import load_config
from amcs.common.logging import get_logger
from amcs.common.time import now_utc
from amcs.common.utils import ensure_dir, set_global_seed
from amcs.learning_plane.evaluation.harness import run_verification


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AMCS verification harness")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    loaded = load_config(args.config, require_recovery=True)
    cfg = loaded.cfg
    set_global_seed(cfg.run.seed)

    ts = now_utc().strftime("%Y%m%d_%H%M%S")
    run_id = f"{cfg.run.run_name_prefix}_{ts}"
    run_dir = ensure_dir(Path(cfg.run.output_dir) / run_id)
    (run_dir / "config_snapshot.json").write_text(
        json.dumps(loaded.snapshot, indent=2), encoding="utf-8"
    )

    result = run_verification(cfg=cfg, run_dir=run_dir)
    LOGGER.info("Run complete: %s", result["run_id"])
    LOGGER.info("JSON report: %s", result["json_report"])
    LOGGER.info("Markdown report: %s", result["markdown_report"])
    LOGGER.info("Pass: %s", result["pass_fail"]["pass"])


if __name__ == "__main__":
    main()
