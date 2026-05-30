"""CLI: run v4 ablation matrix."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from amcs.config.load import load_config
from amcs.common.logging import get_logger
from amcs.common.utils import ensure_dir, set_global_seed, to_jsonable
from amcs.learning_plane.evaluation.ablations import run_ablation_matrix, select_eval_windows


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run v4 ablation matrix")
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", default="artifacts/v4_eval/ablations")
    p.add_argument("--top-n", type=int, default=3)
    p.add_argument("--self-repair-package", default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, require_recovery=True).cfg
    set_global_seed(cfg.run.seed)

    out_dir = ensure_dir(Path(args.output_dir))
    _, windows = select_eval_windows(cfg, top_n=args.top_n)

    result = run_ablation_matrix(
        cfg=cfg,
        out_dir=out_dir,
        windows=windows,
        self_repair_package_path=args.self_repair_package or None,
    )

    payload = {
        "output_dir": str(out_dir),
        "windows": [w.__dict__ for w in windows],
        "result": result,
    }
    out = out_dir / "ablation_summary.json"
    out.write_text(json.dumps(to_jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")

    LOGGER.info("Ablation matrix complete: %s", out)


if __name__ == "__main__":
    main()
