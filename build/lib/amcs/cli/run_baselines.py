"""CLI: run baselines with the same sequential replay harness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from amcs.config.load import load_config
from amcs.common.logging import get_logger
from amcs.common.time import now_utc
from amcs.common.utils import ensure_dir, set_global_seed
from amcs.learning_plane.evaluation.baselines import build_baseline_agents
from amcs.learning_plane.evaluation.harness import _derive_features, _load_market_df, _warmup_index, run_agent
from amcs.learning_plane.evaluation.metrics import detect_stress_events


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AMCS baselines only")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, require_recovery=True).cfg
    set_global_seed(cfg.run.seed)

    ts = now_utc().strftime("%Y%m%d_%H%M%S")
    run_id = f"baselines_{ts}"
    run_dir = ensure_dir(Path(cfg.run.output_dir) / run_id)

    df = _derive_features(_load_market_df(cfg), cfg)
    warmup = _warmup_index(cfg)
    eval_df = df.iloc[warmup : len(df) - 1].reset_index(drop=True)
    events = detect_stress_events(
        eval_df,
        vol_percentile=cfg.evaluation.stress_vol_percentile,
        ret_percentile=cfg.evaluation.stress_return_percentile,
        drawdown_threshold=cfg.evaluation.stress_drawdown_threshold,
    )

    agents = build_baseline_agents(cfg.baselines)
    results = {}
    for name, agent in agents.items():
        out = run_agent(
            agent=agent,
            df=df,
            cfg=cfg,
            out_dir=run_dir,
            config_hash="baseline_only",
            events=events,
            scenario_name="base",
        )
        results[name] = out.metrics

    payload = {
        "run_id": run_id,
        "stress_event_count": len(events),
        "metrics": results,
        "avg_max_drawdown": float(np.mean([m["max_drawdown"] for m in results.values()])),
    }
    (run_dir / "baseline_report.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    LOGGER.info("Baselines complete: %s", run_id)


if __name__ == "__main__":
    main()
