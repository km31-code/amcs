"""CLI: train perception encoder offline."""

from __future__ import annotations

import argparse
from pathlib import Path

from amcs.config.load import load_config
from amcs.common.logging import get_logger
from amcs.learning_plane.evaluation.harness import _derive_features, _load_market_df
from amcs.learning_plane.perception.training import train_perception_model


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AMCS perception model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="artifacts/models/perception")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, require_recovery=True).cfg
    df = _derive_features(_load_market_df(cfg), cfg)

    path = train_perception_model(
        df=df,
        output_dir=Path(args.output),
        latent_dim=int(cfg.candidate.get("latent_dim", 16)),
        window=int(cfg.candidate.get("encoder_window", 64)),
        epochs=int(cfg.models["perception"]["epochs"]),
        batch_size=int(cfg.models["perception"]["batch_size"]),
        lr=float(cfg.models["perception"]["lr"]),
        dropout=float(cfg.models["perception"].get("dropout", 0.1)),
        seed=cfg.run.seed,
    )
    LOGGER.info("Perception checkpoint: %s", path)


if __name__ == "__main__":
    main()
