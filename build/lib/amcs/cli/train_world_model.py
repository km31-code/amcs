"""CLI: train action-conditioned world model offline."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from amcs.config.load import load_config
from amcs.common.logging import get_logger
from amcs.learning_plane.evaluation.harness import _derive_features, _load_market_df
from amcs.learning_plane.world_model.training import train_world_model


LOGGER = get_logger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train AMCS world model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="artifacts/models/world_model")
    return parser.parse_args()


def _latent_from_features(df, latent_dim: int) -> np.ndarray:
    cols = [
        "returns_1",
        "returns_3",
        "returns_12",
        "realized_vol",
        "vol_of_vol",
        "liquidity_proxy",
        "trend_proxy",
        "funding_rate",
        "bid_ask_spread",
    ]
    x = df[cols].to_numpy(dtype=np.float32)
    if x.shape[1] < latent_dim:
        x = np.pad(x, ((0, 0), (0, latent_dim - x.shape[1])), mode="constant")
    else:
        x = x[:, :latent_dim]
    return x


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config, require_recovery=True).cfg
    df = _derive_features(_load_market_df(cfg), cfg)
    df = df.dropna(subset=["return_next"]).reset_index(drop=True)

    latent_dim = int(cfg.candidate.get("latent_dim", 16))
    latent = _latent_from_features(df, latent_dim=latent_dim)

    action = np.stack(
        [
            np.tanh(df["trend_proxy"].to_numpy(dtype=np.float32) * 4.0),
            np.clip(np.abs(df["trend_proxy"].to_numpy(dtype=np.float32)), 0.0, 1.0),
            np.clip(df["liquidity_proxy"].to_numpy(dtype=np.float32), 0.0, 1.0),
        ],
        axis=1,
    )

    target = np.stack(
        [
            df["return_next"].to_numpy(dtype=np.float32),
            df["realized_vol"].to_numpy(dtype=np.float32),
            (df["bid_ask_spread"].to_numpy(dtype=np.float32) * (1.0 + action[:, 1])).astype(np.float32),
        ],
        axis=1,
    )

    path = train_world_model(
        latent=latent,
        action=action,
        target=target,
        output_dir=Path(args.output),
        epochs=int(cfg.models["world_model"]["epochs"]),
        batch_size=int(cfg.models["world_model"]["batch_size"]),
        lr=float(cfg.models["world_model"]["lr"]),
        seed=cfg.run.seed,
    )
    LOGGER.info("World-model checkpoint: %s", path)


if __name__ == "__main__":
    main()
