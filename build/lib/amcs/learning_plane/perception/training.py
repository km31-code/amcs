"""Offline training for perception encoder."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from amcs.common.utils import ensure_dir, set_global_seed
from amcs.learning_plane.perception.encoder import GRUPerceptionEncoder


DEFAULT_FEATURE_COLS = [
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


def _make_windows(
    df: pd.DataFrame,
    feature_cols: list[str],
    window: int,
) -> tuple[np.ndarray, np.ndarray]:
    x_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []

    values = df[feature_cols].to_numpy(dtype=np.float32)
    targets = df[["return_next", "realized_vol", "liquidity_proxy"]].to_numpy(dtype=np.float32)

    for i in range(window - 1, len(df) - 1):
        x_list.append(values[i - window + 1 : i + 1])
        y_list.append(targets[i + 1])

    if not x_list:
        raise ValueError("Not enough data for perception windowing")

    return np.stack(x_list), np.stack(y_list)


def train_perception_model(
    df: pd.DataFrame,
    output_dir: str | Path,
    latent_dim: int,
    window: int,
    epochs: int,
    batch_size: int,
    lr: float,
    dropout: float,
    seed: int,
) -> Path:
    set_global_seed(seed)
    feature_cols = [c for c in DEFAULT_FEATURE_COLS if c in df.columns]
    if len(feature_cols) < 4:
        raise ValueError("Insufficient feature columns for perception training")

    train_df = df.dropna(subset=feature_cols + ["return_next", "realized_vol", "liquidity_proxy"]).reset_index(drop=True)
    arr = train_df[feature_cols].to_numpy(dtype=np.float32)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0) + 1e-6
    train_df = train_df.copy()
    train_df.loc[:, feature_cols] = (arr - mean) / std

    x, y = _make_windows(train_df, feature_cols, window)
    ds = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = GRUPerceptionEncoder(input_dim=len(feature_cols), latent_dim=latent_dim, dropout=dropout)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    for _ in range(epochs):
        for xb, yb in loader:
            _, pred = model(xb)
            loss = loss_fn(pred, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()

    out_dir = ensure_dir(output_dir)
    ckpt_path = out_dir / "perception_v0.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "feature_cols": feature_cols,
            "window": window,
            "mean": mean.tolist(),
            "std": std.tolist(),
            "latent_dim": latent_dim,
            "dropout": dropout,
        },
        ckpt_path,
    )
    return ckpt_path
