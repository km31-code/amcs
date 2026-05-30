"""Perception encoder models."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn


class GRUPerceptionEncoder(nn.Module):
    """Temporal encoder mapping recent windows to latent state and proxy predictions."""

    def __init__(self, input_dim: int, latent_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=latent_dim,
            num_layers=1,
            batch_first=True,
            dropout=0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Linear(latent_dim, 3),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out, _ = self.gru(x)
        z = out[:, -1, :]
        z = self.dropout(z)
        pred = self.head(z)
        return z, pred


class PerceptionRuntime:
    """Loads trained perception artifact for latent inference."""

    def __init__(self, checkpoint_path: str | Path) -> None:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        self.feature_cols: list[str] = ckpt["feature_cols"]
        self.window: int = ckpt["window"]
        self.mean = np.array(ckpt["mean"], dtype=np.float32)
        self.std = np.array(ckpt["std"], dtype=np.float32)

        self.model = GRUPerceptionEncoder(
            input_dim=len(self.feature_cols),
            latent_dim=int(ckpt["latent_dim"]),
            dropout=float(ckpt.get("dropout", 0.1)),
        )
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()

    def encode(self, window_df) -> tuple[np.ndarray, np.ndarray]:
        arr = window_df[self.feature_cols].to_numpy(dtype=np.float32)
        arr = (arr - self.mean) / np.clip(self.std, 1e-6, None)
        x = torch.tensor(arr[None, :, :], dtype=torch.float32)
        with torch.no_grad():
            z, pred = self.model(x)
        return z.numpy().reshape(-1), pred.numpy().reshape(-1)
