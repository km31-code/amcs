"""Offline training for action-conditioned world model."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from amcs.common.utils import ensure_dir, set_global_seed
from amcs.learning_plane.world_model.acwm import ActionConditionedWorldModel


def gaussian_nll(target: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    inv_var = torch.exp(-2.0 * log_std)
    return torch.mean(0.5 * ((target - mean) ** 2) * inv_var + log_std)


def train_world_model(
    latent: np.ndarray,
    action: np.ndarray,
    target: np.ndarray,
    output_dir: str | Path,
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
) -> Path:
    set_global_seed(seed)
    ds = TensorDataset(
        torch.tensor(latent, dtype=torch.float32),
        torch.tensor(action, dtype=torch.float32),
        torch.tensor(target, dtype=torch.float32),
    )
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model = ActionConditionedWorldModel(latent_dim=latent.shape[1], action_dim=action.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        for z, a, y in loader:
            mean, log_std = model(z, a)
            loss = gaussian_nll(y, mean, log_std)
            opt.zero_grad()
            loss.backward()
            opt.step()

    out_dir = ensure_dir(output_dir)
    ckpt_path = out_dir / "world_model_v0.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "latent_dim": latent.shape[1],
            "action_dim": action.shape[1],
        },
        ckpt_path,
    )
    return ckpt_path
