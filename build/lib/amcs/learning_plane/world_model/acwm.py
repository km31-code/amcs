"""Action-conditioned world model."""

from __future__ import annotations

import torch
from torch import nn


class ActionConditionedWorldModel(nn.Module):
    """Predicts distributional next-step outcomes conditioned on latent and action."""

    def __init__(self, latent_dim: int, action_dim: int = 3, hidden_dim: int = 64) -> None:
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, 3)
        self.log_std_head = nn.Linear(hidden_dim, 3)

    def forward(self, latent: torch.Tensor, action: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat([latent, action], dim=-1)
        h = self.backbone(x)
        mean = self.mean_head(h)
        log_std = torch.clamp(self.log_std_head(h), -5.0, 2.0)
        return mean, log_std
