"""Structural multi-head action-conditioned world model."""

from __future__ import annotations

import torch
from torch import nn


class MultiHeadActionConditionedWorldModel(nn.Module):
    """Predicts next latent and structural heads conditioned on action."""

    def __init__(
        self,
        latent_dim: int,
        action_dim: int = 3,
        hidden_dim: int = 96,
        failure_mode_classes: int = 5,
    ) -> None:
        super().__init__()
        self.latent_dim = latent_dim
        self.action_dim = action_dim

        self.backbone = nn.Sequential(
            nn.Linear(latent_dim + action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.next_latent = nn.Linear(hidden_dim, latent_dim)

        self.return_head_mean = nn.Linear(hidden_dim, 1)
        self.return_head_log_std = nn.Linear(hidden_dim, 1)

        self.vol_head_mean = nn.Linear(hidden_dim, 1)
        self.vol_head_log_std = nn.Linear(hidden_dim, 1)

        self.liquidity_head_mean = nn.Linear(hidden_dim, 1)
        self.liquidity_head_log_std = nn.Linear(hidden_dim, 1)

        self.failure_mode_head = nn.Linear(hidden_dim, failure_mode_classes)
        self.irreversibility_head = nn.Linear(hidden_dim, 1)

    def forward(self, latent: torch.Tensor, action: torch.Tensor) -> dict[str, torch.Tensor]:
        x = torch.cat([latent, action], dim=-1)
        h = self.backbone(x)

        return {
            "next_latent": self.next_latent(h),
            "return_mean": self.return_head_mean(h),
            "return_log_std": torch.clamp(self.return_head_log_std(h), -5.0, 2.0),
            "vol_mean": self.vol_head_mean(h),
            "vol_log_std": torch.clamp(self.vol_head_log_std(h), -5.0, 2.0),
            "liquidity_mean": self.liquidity_head_mean(h),
            "liquidity_log_std": torch.clamp(self.liquidity_head_log_std(h), -5.0, 2.0),
            "failure_mode_logits": self.failure_mode_head(h),
            "irreversibility_logit": self.irreversibility_head(h),
        }


def gaussian_nll(target: torch.Tensor, mean: torch.Tensor, log_std: torch.Tensor) -> torch.Tensor:
    inv_var = torch.exp(-2.0 * log_std)
    return torch.mean(0.5 * ((target - mean) ** 2) * inv_var + log_std)


def structural_loss(
    outputs: dict[str, torch.Tensor],
    target_next_latent: torch.Tensor,
    target_return: torch.Tensor,
    target_vol: torch.Tensor,
    target_liquidity: torch.Tensor,
    target_failure_mode: torch.Tensor,
    target_irreversibility: torch.Tensor,
    lambda_latent: float = 0.2,
    lambda_failure: float = 0.5,
    lambda_irreversibility: float = 0.5,
) -> torch.Tensor:
    mse = nn.MSELoss()
    ce = nn.CrossEntropyLoss()
    bce = nn.BCEWithLogitsLoss()

    loss_dyn = (
        gaussian_nll(target_return, outputs["return_mean"], outputs["return_log_std"])
        + gaussian_nll(target_vol, outputs["vol_mean"], outputs["vol_log_std"])
        + gaussian_nll(target_liquidity, outputs["liquidity_mean"], outputs["liquidity_log_std"])
    )
    loss_latent = mse(outputs["next_latent"], target_next_latent)
    loss_failure = ce(outputs["failure_mode_logits"], target_failure_mode.long())
    loss_irreversibility = bce(outputs["irreversibility_logit"], target_irreversibility)

    return loss_dyn + lambda_latent * loss_latent + lambda_failure * loss_failure + lambda_irreversibility * loss_irreversibility
