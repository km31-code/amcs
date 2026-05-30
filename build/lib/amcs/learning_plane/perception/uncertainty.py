"""Uncertainty estimation utilities."""

from __future__ import annotations

import numpy as np
import torch


def distance_uncertainty(latent: np.ndarray, reference_mean: np.ndarray) -> float:
    if latent.shape != reference_mean.shape:
        dim = min(latent.shape[0], reference_mean.shape[0])
        latent = latent[:dim]
        reference_mean = reference_mean[:dim]
    dist = np.linalg.norm(latent - reference_mean) / np.sqrt(max(1, latent.shape[0]))
    return float(np.clip(dist / 4.0, 0.0, 1.0))


def mc_dropout_uncertainty(model: torch.nn.Module, x: torch.Tensor, passes: int = 8) -> float:
    model.train()
    preds = []
    for _ in range(passes):
        _, pred = model(x)
        preds.append(pred.detach().cpu().numpy())
    model.eval()
    arr = np.array(preds)
    var = arr.var(axis=0).mean()
    return float(np.clip(np.sqrt(var), 0.0, 1.0))
