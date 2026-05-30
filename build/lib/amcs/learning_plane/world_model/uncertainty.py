"""Uncertainty decomposition helpers for world-model rollouts."""

from __future__ import annotations

import numpy as np

from amcs.common.types import FutureTrajectory


def split_epistemic_aleatoric(futures: list[FutureTrajectory]) -> tuple[float, float]:
    """Estimate epistemic vs aleatoric components from sampled futures.

    Epistemic: disagreement across trajectory-level outcomes.
    Aleatoric: within-trajectory realized path variability.
    """

    if not futures:
        return 0.0, 0.0

    terminal = np.array([float(sum(f.returns_path)) for f in futures], dtype=float)
    epistemic = float(np.var(terminal))

    within_vars = []
    for fut in futures:
        if fut.returns_path:
            within_vars.append(float(np.var(np.asarray(fut.returns_path, dtype=float))))
    aleatoric = float(np.mean(within_vars)) if within_vars else 0.0

    scale = max(epistemic + aleatoric, 1e-12)
    # Keep scores roughly in [0,1] for stable allocator weighting.
    epi_norm = float(np.clip(epistemic / scale, 0.0, 1.0))
    alea_norm = float(np.clip(aleatoric / scale, 0.0, 1.0))
    return epi_norm, alea_norm
