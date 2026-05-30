"""Bounded intrinsic learning-value scoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amcs.common.types import FutureTrajectory


@dataclass
class LearningValueConfig:
    beta: float = 0.15
    min_reversibility: float = 0.55


def learning_value_score(
    futures: list[FutureTrajectory],
    epistemic_uncertainty: float,
    aleatoric_uncertainty: float,
    cfg: LearningValueConfig,
) -> float:
    """Approximate information value from action-conditioned futures.

    High value means the action is likely to reduce model uncertainty while
    remaining reversible.
    """

    if not futures:
        return 0.0

    rev = float(np.mean([float(f.reversibility_score) for f in futures]))
    if rev < cfg.min_reversibility:
        return 0.0

    # Prefer epistemic over aleatoric reduction opportunities.
    uncertainty_ratio = float(epistemic_uncertainty / max(epistemic_uncertainty + aleatoric_uncertainty, 1e-12))

    terminal = np.array([float(sum(f.returns_path)) for f in futures], dtype=float)
    entropy_proxy = float(np.log1p(np.var(terminal)))

    score = uncertainty_ratio * entropy_proxy * rev
    return float(np.clip(score, 0.0, 1.0))
