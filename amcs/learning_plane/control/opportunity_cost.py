"""Opportunity-cost imagination for calm regimes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from amcs.common.types import FutureTrajectory


@dataclass
class OpportunityCostConfig:
    min_reversibility: float = 0.65


def opportunity_cost_score(
    flat_futures: list[FutureTrajectory],
    exposed_futures: list[FutureTrajectory],
    cfg: OpportunityCostConfig,
    *,
    flat_exposure: float = 0.0,
    exposed_exposure: float = 0.1,
) -> float:
    if not flat_futures or not exposed_futures:
        return 0.0

    flat_growth = np.array([float(sum(f.returns_path)) * float(flat_exposure) for f in flat_futures], dtype=float)
    exp_growth = np.array([float(sum(f.returns_path)) * float(exposed_exposure) for f in exposed_futures], dtype=float)
    flat_dd = np.array([float(f.terminal_drawdown) for f in flat_futures], dtype=float)
    exp_dd = np.array([float(f.terminal_drawdown) for f in exposed_futures], dtype=float)
    exp_rev = float(np.mean([float(f.reversibility_score) for f in exposed_futures]))

    if exp_rev < cfg.min_reversibility:
        return 0.0

    mean_gap = float(np.mean(exp_growth) - np.mean(flat_growth))
    uncertainty_penalty = float(np.std(exp_growth) + np.std(flat_growth))
    drawdown_penalty = float(max(0.0, np.mean(exp_dd) - np.mean(flat_dd)))

    return float(np.clip(mean_gap - 0.20 * uncertainty_penalty - 0.50 * drawdown_penalty, -1.0, 1.0))
