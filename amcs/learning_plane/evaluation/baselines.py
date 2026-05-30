"""Baseline factory for evaluation harness."""

from __future__ import annotations

from amcs.baselines.drawdown_rule import DrawdownRuleAgent
from amcs.baselines.trend_confirm import TrendConfirmAgent
from amcs.baselines.vol_target import VolTargetAgent


def build_baseline_agents(cfg: dict) -> dict[str, object]:
    return {
        "baseline_vol_target": VolTargetAgent(**cfg["vol_target"]),
        "baseline_drawdown_rule": DrawdownRuleAgent(**cfg["drawdown_rule"]),
        "baseline_trend_confirm": TrendConfirmAgent(**cfg["trend_confirm"]),
    }
