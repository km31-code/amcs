"""Numerical helpers with causal rolling computations."""

from __future__ import annotations

import numpy as np
import pandas as pd


EPS = 1e-12


def safe_clip(x: float, low: float, high: float) -> float:
    return float(np.clip(x, low, high))


def rolling_std(values: pd.Series, window: int) -> pd.Series:
    return values.rolling(window=window, min_periods=1).std(ddof=0).fillna(0.0)


def rolling_mean(values: pd.Series, window: int) -> pd.Series:
    return values.rolling(window=window, min_periods=1).mean().fillna(0.0)


def pct_drawdown(equity: pd.Series) -> pd.Series:
    peak = equity.cummax()
    return ((peak - equity) / peak.clip(lower=EPS)).fillna(0.0)


def zscore(series: pd.Series, window: int) -> pd.Series:
    mu = rolling_mean(series, window)
    sigma = rolling_std(series, window)
    return ((series - mu) / sigma.replace(0.0, np.nan)).fillna(0.0)
