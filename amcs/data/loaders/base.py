"""Base loader interfaces."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class BaseMarketLoader(ABC):
    """Loads replay-ready causal dataframe."""

    @abstractmethod
    def load(self) -> pd.DataFrame:
        raise NotImplementedError
