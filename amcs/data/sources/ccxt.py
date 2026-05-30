"""Optional CCXT source placeholder.

Network access is intentionally not required for verification-first runs.
"""

from __future__ import annotations


class CCXTPublicSource:
    """Placeholder public data source."""

    def fetch(self, *args: object, **kwargs: object) -> None:
        raise NotImplementedError(
            "CCXT fetch not enabled in this offline scaffold. Use file-based data sources."
        )
