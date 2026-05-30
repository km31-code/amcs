"""Logging setup for AMCS CLI and modules."""

from __future__ import annotations

import logging


_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(level=logging.INFO, format=_FORMAT)
    return logging.getLogger(name)
