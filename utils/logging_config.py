"""Logging configuration for A21 DataGuard.

Note: Logs are intentionally restricted to operational metadata (counts, timings,
run IDs, model status) and must never emit raw user record text or PII.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path


def get_logger(name: str = "a21_dataguard") -> logging.Logger:
    """Return a configured logger instance."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    level_name = os.getenv("A21_LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    logger.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    log_dir = Path(__file__).resolve().parent.parent / "logs"
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "a21_dataguard.log", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:
        # Fallback cleanly to console-only logging if log directory is read-only
        pass

    logger.propagate = False
    return logger
