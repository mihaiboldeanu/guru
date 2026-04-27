"""Unified logging configuration for Guru.

Usage:
    from guru.core.logging import get_logger

    logger = get_logger(__name__)
    logger.debug("something happened", extra={"key": value})
    logger.error("oops", exc_info=e)

Configure via environment:
    GURU_LOG_LEVEL   — log level (default: WARNING)
    GURU_LOG_FORMAT  — "simple" or "structured" (default: simple)
"""

import logging
import os
import sys
from typing import Optional


_LOG_CONFIGURED = False


def _default_level() -> str:
    return os.environ.get("GURU_LOG_LEVEL", "WARNING").upper()


def _default_format() -> str:
    return os.environ.get("GURU_LOG_FORMAT", "simple").lower()


def _simple_format() -> logging.Formatter:
    return logging.Formatter(
        fmt="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _structured_format() -> logging.Formatter:
    class _JsonFormatter(logging.Formatter):
        def format(self, record: logging.LogRecord) -> str:
            import json
            entry = {
                "ts": self.formatTime(record),
                "lvl": record.levelname,
                "mod": record.name,
                "msg": record.getMessage(),
            }
            if hasattr(record, "extra_data"):
                entry["data"] = record.extra_data
            if record.exc_info and record.exc_info[0]:
                entry["err"] = self.formatException(record.exc_info)
            return json.dumps(entry)

    return _JsonFormatter()


def configure(level: Optional[str] = None, fmt: Optional[str] = None) -> None:
    """Configure root logger once.

    Call early in the app lifecycle. Safe to call multiple times —
    only configures on first call.

    Args:
        level: Log level override (default: GURU_LOG_LEVEL or WARNING)
        fmt: Format override — "simple" or "structured"
    """
    global _LOG_CONFIGURED
    if _LOG_CONFIGURED:
        return

    root = logging.getLogger()
    root.setLevel(level or _default_level())

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        _structured_format() if (fmt or _default_format()) == "structured"
        else _simple_format()
    )
    root.addHandler(handler)

    _LOG_CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    """Get a named logger, auto-configuring on first call.

    Args:
        name: Typically __name__ from the calling module.

    Returns:
        Configured logging.Logger instance.
    """
    configure()
    return logging.getLogger(name)
