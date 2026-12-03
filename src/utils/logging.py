"""Logging helpers for IntelliML."""

import logging
from typing import Optional


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """Return a configured stdlib logger.

    Loggers log at INFO level with a simple ``LEVEL: name: message``
    format. Calling this repeatedly for the same name does not add
    duplicate handlers.
    """
    logger = logging.getLogger(name if name else "intelliml")
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(levelname)s: %(name)s: %(message)s")
        )
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger
