"""
Centralized logging configuration for AI Research Assistant.
Sets up console, application, and error file handlers.
"""

import logging
import os
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logger(name: str = "ai_research_assistant") -> logging.Logger:
    """
    Configure and return the application logger.

    Args:
        name: Logger name (default: ai_research_assistant)

    Returns:
        Configured logging.Logger instance
    """
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)

    # Prevent duplicate handlers on re-import
    if logger.handlers:
        return logger

    log_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(funcName)s:%(lineno)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    simple_fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(message)s",
        datefmt="%H:%M:%S",
    )

    # ── Console handler (INFO+) ──────────────────────────────────────────────
    console_h = logging.StreamHandler()
    console_h.setLevel(logging.INFO)
    console_h.setFormatter(simple_fmt)

    # ── Rotating app log (DEBUG+) ────────────────────────────────────────────
    app_log_path = logs_dir / f"app_{datetime.now().strftime('%Y%m%d')}.log"
    file_h = RotatingFileHandler(
        app_log_path, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    file_h.setLevel(logging.DEBUG)
    file_h.setFormatter(log_fmt)

    # ── Rotating error log (ERROR+) ──────────────────────────────────────────
    error_log_path = logs_dir / f"error_{datetime.now().strftime('%Y%m%d')}.log"
    error_h = RotatingFileHandler(
        error_log_path, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    error_h.setLevel(logging.ERROR)
    error_h.setFormatter(log_fmt)

    logger.addHandler(console_h)
    logger.addHandler(file_h)
    logger.addHandler(error_h)

    logger.info("Logger initialised → logs saved to %s/", logs_dir)
    return logger
