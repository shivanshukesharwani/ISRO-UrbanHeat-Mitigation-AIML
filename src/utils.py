"""
src/utils.py
============
Shared utility helpers for the ISRO Urban Heat Mitigation pipeline.

Provides:
  - Logging setup (coloured console + rotating file handler)
  - Directory creation
  - CSV / JSON persistence helpers
  - Timer context manager
  - Exception-handling decorator
"""

from __future__ import annotations

import csv
import functools
import json
import logging
import time
import traceback
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator

import pandas as pd

from src.config import LOG_DIR, LOG_FILE, OUTPUT_DIR, MODEL_DIR, MAP_DIR, REPORT_DIR, EXPLAINABILITY_DIR

# ── ANSI colour codes (Windows-safe via colorama fallback) ─────────────────────
try:
    import colorama
    colorama.init(autoreset=True)
    _GREEN = "\033[92m"
    _YELLOW = "\033[93m"
    _RED = "\033[91m"
    _CYAN = "\033[96m"
    _RESET = "\033[0m"
except ImportError:
    _GREEN = _YELLOW = _RED = _CYAN = _RESET = ""


class _ColourFormatter(logging.Formatter):
    """Formatter that adds ANSI colours to log level names."""

    _LEVEL_COLOURS = {
        logging.DEBUG: _CYAN,
        logging.INFO: _GREEN,
        logging.WARNING: _YELLOW,
        logging.ERROR: _RED,
        logging.CRITICAL: _RED,
    }

    def format(self, record: logging.LogRecord) -> str:  # noqa: D102
        colour = self._LEVEL_COLOURS.get(record.levelno, "")
        record.levelname = f"{colour}[{record.levelname}]{_RESET}"
        return super().format(record)


def setup_logging(name: str = "isro_pipeline", level: int = logging.INFO) -> logging.Logger:
    """
    Configure and return a named logger with:
    - Coloured console output
    - Rotating file handler writing to logs/pipeline.log

    Args:
        name:  Logger name (default ``"isro_pipeline"``).
        level: Logging level (default ``logging.INFO``).

    Returns:
        Configured :class:`logging.Logger` instance.
    """
    ensure_dirs()

    logger = logging.getLogger(name)
    if logger.handlers:
        # Already configured; return as-is to avoid duplicate handlers
        return logger

    logger.setLevel(level)

    # ── Console handler ────────────────────────────────────────────────────────
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_fmt = _ColourFormatter("%(levelname)s %(message)s")
    console_handler.setFormatter(console_fmt)
    logger.addHandler(console_handler)

    # ── File handler ───────────────────────────────────────────────────────────
    try:
        file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_fmt = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s – %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_fmt)
        logger.addHandler(file_handler)
    except OSError as exc:
        logger.warning("Could not open log file %s: %s", LOG_FILE, exc)

    return logger


def ensure_dirs() -> None:
    """
    Create all required output directories if they do not already exist.

    Directories created:
    - ``outputs/``
    - ``outputs/models/``
    - ``outputs/maps/``
    - ``outputs/reports/``
    - ``logs/``
    """
    for directory in (OUTPUT_DIR, MODEL_DIR, MAP_DIR, REPORT_DIR, LOG_DIR, EXPLAINABILITY_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def save_csv(df: pd.DataFrame, path: Path, logger: logging.Logger | None = None) -> None:
    """
    Persist a :class:`pandas.DataFrame` to *path* as UTF-8 CSV.

    Args:
        df:     DataFrame to save.
        path:   Destination file path (created if missing).
        logger: Optional logger for status messages.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")
    if logger:
        logger.info("Saved CSV → %s  (%d rows)", path.name, len(df))


def save_json(data: dict[str, Any], path: Path, logger: logging.Logger | None = None) -> None:
    """
    Persist a dictionary to *path* as pretty-printed JSON.

    Args:
        data:   Serialisable mapping to write.
        path:   Destination file path.
        logger: Optional logger for status messages.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=4, ensure_ascii=False)
    if logger:
        logger.info("Saved JSON → %s", path.name)


@contextmanager
def timer(label: str, logger: logging.Logger | None = None) -> Generator[None, None, None]:
    """
    Context manager that measures and logs elapsed wall-clock time.

    Example::

        with timer("Training", logger):
            model.fit(X_train, y_train)

    Args:
        label:  Human-readable step label.
        logger: Logger to write timing info to (uses ``print`` if None).
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - start
        msg = f"{label} completed in {elapsed:.2f}s"
        if logger:
            logger.debug(msg)
        else:
            print(msg)


def handle_exception(func):  # noqa: ANN001, ANN201
    """
    Decorator that catches any :class:`Exception`, logs a full traceback,
    and re-raises so the pipeline can decide how to handle it.

    Usage::

        @handle_exception
        def risky_function():
            ...
    """
    @functools.wraps(func)
    def wrapper(*args, **kwargs):  # noqa: ANN002, ANN003, ANN202
        try:
            return func(*args, **kwargs)
        except Exception:
            logging.getLogger("isro_pipeline").error(
                "Exception in %s:\n%s", func.__qualname__, traceback.format_exc()
            )
            raise
    return wrapper
