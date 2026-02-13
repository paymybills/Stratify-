"""
Stratify — Structured Logger
=================================
Rich-based colored, structured logging with stage-level timing decorators.
"""

import logging
import functools
import time
from pathlib import Path
from typing import Optional

from rich.console import Console
from rich.logging import RichHandler
from rich.theme import Theme

# ── Custom theme ───────────────────────────────────────────────
_THEME = Theme({
    "info":    "cyan",
    "warning": "yellow bold",
    "error":   "red bold",
    "stage":   "magenta bold",
    "timing":  "green",
})

_console = Console(theme=_THEME)

# ── Logger cache ───────────────────────────────────────────────
_loggers: dict[str, logging.Logger] = {}


def get_logger(
    name: str,
    level: str = "INFO",
    log_file: Optional[str] = None,
    rich_tracebacks: bool = True,
) -> logging.Logger:
    """
    Return a Rich-enhanced logger, creating it on first call.

    Parameters
    ----------
    name : str
        Logger name (usually ``__name__``).
    level : str
        Logging level string (DEBUG / INFO / WARNING / ERROR).
    log_file : str, optional
        If provided, also write logs to this file path.
    rich_tracebacks : bool
        Whether Rich should render full tracebacks on exceptions.
    """
    if name in _loggers:
        return _loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # ── Console handler (Rich) ─────────────────────────────────
    console_handler = RichHandler(
        console=_console,
        show_time=True,
        show_path=False,
        rich_tracebacks=rich_tracebacks,
        tracebacks_show_locals=False,
        markup=True,
    )
    console_handler.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.addHandler(console_handler)

    # ── File handler (optional) ────────────────────────────────
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setFormatter(
            logging.Formatter("%(asctime)s | %(name)-25s | %(levelname)-8s | %(message)s")
        )
        file_handler.setLevel(logging.DEBUG)
        logger.addHandler(file_handler)

    _loggers[name] = logger
    return logger


# ── Timing decorator ──────────────────────────────────────────
def timed_stage(stage_name: Optional[str] = None):
    """
    Decorator that logs entry, exit, and elapsed wall-time of a pipeline stage.

    Usage::

        @timed_stage("Document Ingestion")
        def ingest(self, pdf_path):
            ...
    """
    def decorator(fn):
        _name = stage_name or fn.__qualname__

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            logger = get_logger("stratify.timing")
            logger.info("[stage]▶ %s[/stage]", _name)
            t0 = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
                elapsed = time.perf_counter() - t0
                logger.info(
                    "[timing]✔ %s completed in %.3fs[/timing]", _name, elapsed
                )
                return result
            except Exception:
                elapsed = time.perf_counter() - t0
                logger.exception(
                    "[error]✖ %s failed after %.3fs[/error]", _name, elapsed
                )
                raise

        return wrapper
    return decorator
