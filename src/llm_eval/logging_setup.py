"""Logging configuration.

Library modules only ever call ``logging.getLogger(__name__)``; the CLI is the single
place that attaches a handler. This keeps the package importable from a notebook or a
service without hijacking the host application's logging setup.
"""

from __future__ import annotations

import logging

from rich.logging import RichHandler

_CONFIGURED = False


def configure_logging(verbose: bool = False) -> None:
    """Attach a Rich handler to the ``llm_eval`` logger exactly once."""
    global _CONFIGURED
    logger = logging.getLogger("llm_eval")
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)
    if _CONFIGURED:
        return
    handler = RichHandler(rich_tracebacks=True, show_path=False, show_time=False)
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.propagate = False
    _CONFIGURED = True
