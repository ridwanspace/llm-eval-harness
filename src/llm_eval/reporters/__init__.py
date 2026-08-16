"""Report renderers: rich terminal output and self-contained static HTML."""

from __future__ import annotations

from .html import (
    render_diff_html,
    render_run_html,
    write_diff_report,
    write_run_json,
    write_run_report,
)
from .terminal import print_diff, print_run

__all__ = [
    "print_diff",
    "print_run",
    "render_diff_html",
    "render_run_html",
    "write_diff_report",
    "write_run_json",
    "write_run_report",
]
