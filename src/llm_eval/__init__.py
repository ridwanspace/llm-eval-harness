"""llm-eval-harness: golden-dataset + LLM-as-judge evaluation with regression diffing."""

from __future__ import annotations

from .diff import diff_runs, gate, load_run, save_run
from .errors import ConfigError, DiffError, LLMEvalError, ProviderError, ScorerError
from .models import (
    Case,
    CaseDelta,
    CaseResult,
    DiffResult,
    RunResult,
    ScoreResult,
    SuiteConfig,
    Verdict,
)
from .runner import SuiteRunner, run_suite_file

__version__ = "0.1.0"

__all__ = [
    "Case",
    "CaseDelta",
    "CaseResult",
    "ConfigError",
    "DiffError",
    "DiffResult",
    "LLMEvalError",
    "ProviderError",
    "RunResult",
    "ScoreResult",
    "ScorerError",
    "SuiteConfig",
    "SuiteRunner",
    "Verdict",
    "__version__",
    "diff_runs",
    "gate",
    "load_run",
    "run_suite_file",
    "save_run",
]
