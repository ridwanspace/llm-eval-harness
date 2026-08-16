"""Exception hierarchy.

Every error raised deliberately by this package derives from :class:`LLMEvalError`,
so the CLI can render a clean message instead of a traceback while still letting
genuinely unexpected exceptions surface.
"""

from __future__ import annotations


class LLMEvalError(Exception):
    """Base class for all errors raised by llm-eval."""


class ConfigError(LLMEvalError):
    """A suite YAML, dataset, or prompt file is malformed or missing."""


class ProviderError(LLMEvalError):
    """A model provider could not be constructed or failed to return a completion."""


class ScorerError(LLMEvalError):
    """A scorer is unknown or was configured with invalid options."""


class DiffError(LLMEvalError):
    """Two runs cannot be meaningfully compared."""
