"""Provider abstraction.

A provider turns a (system, user) message pair into a :class:`Completion`. Two entry
points exist because LLM-as-judge scorers need *structured* output, and the reliable way
to get that from an OpenAI-compatible endpoint differs from plain text generation.

Implementations must be safe to call from multiple threads: the runner evaluates cases
concurrently.
"""

from __future__ import annotations

import abc
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..models import ProviderConfig, Usage


class Completion(BaseModel):
    """A single model response."""

    model_config = ConfigDict(extra="forbid")

    text: str
    usage: Usage = Field(default_factory=Usage)
    latency_ms: float = 0.0
    raw: dict[str, Any] | None = None


class Provider(abc.ABC):
    """Base class for anything that can produce a completion."""

    #: Short identifier used in run metadata and error messages.
    kind: str = "base"

    def __init__(self, config: ProviderConfig) -> None:
        self.config = config

    @property
    def model(self) -> str:
        return self.config.model

    def price_usage(self, usage: Usage) -> Usage:
        """Attach a cost to ``usage`` from ``config.prices_per_mtok``, if supplied.

        Lives on the base class so every adapter prices consistently. Without a
        price entry the cost stays 0.0 rather than being guessed -- an invented
        vendor price in a report is worse than a blank column.
        """
        price = self.config.prices_per_mtok.get(self.config.model)
        if price is None:
            return usage
        cost = (usage.prompt_tokens * price[0] + usage.completion_tokens * price[1]) / 1_000_000
        return usage.model_copy(update={"cost_usd": cost})

    @abc.abstractmethod
    def complete(self, prompt: str, system: str | None = None) -> Completion:
        """Return a free-text completion."""

    @abc.abstractmethod
    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        system: str | None = None,
    ) -> tuple[dict[str, Any], Completion]:
        """Return a completion parsed into a dict conforming to ``schema``.

        Implementations should request structured output from the provider natively
        (``response_format``/JSON mode) rather than regex-scraping prose. Raises
        :class:`~llm_eval.errors.ProviderError` when the model cannot be coerced into
        valid JSON.
        """

    def close(self) -> None:
        """Release any held resources. Default is a no-op."""
        return

    def __enter__(self) -> Provider:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
