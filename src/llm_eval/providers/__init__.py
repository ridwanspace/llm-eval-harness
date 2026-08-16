"""Provider registry.

``build_provider`` is the only construction path used by the runner, so adding a backend
means adding one entry to :data:`_BUILDERS` and nothing else.
"""

from __future__ import annotations

from collections.abc import Callable

from ..errors import ProviderError
from ..models import ProviderConfig
from .anthropic_compat import AnthropicProvider
from .base import Completion, Provider
from .gemini_compat import GeminiProvider
from .mock import MockProvider
from .openai_compat import OpenAICompatProvider

_BUILDERS: dict[str, Callable[[ProviderConfig], Provider]] = {
    "mock": lambda cfg: MockProvider(cfg),
    "openai": lambda cfg: OpenAICompatProvider(cfg, prices=dict(cfg.prices_per_mtok) or None),
    "anthropic": lambda cfg: AnthropicProvider(cfg),
    "gemini": lambda cfg: GeminiProvider(cfg),
}


def build_provider(config: ProviderConfig) -> Provider:
    """Instantiate the provider named by ``config.kind``."""
    builder = _BUILDERS.get(config.kind)
    if builder is None:
        known = ", ".join(sorted(_BUILDERS))
        raise ProviderError(f"Unknown provider kind {config.kind!r}. Known kinds: {known}.")
    return builder(config)


def available_providers() -> list[str]:
    return sorted(_BUILDERS)


__all__ = [
    "AnthropicProvider",
    "Completion",
    "GeminiProvider",
    "MockProvider",
    "OpenAICompatProvider",
    "Provider",
    "available_providers",
    "build_provider",
]
