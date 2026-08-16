"""Scorer interface and registry.

A scorer maps ``(case, output, metadata)`` to a :class:`~llm_eval.models.ScoreResult`
carrying a 0..1 score plus a pass/fail verdict. Scorers are registered by name with the
:func:`register` decorator, which is what lets a YAML suite say ``type: exact_match``
and get the right class without any import gymnastics.
"""

from __future__ import annotations

import abc
import logging
from collections.abc import Callable
from typing import Any

from ..errors import ScorerError
from ..models import Case, ScorerConfig, ScoreResult, Verdict
from ..providers.base import Provider

logger = logging.getLogger(__name__)


class ScoringContext:
    """Everything a scorer may inspect about one generation."""

    def __init__(
        self,
        case: Case,
        output: str,
        latency_ms: float = 0.0,
        cost_usd: float = 0.0,
        judge_provider: Provider | None = None,
        judge_repeat: int = 1,
    ) -> None:
        self.case = case
        self.output = output
        self.latency_ms = latency_ms
        self.cost_usd = cost_usd
        self.judge_provider = judge_provider
        self.judge_repeat = judge_repeat

    def require_judge(self, scorer_name: str) -> Provider:
        if self.judge_provider is None:
            raise ScorerError(
                f"Scorer {scorer_name!r} needs a judge provider but none was configured."
            )
        return self.judge_provider


class Scorer(abc.ABC):
    """Base class for all scorers."""

    #: Registry key, set by the :func:`register` decorator.
    type_name: str = "base"
    #: Score at or above which the scorer passes, unless the suite overrides it.
    default_threshold: float = 1.0

    def __init__(self, config: ScorerConfig) -> None:
        self.config = config
        self.name = config.label
        self.weight = config.weight
        self.threshold = (
            config.threshold if config.threshold is not None else self.default_threshold
        )
        self.options = config.options()
        #: Populated by judge scorers when judge_repeat > 1; read back by :meth:`run`.
        self.last_samples: list[float] = []
        self.validate_options()

    def validate_options(self) -> None:
        """Raise :class:`ScorerError` for invalid configuration. Called at construction."""
        return

    def option(self, key: str, default: Any = None, required: bool = False) -> Any:
        if required and key not in self.options:
            raise ScorerError(
                f"Scorer {self.name!r} (type {self.type_name}) requires option {key!r}."
            )
        return self.options.get(key, default)

    @abc.abstractmethod
    def score(self, ctx: ScoringContext) -> tuple[float, str | None]:
        """Return ``(score in 0..1, optional reasoning)``."""

    def run(self, ctx: ScoringContext) -> ScoreResult:
        """Execute the scorer, converting failures into an ``ERROR`` verdict."""
        self.last_samples = []
        try:
            value, reasoning = self.score(ctx)
        except ScorerError:
            raise
        except Exception as exc:  # noqa: BLE001 - deliberately converted to a verdict
            logger.warning("scorer %s failed on case %s: %s", self.name, ctx.case.id, exc)
            return ScoreResult(
                scorer=self.name,
                scorer_type=self.type_name,
                score=0.0,
                verdict=Verdict.ERROR,
                weight=self.weight,
                threshold=self.threshold,
                error=f"{type(exc).__name__}: {exc}",
            )
        clamped = max(0.0, min(1.0, value))
        return ScoreResult(
            scorer=self.name,
            scorer_type=self.type_name,
            score=clamped,
            verdict=Verdict.PASS if clamped >= self.threshold else Verdict.FAIL,
            weight=self.weight,
            threshold=self.threshold,
            reasoning=reasoning,
            samples=list(self.last_samples),
        )


_REGISTRY: dict[str, type[Scorer]] = {}


def register(type_name: str) -> Callable[[type[Scorer]], type[Scorer]]:
    """Class decorator that adds a scorer to the registry under ``type_name``."""

    def decorator(cls: type[Scorer]) -> type[Scorer]:
        if type_name in _REGISTRY:
            raise ScorerError(f"Scorer type {type_name!r} is already registered.")
        cls.type_name = type_name
        _REGISTRY[type_name] = cls
        return cls

    return decorator


def build_scorer(config: ScorerConfig) -> Scorer:
    cls = _REGISTRY.get(config.type)
    if cls is None:
        known = ", ".join(sorted(_REGISTRY))
        raise ScorerError(f"Unknown scorer type {config.type!r}. Known types: {known}.")
    return cls(config)


def available_scorers() -> list[str]:
    return sorted(_REGISTRY)
