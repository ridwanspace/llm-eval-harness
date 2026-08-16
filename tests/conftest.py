"""Shared fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_eval.models import Case, ProviderConfig, ScorerConfig
from llm_eval.providers.mock import MockProvider
from llm_eval.scorers.base import ScoringContext

REPO_ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = REPO_ROOT / "examples"


@pytest.fixture
def examples_dir() -> Path:
    return EXAMPLES


@pytest.fixture
def suite_v1() -> Path:
    return EXAMPLES / "suites" / "support_qa_v1.yaml"


@pytest.fixture
def suite_v2() -> Path:
    return EXAMPLES / "suites" / "support_qa_v2.yaml"


@pytest.fixture
def mock_provider() -> MockProvider:
    return MockProvider(ProviderConfig(kind="mock", model="mock-1"))


@pytest.fixture
def simple_case() -> Case:
    return Case(
        id="c1",
        input="What is your refund window?",
        expected_output="30 days",
        context=["Refunds are accepted within 30 days of delivery."],
    )


def make_ctx(
    output: str,
    case: Case | None = None,
    latency_ms: float = 100.0,
    cost_usd: float = 0.0001,
    judge: MockProvider | None = None,
    judge_repeat: int = 1,
) -> ScoringContext:
    """Build a ScoringContext without going through a full run."""
    return ScoringContext(
        case=case or Case(id="c1", input="q", expected_output="30 days"),
        output=output,
        latency_ms=latency_ms,
        cost_usd=cost_usd,
        judge_provider=judge,
        judge_repeat=judge_repeat,
    )


def scorer_config(type_name: str, **options: object) -> ScorerConfig:
    return ScorerConfig(type=type_name, **options)  # type: ignore[arg-type]
