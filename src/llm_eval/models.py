"""Pydantic v2 models for suite configuration and evaluation results.

Everything that crosses a module boundary in this package is one of these models.
Run artifacts are persisted as JSON via :meth:`RunResult.model_dump_json` and are the
input to the diff engine, so their field names are effectively a public interface.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = "1"


def _utcnow() -> datetime:
    return datetime.now(UTC)


class Verdict(str, Enum):
    """Outcome of a single scorer on a single case."""

    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"


# --------------------------------------------------------------------------------------
# Suite configuration (parsed from YAML)
# --------------------------------------------------------------------------------------


class ProviderConfig(BaseModel):
    """How to reach the model under test.

    ``kind='mock'`` selects the deterministic offline provider, which is what the
    quickstart and the test-suite use so the repo runs with no API keys at all.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["mock", "openai", "anthropic", "gemini"] = "mock"
    model: str = "mock-1"
    base_url: str | None = None
    api_key_env: str | None = Field(
        default=None,
        description="Name of the environment variable holding the API key. "
        "The key itself is never stored in the suite file.",
    )
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout_s: float = 60.0
    extra_headers: dict[str, str] = Field(default_factory=dict)
    prices_per_mtok: dict[str, tuple[float, float]] = Field(
        default_factory=dict,
        description="Optional {model: [input_usd_per_mtok, output_usd_per_mtok]}. "
        "Supply this to make cost_budget meaningful against a real provider: without "
        "it the harness reports 0.0 rather than guessing a price it cannot verify. "
        "Prices change, so treat any value here as dated by the suite file.",
    )


class TargetConfig(BaseModel):
    """The prompt/system under test.

    ``prompt_file`` and ``prompt`` are mutually exclusive; exactly one is required.
    The template is rendered with ``{variable}``-style placeholders drawn from the
    case's ``input`` / ``vars`` / rendered ``context``.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = "default"
    version: str = "v1"
    prompt: str | None = None
    prompt_file: str | None = None
    system: str | None = None
    provider: ProviderConfig = Field(default_factory=ProviderConfig)

    @model_validator(mode="after")
    def _exactly_one_prompt_source(self) -> TargetConfig:
        if (self.prompt is None) == (self.prompt_file is None):
            raise ValueError(
                "target must set exactly one of 'prompt' or 'prompt_file' "
                f"(target name={self.name!r})"
            )
        return self


class ScorerConfig(BaseModel):
    """One scorer entry in a suite's ``scorers:`` list."""

    model_config = ConfigDict(extra="allow")

    type: str
    name: str | None = None
    weight: float = 1.0
    threshold: float | None = Field(
        default=None,
        description="Score at or above which the scorer passes. Scorer-specific default "
        "is used when omitted.",
    )

    def options(self) -> dict[str, Any]:
        """Scorer-specific keys (everything except the shared envelope fields)."""
        reserved = {"type", "name", "weight", "threshold"}
        extras = self.model_extra or {}
        return {k: v for k, v in extras.items() if k not in reserved}

    @property
    def label(self) -> str:
        return self.name or self.type


class DatasetConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str
    limit: int | None = None


class SuiteConfig(BaseModel):
    """A full eval suite, as declared in YAML."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str | None = None
    dataset: DatasetConfig
    target: TargetConfig
    scorers: list[ScorerConfig] = Field(min_length=1)
    judge: ProviderConfig | None = Field(
        default=None,
        description="Provider used for LLM-as-judge scorers. Defaults to the target provider.",
    )
    judge_repeat: int = Field(
        default=1,
        ge=1,
        description="Sample each judge N times and aggregate (mean score, majority verdict).",
    )

    @property
    def judge_provider(self) -> ProviderConfig:
        return self.judge or self.target.provider


class Case(BaseModel):
    """One row of the golden dataset."""

    model_config = ConfigDict(extra="forbid")

    id: str
    input: str
    expected_output: str | None = None
    context: list[str] = Field(default_factory=list)
    vars: dict[str, str] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


# --------------------------------------------------------------------------------------
# Results
# --------------------------------------------------------------------------------------


class ScoreResult(BaseModel):
    """Result of one scorer against one case."""

    model_config = ConfigDict(extra="forbid")

    scorer: str
    scorer_type: str
    score: float = Field(ge=0.0, le=1.0)
    verdict: Verdict
    weight: float = 1.0
    threshold: float | None = None
    reasoning: str | None = None
    samples: list[float] = Field(
        default_factory=list,
        description="Individual judge samples when judge_repeat > 1 (empty otherwise).",
    )
    error: str | None = None


class Usage(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class CaseResult(BaseModel):
    """All scorer results for a single case, plus the generation itself."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    input: str
    output: str
    expected_output: str | None = None
    latency_ms: float = 0.0
    usage: Usage = Field(default_factory=Usage)
    scores: list[ScoreResult] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    error: str | None = None

    @property
    def weighted_score(self) -> float:
        """Weighted mean of scorer scores. Returns 0.0 when there are no scorers."""
        total_weight = sum(s.weight for s in self.scores)
        if total_weight <= 0:
            return 0.0
        return sum(s.score * s.weight for s in self.scores) / total_weight

    @property
    def passed(self) -> bool:
        """A case passes only when every scorer passes and generation did not error."""
        return self.error is None and all(s.verdict is Verdict.PASS for s in self.scores)

    def score_map(self) -> dict[str, ScoreResult]:
        return {s.scorer: s for s in self.scores}


class RunResult(BaseModel):
    """A complete suite run. Serialized to ``runs/<run_id>.json``."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    run_id: str
    suite_name: str
    target_name: str
    target_version: str
    provider: str
    model: str
    started_at: datetime = Field(default_factory=_utcnow)
    finished_at: datetime | None = None
    cases: list[CaseResult] = Field(default_factory=list)

    @property
    def mean_score(self) -> float:
        if not self.cases:
            return 0.0
        return sum(c.weighted_score for c in self.cases) / len(self.cases)

    @property
    def pass_rate(self) -> float:
        if not self.cases:
            return 0.0
        return sum(1 for c in self.cases if c.passed) / len(self.cases)

    @property
    def total_cost_usd(self) -> float:
        return sum(c.usage.cost_usd for c in self.cases)

    @property
    def mean_latency_ms(self) -> float:
        if not self.cases:
            return 0.0
        return sum(c.latency_ms for c in self.cases) / len(self.cases)

    def scorer_means(self) -> dict[str, float]:
        """Mean score per scorer name across all cases."""
        totals: dict[str, list[float]] = {}
        for case in self.cases:
            for score in case.scores:
                totals.setdefault(score.scorer, []).append(score.score)
        return {name: sum(v) / len(v) for name, v in totals.items() if v}

    def case_map(self) -> dict[str, CaseResult]:
        return {c.case_id: c for c in self.cases}


# --------------------------------------------------------------------------------------
# Diff
# --------------------------------------------------------------------------------------


class CaseDelta(BaseModel):
    """Per-case change between a baseline run and a candidate run."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    baseline_score: float | None = None
    candidate_score: float | None = None
    delta: float = 0.0
    status: Literal["regressed", "improved", "unchanged", "added", "removed"]
    baseline_passed: bool | None = None
    candidate_passed: bool | None = None
    scorer_deltas: dict[str, float] = Field(default_factory=dict)


class DiffResult(BaseModel):
    """Aggregate + per-case comparison of two runs. The headline feature."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    baseline_run_id: str
    candidate_run_id: str
    baseline_label: str
    candidate_label: str
    baseline_mean: float
    candidate_mean: float
    baseline_pass_rate: float
    candidate_pass_rate: float
    scorer_deltas: dict[str, float] = Field(default_factory=dict)
    cases: list[CaseDelta] = Field(default_factory=list)
    tolerance: float = 0.0

    @property
    def mean_delta(self) -> float:
        return self.candidate_mean - self.baseline_mean

    @property
    def pass_rate_delta(self) -> float:
        return self.candidate_pass_rate - self.baseline_pass_rate

    @property
    def regressions(self) -> list[CaseDelta]:
        return [c for c in self.cases if c.status == "regressed"]

    @property
    def improvements(self) -> list[CaseDelta]:
        return [c for c in self.cases if c.status == "improved"]
