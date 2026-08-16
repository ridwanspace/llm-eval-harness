"""Suite execution.

The runner owns the loop: render prompt -> generate -> score -> assemble
:class:`~llm_eval.models.RunResult`. Cases are independent, so they run on a thread pool;
scorers within a case run sequentially because judges may share a rate-limited provider
and ordering keeps the traces readable.

Generation failures are captured on the case rather than aborting the run - a run where
3 of 40 cases errored is still informative, and the report shows exactly which ones.
"""

from __future__ import annotations

import logging
import string
import time
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .errors import ConfigError, LLMEvalError
from .loader import load_dataset, load_prompt, load_suite
from .models import Case, CaseResult, RunResult, SuiteConfig, Usage
from .providers import Provider, build_provider
from .scorers import Scorer, ScoringContext, build_scorer
from .tracing import span

logger = logging.getLogger(__name__)


class _SafeFormatter(string.Formatter):
    """``str.format`` that leaves unknown placeholders intact instead of raising.

    Prompt templates frequently contain JSON examples with braces. Blowing up on those
    would make the harness annoying to use, so unknown keys are passed through verbatim
    and only *declared* variables get substituted.
    """

    def get_value(
        self,
        key: int | str,
        args: Sequence[Any],
        kwargs: Mapping[str, Any],
    ) -> Any:
        if isinstance(key, str):
            if key in kwargs:
                return kwargs[key]
            return "{" + key + "}"
        return super().get_value(key, args, kwargs)


_FORMATTER = _SafeFormatter()


def render_prompt(template: str, case: Case) -> str:
    """Substitute ``{input}``, ``{context}``, ``{expected_output}`` and case vars."""
    context_block = "\n".join(f"- {c}" for c in case.context)
    values: dict[str, str] = {
        "input": case.input,
        "context": context_block,
        "expected_output": case.expected_output or "",
        **case.vars,
    }
    try:
        return _FORMATTER.vformat(template, (), values)
    except (IndexError, KeyError) as exc:
        raise ConfigError(
            f"Prompt template could not be rendered for case {case.id!r}: {exc}"
        ) from exc


class SuiteRunner:
    """Executes one suite against one target."""

    def __init__(
        self,
        suite: SuiteConfig,
        cases: list[Case],
        prompt_template: str,
        provider: Provider,
        judge_provider: Provider | None = None,
        concurrency: int = 4,
    ) -> None:
        self.suite = suite
        self.cases = cases
        self.prompt_template = prompt_template
        self.provider = provider
        self.judge_provider = judge_provider
        self.concurrency = max(1, concurrency)
        self.scorers: list[Scorer] = [build_scorer(c) for c in suite.scorers]

    def run(self, run_id: str | None = None) -> RunResult:
        result = RunResult(
            run_id=run_id or _new_run_id(),
            suite_name=self.suite.name,
            target_name=self.suite.target.name,
            target_version=self.suite.target.version,
            provider=self.provider.kind,
            model=self.provider.model,
        )
        with span(
            "suite.run",
            **{
                "eval.suite": self.suite.name,
                "eval.target": self.suite.target.name,
                "eval.target_version": self.suite.target.version,
                "eval.case_count": len(self.cases),
            },
        ):
            if self.concurrency == 1:
                results = [self._run_case(c) for c in self.cases]
            else:
                with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
                    results = list(pool.map(self._run_case, self.cases))
            result.cases = results
        result.finished_at = datetime.now(UTC)
        logger.info(
            "run %s: %d cases, mean score %.3f, pass rate %.0f%%",
            result.run_id,
            len(result.cases),
            result.mean_score,
            result.pass_rate * 100,
        )
        return result

    def _run_case(self, case: Case) -> CaseResult:
        with span("eval.case", **{"eval.case_id": case.id}):
            prompt = render_prompt(self.prompt_template, case)
            try:
                completion = self._generate(prompt)
            except LLMEvalError as exc:
                logger.warning("generation failed for case %s: %s", case.id, exc)
                return CaseResult(
                    case_id=case.id,
                    input=case.input,
                    output="",
                    expected_output=case.expected_output,
                    tags=case.tags,
                    error=str(exc),
                )

            ctx = ScoringContext(
                case=case,
                output=completion.text,
                latency_ms=completion.latency_ms,
                cost_usd=completion.usage.cost_usd,
                judge_provider=self.judge_provider,
                judge_repeat=self.suite.judge_repeat,
            )
            scores = []
            for scorer in self.scorers:
                with span(
                    "eval.scorer",
                    **{
                        "eval.case_id": case.id,
                        "eval.scorer": scorer.name,
                        "eval.scorer_type": scorer.type_name,
                    },
                ) as current:
                    score = scorer.run(ctx)
                    current.set_attribute("eval.score", score.score)
                    current.set_attribute("eval.verdict", score.verdict.value)
                scores.append(score)

            return CaseResult(
                case_id=case.id,
                input=case.input,
                output=completion.text,
                expected_output=case.expected_output,
                latency_ms=completion.latency_ms,
                usage=completion.usage,
                scores=scores,
                tags=case.tags,
            )

    def _generate(self, prompt: str) -> _Generation:
        start = time.perf_counter()
        completion = self.provider.complete(prompt, system=self.suite.target.system)
        wall_ms = (time.perf_counter() - start) * 1000
        # Providers that report their own latency win; the mock reports a synthetic value
        # so that latency scoring is deterministic offline.
        latency = completion.latency_ms or wall_ms
        return _Generation(text=completion.text, usage=completion.usage, latency_ms=latency)


class _Generation:
    __slots__ = ("latency_ms", "text", "usage")

    def __init__(self, text: str, usage: Usage, latency_ms: float) -> None:
        self.text = text
        self.usage = usage
        self.latency_ms = latency_ms


def _new_run_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


def run_suite_file(
    suite_path: str | Path,
    *,
    limit: int | None = None,
    concurrency: int = 4,
    judge_repeat: int | None = None,
    prompt_override: str | Path | None = None,
    version_override: str | None = None,
    run_id: str | None = None,
) -> RunResult:
    """Load a suite from disk and execute it. The one call the CLI and tests share."""
    suite, base_dir = load_suite(suite_path)
    if judge_repeat is not None:
        suite = suite.model_copy(update={"judge_repeat": judge_repeat})

    template = _resolve_template(suite, base_dir, prompt_override)
    if version_override:
        suite = suite.model_copy(
            update={"target": suite.target.model_copy(update={"version": version_override})}
        )

    effective_limit = limit if limit is not None else suite.dataset.limit
    cases = load_dataset(suite.dataset.path, base_dir, effective_limit)

    provider = build_provider(suite.target.provider)
    needs_judge = any(
        s.type in {"faithfulness", "relevance", "rubric_judge"} for s in suite.scorers
    )
    judge = build_provider(suite.judge_provider) if needs_judge else None
    try:
        runner = SuiteRunner(
            suite=suite,
            cases=cases,
            prompt_template=template,
            provider=provider,
            judge_provider=judge,
            concurrency=concurrency,
        )
        return runner.run(run_id=run_id)
    finally:
        provider.close()
        if judge is not None and judge is not provider:
            judge.close()


def _resolve_template(suite: SuiteConfig, base_dir: Path, override: str | Path | None) -> str:
    if override is None:
        return load_prompt(base_dir, suite.target.prompt, suite.target.prompt_file)
    path = Path(override).expanduser()
    if not path.is_file():
        path = (base_dir / override).resolve()
    if not path.is_file():
        raise ConfigError(f"Prompt override file not found: {override}")
    return path.read_text(encoding="utf-8")
