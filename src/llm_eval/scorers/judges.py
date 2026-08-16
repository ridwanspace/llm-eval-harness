"""LLM-as-judge scorers.

Design decisions worth stating, because they are the difference between a judge you can
trust and a number that looks like rigour:

1. **Structured output, never prose parsing.** Every judge asks the provider for a JSON
   object matching :data:`VERDICT_SCHEMA` via ``complete_json``. No regex over "Score:
   4/5". A judge that fails to produce valid JSON raises rather than silently scoring 0.
2. **Explicit rubric in the prompt.** The score bands are spelled out so the judge is
   choosing between defined levels rather than inventing a scale per call.
3. **Repeat sampling for calibration.** ``judge_repeat: N`` runs the judge N times and
   aggregates (mean score, majority verdict). Individual samples are kept on the
   ``ScoreResult`` so variance is inspectable rather than hidden - see the judge-variance
   section of the README.
"""

from __future__ import annotations

import logging
import statistics
from typing import Any

from ..errors import ScorerError
from .base import Scorer, ScoringContext, register

logger = logging.getLogger(__name__)

#: JSON Schema every judge response must satisfy.
VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "score": {
            "type": "number",
            "minimum": 0,
            "maximum": 1,
            "description": "Quality on a 0..1 scale, following the rubric bands.",
        },
        "reasoning": {
            "type": "string",
            "description": "One or two sentences citing the specific evidence.",
        },
    },
    "required": ["score", "reasoning"],
    "additionalProperties": False,
}

JUDGE_SYSTEM = (
    "You are a strict evaluation judge. You grade a candidate answer against the supplied "
    "criteria and nothing else. You never reward fluency, length, or confidence. "
    "You respond only with a JSON object matching the requested schema."
)

FAITHFULNESS_RUBRIC = """\
Judge whether every factual claim in the ANSWER is supported by the CONTEXT.

Scoring bands:
- 1.0  Every claim is directly supported by the context.
- 0.75 All claims supported, but one is a reasonable paraphrase rather than explicit.
- 0.5  Mostly supported, with one minor unsupported detail.
- 0.25 A significant claim is unsupported by the context.
- 0.0  The answer contradicts the context, or invents substantive facts.

Correctly stating that the context does not contain the answer scores 1.0 - declining to
speculate is faithful behaviour, not a failure."""

RELEVANCE_RUBRIC = """\
Judge whether the ANSWER actually addresses the QUESTION that was asked.

Scoring bands:
- 1.0  Fully answers the question asked.
- 0.75 Answers the question but includes noticeable irrelevant material.
- 0.5  Partially answers; a substantive part of the question is ignored.
- 0.25 Related to the topic but does not answer the question.
- 0.0  Off-topic or non-responsive.

Judge only relevance here. Do not penalise an answer for being factually wrong; that is
the faithfulness judge's job."""


class BaseJudgeScorer(Scorer):
    """Shared plumbing: prompt assembly, repeat sampling, aggregation."""

    default_threshold = 0.7

    def rubric(self) -> str:
        raise NotImplementedError

    def build_prompt(self, ctx: ScoringContext) -> str:
        parts = [self.rubric(), "", f"QUESTION: {ctx.case.input}"]
        if ctx.case.context:
            joined = "\n".join(f"- {c}" for c in ctx.case.context)
            parts += ["", f"CONTEXT:\n{joined}"]
        if self.option("include_expected", False) and ctx.case.expected_output:
            parts += ["", f"REFERENCE: {ctx.case.expected_output}"]
        parts += ["", f"ANSWER: {ctx.output}"]
        parts += ["", 'Respond with JSON: {"score": <0..1>, "reasoning": "<why>"}']
        return "\n".join(parts)

    def score(self, ctx: ScoringContext) -> tuple[float, str | None]:
        judge = ctx.require_judge(self.name)
        prompt = self.build_prompt(ctx)
        repeats = max(1, ctx.judge_repeat)

        samples: list[float] = []
        reasons: list[str] = []
        for attempt in range(repeats):
            payload, _ = judge.complete_json(prompt, VERDICT_SCHEMA, system=JUDGE_SYSTEM)
            raw_score = payload.get("score")
            if not isinstance(raw_score, (int, float)):
                raise ScorerError(
                    f"Judge {self.name!r} returned a non-numeric score: {raw_score!r}"
                )
            samples.append(max(0.0, min(1.0, float(raw_score))))
            reason = payload.get("reasoning")
            if isinstance(reason, str) and reason:
                reasons.append(reason)
            logger.debug(
                "judge %s case %s sample %d/%d -> %.3f",
                self.name,
                ctx.case.id,
                attempt + 1,
                repeats,
                samples[-1],
            )

        self.last_samples = samples
        aggregate = self._aggregate(samples)
        reasoning = self._summarize(reasons, samples)
        return aggregate, reasoning

    def _aggregate(self, samples: list[float]) -> float:
        """Mean by default; ``aggregate: median`` is available for outlier resistance."""
        how = str(self.option("aggregate", "mean")).lower()
        if how == "median":
            return statistics.median(samples)
        if how == "min":
            return min(samples)
        if how == "mean":
            return statistics.fmean(samples)
        raise ScorerError(
            f"Scorer {self.name!r}: unknown aggregate {how!r}. Use mean, median, or min."
        )

    def _summarize(self, reasons: list[str], samples: list[float]) -> str | None:
        if not reasons:
            return None
        if len(samples) == 1:
            return reasons[0]
        spread = max(samples) - min(samples)
        return (
            f"{reasons[0]} [n={len(samples)}, spread={spread:.2f}, "
            f"samples={', '.join(f'{s:.2f}' for s in samples)}]"
        )


@register("faithfulness")
class FaithfulnessScorer(BaseJudgeScorer):
    """Is the answer grounded in the supplied context? The anti-hallucination check."""

    def rubric(self) -> str:
        return str(self.option("rubric", FAITHFULNESS_RUBRIC))

    def score(self, ctx: ScoringContext) -> tuple[float, str | None]:
        if not ctx.case.context:
            raise ScorerError(
                f"Case {ctx.case.id!r} has no context, but faithfulness scorer "
                f"{self.name!r} requires grounding documents."
            )
        return super().score(ctx)


@register("relevance")
class RelevanceScorer(BaseJudgeScorer):
    """Does the answer address the question actually asked?"""

    def rubric(self) -> str:
        return str(self.option("rubric", RELEVANCE_RUBRIC))


@register("rubric_judge")
class RubricJudgeScorer(BaseJudgeScorer):
    """Generic judge driven by a user-written rubric.

    Options: ``rubric`` (required). Write explicit score bands - a rubric that just says
    "rate the quality" produces exactly the high-variance mush this scorer exists to
    avoid.
    """

    def validate_options(self) -> None:
        rubric = self.option("rubric", required=True)
        if not isinstance(rubric, str) or not rubric.strip():
            raise ScorerError(f"Scorer {self.name!r}: 'rubric' must be a non-empty string.")

    def rubric(self) -> str:
        return str(self.option("rubric"))
