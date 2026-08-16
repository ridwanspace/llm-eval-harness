"""LLM-as-judge scorer behaviour, driven entirely by stub/mock providers."""

from __future__ import annotations

from typing import Any

import pytest

from llm_eval.errors import ScorerError
from llm_eval.models import Case, ProviderConfig, Verdict
from llm_eval.providers.base import Completion, Provider
from llm_eval.providers.mock import MockProvider
from llm_eval.scorers import build_scorer
from llm_eval.scorers.judges import VERDICT_SCHEMA

from .conftest import make_ctx, scorer_config


class ScriptedJudge(Provider):
    """Returns a predetermined sequence of scores, so variance is testable."""

    kind = "scripted"

    def __init__(self, scores: list[float]) -> None:
        super().__init__(ProviderConfig(kind="mock", model="scripted"))
        self.scores = scores
        self.calls = 0
        self.prompts: list[str] = []

    def complete(self, prompt: str, system: str | None = None) -> Completion:
        raise NotImplementedError

    def complete_json(
        self, prompt: str, schema: dict[str, Any], system: str | None = None
    ) -> tuple[dict[str, Any], Completion]:
        score = self.scores[min(self.calls, len(self.scores) - 1)]
        self.calls += 1
        self.prompts.append(prompt)
        payload = {"score": score, "reasoning": f"scripted sample {self.calls}"}
        return payload, Completion(text=str(payload))


class MalformedJudge(Provider):
    """Returns a schema-shaped payload with a non-numeric score."""

    kind = "malformed"

    def __init__(self) -> None:
        super().__init__(ProviderConfig(kind="mock", model="malformed"))

    def complete(self, prompt: str, system: str | None = None) -> Completion:
        raise NotImplementedError

    def complete_json(
        self, prompt: str, schema: dict[str, Any], system: str | None = None
    ) -> tuple[dict[str, Any], Completion]:
        return {"score": "very good", "reasoning": "nope"}, Completion(text="{}")


GROUNDED_CASE = Case(
    id="g1",
    input="What is the refund window?",
    context=["Refunds are accepted within 30 days of delivery."],
)


class TestJudgeBasics:
    def test_faithfulness_requires_context(self) -> None:
        scorer = build_scorer(scorer_config("faithfulness"))
        ctx = make_ctx("30 days", case=Case(id="c", input="q"), judge=ScriptedJudge([1.0]))  # type: ignore[arg-type]
        with pytest.raises(ScorerError, match="requires grounding documents"):
            scorer.run(ctx)

    def test_missing_judge_provider_is_an_error(self) -> None:
        scorer = build_scorer(scorer_config("relevance"))
        with pytest.raises(ScorerError, match="needs a judge provider"):
            scorer.run(make_ctx("anything"))

    def test_judge_prompt_carries_question_context_and_answer(self) -> None:
        judge = ScriptedJudge([1.0])
        scorer = build_scorer(scorer_config("faithfulness"))
        scorer.run(make_ctx("30 days", case=GROUNDED_CASE, judge=judge))  # type: ignore[arg-type]
        prompt = judge.prompts[0]
        assert "QUESTION: What is the refund window?" in prompt
        assert "CONTEXT:" in prompt
        assert "30 days of delivery" in prompt
        assert "ANSWER: 30 days" in prompt

    def test_score_is_clamped_into_unit_range(self) -> None:
        scorer = build_scorer(scorer_config("relevance"))
        result = scorer.run(make_ctx("x", judge=ScriptedJudge([4.5])))  # type: ignore[arg-type]
        assert result.score == 1.0

    def test_non_numeric_score_raises(self) -> None:
        scorer = build_scorer(scorer_config("relevance"))
        with pytest.raises(ScorerError, match="non-numeric score"):
            scorer.run(make_ctx("x", judge=MalformedJudge()))  # type: ignore[arg-type]

    def test_threshold_drives_the_verdict(self) -> None:
        scorer = build_scorer(scorer_config("relevance", threshold=0.8))
        assert scorer.run(make_ctx("x", judge=ScriptedJudge([0.75]))).verdict is Verdict.FAIL  # type: ignore[arg-type]
        assert scorer.run(make_ctx("x", judge=ScriptedJudge([0.85]))).verdict is Verdict.PASS  # type: ignore[arg-type]


class TestJudgeCalibration:
    """judge_repeat is the calibration knob; these tests pin its semantics."""

    def test_repeat_calls_the_judge_n_times(self) -> None:
        judge = ScriptedJudge([0.9, 0.7, 0.8])
        scorer = build_scorer(scorer_config("relevance"))
        scorer.run(make_ctx("x", judge=judge, judge_repeat=3))  # type: ignore[arg-type]
        assert judge.calls == 3

    def test_default_aggregate_is_the_mean(self) -> None:
        scorer = build_scorer(scorer_config("relevance"))
        result = scorer.run(make_ctx("x", judge=ScriptedJudge([0.9, 0.6, 0.6]), judge_repeat=3))  # type: ignore[arg-type]
        assert result.score == pytest.approx(0.7)

    def test_samples_are_retained_for_variance_inspection(self) -> None:
        scorer = build_scorer(scorer_config("relevance"))
        result = scorer.run(make_ctx("x", judge=ScriptedJudge([1.0, 0.5, 0.75]), judge_repeat=3))  # type: ignore[arg-type]
        assert result.samples == [1.0, 0.5, 0.75]
        assert result.reasoning is not None
        assert "spread=0.50" in result.reasoning

    def test_median_aggregate_resists_an_outlier(self) -> None:
        scorer = build_scorer(scorer_config("relevance", aggregate="median"))
        result = scorer.run(make_ctx("x", judge=ScriptedJudge([0.8, 0.8, 0.0]), judge_repeat=3))  # type: ignore[arg-type]
        assert result.score == pytest.approx(0.8)

    def test_min_aggregate_is_the_pessimistic_option(self) -> None:
        scorer = build_scorer(scorer_config("relevance", aggregate="min"))
        result = scorer.run(make_ctx("x", judge=ScriptedJudge([0.9, 0.4]), judge_repeat=2))  # type: ignore[arg-type]
        assert result.score == pytest.approx(0.4)

    def test_unknown_aggregate_rejected(self) -> None:
        scorer = build_scorer(scorer_config("relevance", aggregate="mode"))
        with pytest.raises(ScorerError, match="unknown aggregate"):
            scorer.run(make_ctx("x", judge=ScriptedJudge([0.5])))  # type: ignore[arg-type]

    def test_single_sample_leaves_samples_list_with_one_entry(self) -> None:
        scorer = build_scorer(scorer_config("relevance"))
        result = scorer.run(make_ctx("x", judge=ScriptedJudge([0.9])))  # type: ignore[arg-type]
        assert result.samples == [0.9]


class TestRubricJudge:
    def test_rubric_is_required(self) -> None:
        with pytest.raises(ScorerError, match="requires option 'rubric'"):
            build_scorer(scorer_config("rubric_judge"))

    def test_blank_rubric_rejected(self) -> None:
        with pytest.raises(ScorerError, match="non-empty string"):
            build_scorer(scorer_config("rubric_judge", rubric="   "))

    def test_custom_rubric_reaches_the_judge_prompt(self) -> None:
        judge = ScriptedJudge([1.0])
        scorer = build_scorer(
            scorer_config("rubric_judge", rubric="Score 1.0 if the tone is formal.")
        )
        scorer.run(make_ctx("Dear customer,", judge=judge))  # type: ignore[arg-type]
        assert "tone is formal" in judge.prompts[0]


class TestMockJudgeIntegration:
    """The mock judge must behave sensibly enough for the offline demo to mean something."""

    def test_grounded_answer_scores_high(self, mock_provider: MockProvider) -> None:
        scorer = build_scorer(scorer_config("faithfulness"))
        result = scorer.run(
            make_ctx(
                "Refunds are accepted within 30 days of delivery.",
                case=GROUNDED_CASE,
                judge=mock_provider,
            )
        )
        assert result.score >= 0.7
        assert result.verdict is Verdict.PASS

    def test_ungrounded_answer_scores_low(self, mock_provider: MockProvider) -> None:
        scorer = build_scorer(scorer_config("faithfulness"))
        result = scorer.run(
            make_ctx(
                "Students get 60% off for life with no verification.",
                case=GROUNDED_CASE,
                judge=mock_provider,
            )
        )
        assert result.score < 0.7
        assert result.verdict is Verdict.FAIL

    def test_declining_to_answer_is_treated_as_faithful(self, mock_provider: MockProvider) -> None:
        scorer = build_scorer(scorer_config("faithfulness"))
        result = scorer.run(
            make_ctx(
                "The provided context does not mention that.",
                case=GROUNDED_CASE,
                judge=mock_provider,
            )
        )
        assert result.score >= 0.7

    def test_mock_judge_output_satisfies_the_verdict_schema(
        self, mock_provider: MockProvider
    ) -> None:
        from jsonschema import validate

        payload, _ = mock_provider.complete_json(
            "QUESTION: q\nCONTEXT: c\nANSWER: a", VERDICT_SCHEMA
        )
        validate(instance=payload, schema=VERDICT_SCHEMA)
