"""Deterministic scorer behaviour."""

from __future__ import annotations

import pytest

from llm_eval.errors import ScorerError
from llm_eval.models import Case, Verdict
from llm_eval.scorers import build_scorer

from .conftest import make_ctx, scorer_config


class TestExactMatch:
    def test_matches_ignoring_case_and_whitespace_by_default(self) -> None:
        scorer = build_scorer(scorer_config("exact_match"))
        result = scorer.run(make_ctx("  30 DAYS  "))
        assert result.score == 1.0
        assert result.verdict is Verdict.PASS

    def test_case_sensitive_when_configured(self) -> None:
        scorer = build_scorer(scorer_config("exact_match", ignore_case=False))
        assert scorer.run(make_ctx("30 DAYS")).score == 0.0
        assert scorer.run(make_ctx("30 days")).score == 1.0

    def test_mismatch_reports_both_sides(self) -> None:
        scorer = build_scorer(scorer_config("exact_match"))
        result = scorer.run(make_ctx("60 days"))
        assert result.verdict is Verdict.FAIL
        assert result.reasoning is not None
        assert "60 days" in result.reasoning

    def test_missing_expected_output_is_a_config_error(self) -> None:
        scorer = build_scorer(scorer_config("exact_match"))
        ctx = make_ctx("x", case=Case(id="c", input="q"))
        with pytest.raises(ScorerError, match="expected_output"):
            scorer.run(ctx)


class TestRegexMatch:
    def test_finds_pattern(self) -> None:
        scorer = build_scorer(scorer_config("regex_match", pattern=r"\d+ days"))
        assert scorer.run(make_ctx("about 30 days")).score == 1.0

    def test_absent_pattern_fails(self) -> None:
        scorer = build_scorer(scorer_config("regex_match", pattern=r"\d+ days"))
        result = scorer.run(make_ctx("no number here"))
        assert result.score == 0.0
        assert result.reasoning is not None

    def test_negate_inverts_the_result(self) -> None:
        scorer = build_scorer(
            scorer_config("regex_match", pattern="sorry", negate=True, flags=["i"])
        )
        assert scorer.run(make_ctx("Here you go")).score == 1.0
        assert scorer.run(make_ctx("Sorry, I cannot")).score == 0.0

    def test_invalid_regex_rejected_at_construction(self) -> None:
        with pytest.raises(ScorerError, match="invalid regex"):
            build_scorer(scorer_config("regex_match", pattern="([unclosed"))

    def test_unknown_flag_rejected(self) -> None:
        with pytest.raises(ScorerError, match="unknown regex flag"):
            build_scorer(scorer_config("regex_match", pattern="x", flags=["q"]))

    def test_missing_pattern_rejected(self) -> None:
        with pytest.raises(ScorerError, match="requires option"):
            build_scorer(scorer_config("regex_match"))


class TestContainsAll:
    def test_gives_partial_credit(self) -> None:
        scorer = build_scorer(scorer_config("contains_all", values=["alpha", "beta", "gamma"]))
        result = scorer.run(make_ctx("alpha and beta only"))
        assert result.score == pytest.approx(2 / 3)
        assert result.verdict is Verdict.FAIL
        assert result.reasoning is not None
        assert "gamma" in result.reasoning

    def test_all_present_passes(self) -> None:
        scorer = build_scorer(scorer_config("contains_all", values=["alpha", "beta"]))
        assert scorer.run(make_ctx("ALPHA BETA")).score == 1.0

    def test_empty_values_rejected(self) -> None:
        with pytest.raises(ScorerError, match="non-empty list"):
            build_scorer(scorer_config("contains_all", values=[]))


SCHEMA = {
    "type": "object",
    "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
    "required": ["name"],
}


class TestJSONSchemaValid:
    def test_valid_payload_passes(self) -> None:
        scorer = build_scorer(scorer_config("json_schema_valid", schema=SCHEMA))
        assert scorer.run(make_ctx('{"name": "Dana", "age": 3}')).score == 1.0

    def test_strips_code_fences_by_default(self) -> None:
        scorer = build_scorer(scorer_config("json_schema_valid", schema=SCHEMA))
        assert scorer.run(make_ctx('```json\n{"name": "Dana"}\n```')).score == 1.0

    def test_non_json_reports_parse_error(self) -> None:
        scorer = build_scorer(scorer_config("json_schema_valid", schema=SCHEMA))
        result = scorer.run(make_ctx("Sure! Here is the record."))
        assert result.score == 0.0
        assert result.reasoning is not None
        assert "not valid JSON" in result.reasoning

    def test_schema_violation_reports_the_path(self) -> None:
        scorer = build_scorer(scorer_config("json_schema_valid", schema=SCHEMA))
        result = scorer.run(make_ctx('{"name": "Dana", "age": "old"}'))
        assert result.score == 0.0
        assert result.reasoning is not None
        assert "age" in result.reasoning

    def test_missing_required_field_fails(self) -> None:
        scorer = build_scorer(scorer_config("json_schema_valid", schema=SCHEMA))
        assert scorer.run(make_ctx('{"age": 3}')).score == 0.0

    def test_invalid_schema_rejected_at_construction(self) -> None:
        with pytest.raises(ScorerError, match="invalid JSON Schema"):
            build_scorer(scorer_config("json_schema_valid", schema={"type": "nonsense"}))


class TestBudgets:
    def test_latency_within_budget_passes(self) -> None:
        scorer = build_scorer(scorer_config("latency_budget", max_ms=200))
        assert scorer.run(make_ctx("x", latency_ms=150)).score == 1.0

    def test_latency_over_budget_is_a_hard_fail_by_default(self) -> None:
        scorer = build_scorer(scorer_config("latency_budget", max_ms=100))
        assert scorer.run(make_ctx("x", latency_ms=250)).score == 0.0

    def test_graded_latency_decays_linearly(self) -> None:
        scorer = build_scorer(scorer_config("latency_budget", max_ms=100, graded=True))
        # 50% over budget -> 0.5
        assert scorer.run(make_ctx("x", latency_ms=150)).score == pytest.approx(0.5)
        # Twice the budget or worse floors at 0.0
        assert scorer.run(make_ctx("x", latency_ms=300)).score == 0.0

    def test_cost_within_budget_passes(self) -> None:
        scorer = build_scorer(scorer_config("cost_budget", max_usd=0.01))
        assert scorer.run(make_ctx("x", cost_usd=0.001)).score == 1.0

    def test_cost_over_budget_fails(self) -> None:
        scorer = build_scorer(scorer_config("cost_budget", max_usd=0.0001))
        assert scorer.run(make_ctx("x", cost_usd=0.5)).score == 0.0

    @pytest.mark.parametrize("bad", [0, -1])
    def test_non_positive_budget_rejected(self, bad: float) -> None:
        with pytest.raises(ScorerError, match="must be positive"):
            build_scorer(scorer_config("latency_budget", max_ms=bad))

    def test_non_numeric_budget_rejected(self) -> None:
        with pytest.raises(ScorerError, match="must be a number"):
            build_scorer(scorer_config("cost_budget", max_usd="cheap"))


def test_unknown_scorer_type_lists_known_types() -> None:
    with pytest.raises(ScorerError, match="Unknown scorer type"):
        build_scorer(scorer_config("does_not_exist"))


def test_threshold_override_changes_verdict_not_score() -> None:
    lenient = build_scorer(scorer_config("contains_all", values=["a", "b"], threshold=0.5))
    result = lenient.run(make_ctx("only a"))
    assert result.score == pytest.approx(0.5)
    assert result.verdict is Verdict.PASS


def test_unexpected_scorer_exception_becomes_error_verdict() -> None:
    """A scorer that raises unexpectedly must not abort the whole run."""

    scorer = build_scorer(scorer_config("json_schema_valid", schema=SCHEMA))

    def explode(ctx: object) -> tuple[float, str | None]:
        raise RuntimeError("boom")

    scorer.score = explode  # type: ignore[method-assign]
    result = scorer.run(make_ctx("{}"))
    assert result.verdict is Verdict.ERROR
    assert result.score == 0.0
    assert result.error is not None
    assert "boom" in result.error
