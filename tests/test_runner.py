"""End-to-end suite execution against the mock provider."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from llm_eval.errors import ProviderError
from llm_eval.models import Case, ProviderConfig, SuiteConfig, Verdict
from llm_eval.providers.base import Completion, Provider
from llm_eval.providers.mock import MockProvider
from llm_eval.runner import SuiteRunner, render_prompt, run_suite_file

from .conftest import scorer_config


class TestRenderPrompt:
    def test_substitutes_input(self) -> None:
        case = Case(id="c", input="hello")
        assert render_prompt("Q: {input}", case) == "Q: hello"

    def test_substitutes_context_as_a_bullet_list(self) -> None:
        case = Case(id="c", input="q", context=["one", "two"])
        assert render_prompt("{context}", case) == "- one\n- two"

    def test_substitutes_custom_vars(self) -> None:
        case = Case(id="c", input="q", vars={"tone": "formal"})
        assert render_prompt("Use a {tone} tone for {input}", case) == "Use a formal tone for q"

    def test_unknown_placeholders_are_left_intact(self) -> None:
        """Prompts often embed JSON examples; braces must not blow up rendering."""
        case = Case(id="c", input="q")
        template = 'Reply as {{"ok": true}} for {input} using {undefined_var}'
        rendered = render_prompt(template, case)
        assert "{input}" not in rendered
        assert "{undefined_var}" in rendered

    def test_expected_output_available_to_the_template(self) -> None:
        case = Case(id="c", input="q", expected_output="42")
        assert render_prompt("{expected_output}", case) == "42"


class TestSuiteRunner:
    def _suite(self, **overrides: Any) -> SuiteConfig:
        base: dict[str, Any] = {
            "name": "t",
            "dataset": {"path": "unused.jsonl"},
            "target": {"name": "bot", "version": "v1", "prompt": "{input}"},
            "scorers": [scorer_config("regex_match", pattern=r"\S")],
        }
        base.update(overrides)
        return SuiteConfig.model_validate(base)

    def test_runs_every_case(self, mock_provider: MockProvider) -> None:
        cases = [Case(id=f"c{i}", input=f"question {i}") for i in range(4)]
        runner = SuiteRunner(self._suite(), cases, "{input}", mock_provider)
        result = runner.run()
        assert len(result.cases) == 4
        assert [c.case_id for c in result.cases] == ["c0", "c1", "c2", "c3"]

    def test_populates_run_metadata(self, mock_provider: MockProvider) -> None:
        runner = SuiteRunner(self._suite(), [Case(id="c", input="q")], "{input}", mock_provider)
        result = runner.run()
        assert result.suite_name == "t"
        assert result.target_version == "v1"
        assert result.provider == "mock"
        assert result.finished_at is not None

    def test_explicit_run_id_is_used(self, mock_provider: MockProvider) -> None:
        runner = SuiteRunner(self._suite(), [Case(id="c", input="q")], "{input}", mock_provider)
        assert runner.run(run_id="fixed-id").run_id == "fixed-id"

    def test_concurrency_preserves_case_order(self, mock_provider: MockProvider) -> None:
        cases = [Case(id=f"c{i:02d}", input=f"q{i}") for i in range(12)]
        runner = SuiteRunner(self._suite(), cases, "{input}", mock_provider, concurrency=6)
        result = runner.run()
        assert [c.case_id for c in result.cases] == [c.id for c in cases]

    def test_concurrent_and_serial_runs_agree(self, mock_provider: MockProvider) -> None:
        cases = [Case(id=f"c{i}", input=f"question {i}") for i in range(8)]
        serial = SuiteRunner(
            self._suite(), cases, "{input}", MockProvider(ProviderConfig()), concurrency=1
        ).run()
        parallel = SuiteRunner(
            self._suite(), cases, "{input}", MockProvider(ProviderConfig()), concurrency=4
        ).run()
        assert [c.output for c in serial.cases] == [c.output for c in parallel.cases]
        assert serial.mean_score == pytest.approx(parallel.mean_score)

    def test_generation_failure_is_recorded_not_raised(self) -> None:
        """One broken case must not abort the whole run."""

        class FlakyProvider(Provider):
            kind = "flaky"

            def __init__(self) -> None:
                super().__init__(ProviderConfig(kind="mock", model="flaky"))

            def complete(self, prompt: str, system: str | None = None) -> Completion:
                if "boom" in prompt:
                    raise ProviderError("upstream exploded")
                return Completion(text="fine")

            def complete_json(
                self, prompt: str, schema: dict[str, Any], system: str | None = None
            ) -> tuple[dict[str, Any], Completion]:
                raise NotImplementedError

        cases = [Case(id="ok", input="all good"), Case(id="bad", input="boom")]
        runner = SuiteRunner(self._suite(), cases, "{input}", FlakyProvider(), concurrency=1)
        result = runner.run()
        by_id = result.case_map()
        assert by_id["ok"].error is None
        assert by_id["bad"].error is not None
        assert "upstream exploded" in by_id["bad"].error
        assert by_id["bad"].passed is False

    def test_case_passes_only_when_all_scorers_pass(self, mock_provider: MockProvider) -> None:
        suite = self._suite(
            scorers=[
                scorer_config("regex_match", name="always", pattern=r"\S"),
                scorer_config("regex_match", name="never", pattern="IMPOSSIBLE_XYZ"),
            ]
        )
        runner = SuiteRunner(suite, [Case(id="c", input="q")], "{input}", mock_provider)
        case = runner.run().cases[0]
        assert case.passed is False
        assert {s.scorer: s.verdict for s in case.scores} == {
            "always": Verdict.PASS,
            "never": Verdict.FAIL,
        }

    def test_weighted_score_respects_scorer_weights(self, mock_provider: MockProvider) -> None:
        suite = self._suite(
            scorers=[
                scorer_config("regex_match", name="pass", pattern=r"\S", weight=3.0),
                scorer_config("regex_match", name="fail", pattern="IMPOSSIBLE_XYZ", weight=1.0),
            ]
        )
        runner = SuiteRunner(suite, [Case(id="c", input="q")], "{input}", mock_provider)
        assert runner.run().cases[0].weighted_score == pytest.approx(0.75)


class TestRunSuiteFile:
    def test_runs_the_example_suite_offline(self, suite_v1: Path) -> None:
        result = run_suite_file(suite_v1)
        assert len(result.cases) == 6
        assert result.suite_name == "support-qa"
        assert result.target_version == "v1"

    def test_results_are_reproducible(self, suite_v1: Path) -> None:
        a = run_suite_file(suite_v1)
        b = run_suite_file(suite_v1)
        assert a.mean_score == pytest.approx(b.mean_score)
        assert [c.output for c in a.cases] == [c.output for c in b.cases]

    def test_limit_truncates_the_dataset(self, suite_v1: Path) -> None:
        assert len(run_suite_file(suite_v1, limit=2).cases) == 2

    def test_version_override_labels_the_run(self, suite_v1: Path) -> None:
        assert (
            run_suite_file(suite_v1, version_override="experiment-a").target_version
            == "experiment-a"
        )

    def test_prompt_override_changes_the_output(self, suite_v1: Path, examples_dir: Path) -> None:
        default = run_suite_file(suite_v1)
        overridden = run_suite_file(
            suite_v1, prompt_override=examples_dir / "prompts" / "support_v2.txt"
        )
        assert [c.output for c in default.cases] != [c.output for c in overridden.cases]

    def test_judge_repeat_override_records_samples(self, suite_v1: Path) -> None:
        result = run_suite_file(suite_v1, judge_repeat=3, limit=1)
        judge_scores = [
            s for s in result.cases[0].scores if s.scorer_type in {"faithfulness", "relevance"}
        ]
        assert judge_scores
        assert all(len(s.samples) == 3 for s in judge_scores)

    def test_the_ungrounded_case_is_caught_by_the_faithfulness_judge(self, suite_v1: Path) -> None:
        """The v1 prompt invents a student discount; the harness must notice."""
        result = run_suite_file(suite_v1)
        trap = result.case_map()["student-discount"]
        assert trap.passed is False
        faithfulness = trap.score_map()["faithfulness"]
        assert faithfulness.verdict is Verdict.FAIL

    def test_v2_prompt_fixes_the_ungrounded_case(self, suite_v2: Path) -> None:
        result = run_suite_file(suite_v2)
        trap = result.case_map()["student-discount"]
        assert trap.score_map()["faithfulness"].verdict is Verdict.PASS

    def test_extraction_suite_flags_non_json_output(self, examples_dir: Path) -> None:
        result = run_suite_file(examples_dir / "suites" / "extraction.yaml")
        by_id = result.case_map()
        assert by_id["order-1"].passed is True
        assert by_id["unparseable"].passed is False
