"""Report rendering. The self-containment assertions are the load-bearing ones."""

from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

from rich.console import Console

from llm_eval.diff import diff_runs
from llm_eval.models import CaseResult, DiffResult, RunResult, ScoreResult, Usage, Verdict
from llm_eval.reporters import (
    print_diff,
    print_run,
    render_diff_html,
    render_run_html,
    write_diff_report,
    write_run_report,
)
from llm_eval.reporters.terminal import _wrap_header

EXTERNAL_REF = re.compile(
    r"""(src|href)\s*=\s*["']https?://|@import|cdn\.|fonts\.googleapis|unpkg\.com|jsdelivr""",
    re.IGNORECASE,
)


def sample_run(run_id: str = "r1", version: str = "v1", score: float = 0.8) -> RunResult:
    return RunResult(
        run_id=run_id,
        suite_name="support-qa",
        target_name="bot",
        target_version=version,
        provider="mock",
        model="mock-1",
        cases=[
            CaseResult(
                case_id="good",
                input="What is the refund window?",
                output="30 days from delivery.",
                latency_ms=120.0,
                usage=Usage(prompt_tokens=20, completion_tokens=8, cost_usd=0.00001),
                scores=[
                    ScoreResult(
                        scorer="faithfulness",
                        scorer_type="faithfulness",
                        score=score,
                        verdict=Verdict.PASS,
                        threshold=0.7,
                        reasoning="Supported by the context.",
                        samples=[score, score - 0.05, score + 0.05],
                    )
                ],
            ),
            CaseResult(
                case_id="bad",
                input="Is there a student discount?",
                output="Students get 60% off forever.",
                latency_ms=90.0,
                scores=[
                    ScoreResult(
                        scorer="faithfulness",
                        scorer_type="faithfulness",
                        score=0.0,
                        verdict=Verdict.FAIL,
                        threshold=0.7,
                        reasoning="Unsupported by the context.",
                    )
                ],
            ),
            CaseResult(
                case_id="broken",
                input="<script>alert('xss')</script>",
                output="",
                error="ProviderError: upstream exploded",
            ),
        ],
    )


class TestRunHTML:
    def test_contains_no_external_references(self) -> None:
        assert EXTERNAL_REF.search(render_run_html(sample_run())) is None

    def test_inlines_its_own_styles(self) -> None:
        html = render_run_html(sample_run())
        assert "<style>" in html
        assert "<link" not in html

    def test_includes_headline_numbers_and_case_detail(self) -> None:
        html = render_run_html(sample_run())
        assert "support-qa" in html
        assert "bot@v1" in html or ("bot" in html and "v1" in html)
        assert "good" in html
        assert "Students get 60% off forever." in html
        assert "Unsupported by the context." in html

    def test_reports_judge_sample_spread(self) -> None:
        assert "spread=" in render_run_html(sample_run())

    def test_escapes_html_in_model_output(self) -> None:
        """Model output is untrusted text and must never become live markup."""
        html = render_run_html(sample_run())
        assert "<script>alert('xss')</script>" not in html
        assert "&lt;script&gt;" in html

    def test_surfaces_case_errors(self) -> None:
        assert "upstream exploded" in render_run_html(sample_run())

    def test_writes_a_file(self, tmp_path: Path) -> None:
        path = write_run_report(sample_run(), tmp_path / "nested" / "report.html")
        assert path.is_file()
        content = path.read_text(encoding="utf-8")
        assert content.startswith("<!doctype html>")
        assert EXTERNAL_REF.search(content) is None


class TestDiffHTML:
    def _diff(self) -> DiffResult:
        return diff_runs(sample_run("r1", "v1", 0.9), sample_run("r2", "v2", 0.4))

    def test_contains_no_external_references(self) -> None:
        assert EXTERNAL_REF.search(render_diff_html(self._diff())) is None

    def test_shows_both_versions_and_the_delta(self) -> None:
        html = render_diff_html(self._diff())
        assert "bot@v1" in html
        assert "bot@v2" in html
        assert "regressed" in html

    def test_writes_a_file(self, tmp_path: Path) -> None:
        path = write_diff_report(self._diff(), tmp_path / "diff.html")
        assert path.is_file()
        assert path.read_text(encoding="utf-8").startswith("<!doctype html>")


class TestTerminal:
    def _render(self, fn: Callable[..., None], *args: Any) -> str:
        console = Console(record=True, width=140, force_terminal=False)
        fn(*args, console)
        return console.export_text()

    def test_run_table_lists_cases_and_summary(self) -> None:
        output = self._render(print_run, sample_run())
        assert "good" in output
        assert "bad" in output
        assert "mean score" in output
        assert "pass rate" in output

    def test_long_scorer_names_are_not_truncated(self) -> None:
        """rich abbreviates narrow columns to "fait…"; headers must stay readable."""
        output = self._render(print_run, sample_run())
        assert "…" not in output
        # The name may be wrapped across lines, so check its fragments survive.
        assert "faith" in output

    def test_header_wrapping_splits_on_underscores(self) -> None:
        # Underscore-separated names break on their own word boundaries.
        assert _wrap_header("no_empty_answer") == "no\nempty\nanswer"
        # Names that already fit are left alone.
        assert _wrap_header("cost") == "cost"
        assert _wrap_header("relevance") == "relevance"
        # A lone over-long token is split, and no character is ever dropped.
        assert _wrap_header("faithfulness").replace("\n", "") == "faithfulness"
        assert "\n" in _wrap_header("faithfulness")

    def test_verbose_run_shows_failure_reasons(self) -> None:
        console = Console(record=True, width=140, force_terminal=False)
        print_run(sample_run(), console, verbose=True)
        output = console.export_text()
        assert "failing cases" in output
        assert "Unsupported by the context." in output

    def test_diff_reports_regressions(self) -> None:
        result = diff_runs(sample_run("r1", "v1", 0.9), sample_run("r2", "v2", 0.4))
        output = self._render(print_diff, result)
        assert "regressed" in output
        assert "good" in output

    def test_identical_runs_report_no_change(self) -> None:
        result = diff_runs(sample_run("r1", "v1", 0.8), sample_run("r2", "v2", 0.8))
        output = self._render(print_diff, result)
        assert "no cases changed" in output
