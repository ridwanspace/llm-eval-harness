"""Diff engine and CI gate - the headline feature, so it gets the most tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_eval.diff import diff_runs, gate, load_run, save_run
from llm_eval.errors import DiffError
from llm_eval.models import CaseResult, RunResult, ScoreResult, Verdict


def make_run(
    run_id: str,
    version: str,
    case_scores: dict[str, float],
    scorer_name: str = "quality",
) -> RunResult:
    """Build a run where each case has a single scorer at the given score."""
    cases = [
        CaseResult(
            case_id=case_id,
            input=f"input for {case_id}",
            output=f"output for {case_id}",
            scores=[
                ScoreResult(
                    scorer=scorer_name,
                    scorer_type="rubric_judge",
                    score=score,
                    verdict=Verdict.PASS if score >= 0.7 else Verdict.FAIL,
                    threshold=0.7,
                )
            ],
        )
        for case_id, score in case_scores.items()
    ]
    return RunResult(
        run_id=run_id,
        suite_name="suite",
        target_name="target",
        target_version=version,
        provider="mock",
        model="mock-1",
        cases=cases,
    )


class TestClassification:
    def test_drop_beyond_tolerance_is_a_regression(self) -> None:
        base = make_run("r1", "v1", {"a": 1.0})
        cand = make_run("r2", "v2", {"a": 0.5})
        result = diff_runs(base, cand, tolerance=0.02)
        assert [c.status for c in result.cases] == ["regressed"]
        assert result.cases[0].delta == pytest.approx(-0.5)

    def test_rise_beyond_tolerance_is_an_improvement(self) -> None:
        result = diff_runs(make_run("r1", "v1", {"a": 0.4}), make_run("r2", "v2", {"a": 0.9}))
        assert result.cases[0].status == "improved"

    def test_movement_inside_tolerance_is_noise_not_a_regression(self) -> None:
        """Judge jitter must not be reported as a regression - the core design choice."""
        base = make_run("r1", "v1", {"a": 0.80})
        cand = make_run("r2", "v2", {"a": 0.79})
        result = diff_runs(base, cand, tolerance=0.02)
        assert result.cases[0].status == "unchanged"
        assert result.regressions == []

    def test_tolerance_boundary_is_inclusive_of_unchanged(self) -> None:
        base = make_run("r1", "v1", {"a": 0.80})
        cand = make_run("r2", "v2", {"a": 0.78})
        assert diff_runs(base, cand, tolerance=0.02).cases[0].status == "unchanged"

    def test_zero_tolerance_flags_any_movement(self) -> None:
        base = make_run("r1", "v1", {"a": 0.80})
        cand = make_run("r2", "v2", {"a": 0.79})
        assert diff_runs(base, cand, tolerance=0.0).cases[0].status == "regressed"

    def test_case_only_in_candidate_is_added(self) -> None:
        result = diff_runs(
            make_run("r1", "v1", {"a": 1.0}), make_run("r2", "v2", {"a": 1.0, "b": 1.0})
        )
        statuses = {c.case_id: c.status for c in result.cases}
        assert statuses == {"a": "unchanged", "b": "added"}

    def test_case_only_in_baseline_is_removed(self) -> None:
        result = diff_runs(
            make_run("r1", "v1", {"a": 1.0, "b": 1.0}), make_run("r2", "v2", {"a": 1.0})
        )
        statuses = {c.case_id: c.status for c in result.cases}
        assert statuses["b"] == "removed"

    def test_negative_tolerance_rejected(self) -> None:
        with pytest.raises(DiffError, match="non-negative"):
            diff_runs(
                make_run("r1", "v1", {"a": 1.0}), make_run("r2", "v2", {"a": 1.0}), tolerance=-0.1
            )

    def test_two_empty_runs_cannot_be_compared(self) -> None:
        empty_a = RunResult(
            run_id="a",
            suite_name="s",
            target_name="t",
            target_version="v1",
            provider="mock",
            model="m",
        )
        empty_b = RunResult(
            run_id="b",
            suite_name="s",
            target_name="t",
            target_version="v2",
            provider="mock",
            model="m",
        )
        with pytest.raises(DiffError, match="any cases"):
            diff_runs(empty_a, empty_b)


class TestAggregates:
    def test_mean_and_pass_rate_deltas(self) -> None:
        base = make_run("r1", "v1", {"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0})
        cand = make_run("r2", "v2", {"a": 1.0, "b": 1.0, "c": 0.0, "d": 0.0})
        result = diff_runs(base, cand)
        assert result.baseline_mean == pytest.approx(1.0)
        assert result.candidate_mean == pytest.approx(0.5)
        assert result.mean_delta == pytest.approx(-0.5)
        assert result.pass_rate_delta == pytest.approx(-0.5)

    def test_per_scorer_delta_is_reported(self) -> None:
        base = make_run("r1", "v1", {"a": 1.0, "b": 1.0}, scorer_name="faithfulness")
        cand = make_run("r2", "v2", {"a": 0.5, "b": 0.5}, scorer_name="faithfulness")
        result = diff_runs(base, cand)
        assert result.scorer_deltas["faithfulness"] == pytest.approx(-0.5)

    def test_labels_identify_the_prompt_versions(self) -> None:
        result = diff_runs(make_run("r1", "v1", {"a": 1.0}), make_run("r2", "v2", {"a": 1.0}))
        assert result.baseline_label == "target@v1"
        assert result.candidate_label == "target@v2"

    def test_mixed_result_counts_both_directions(self) -> None:
        base = make_run("r1", "v1", {"a": 1.0, "b": 0.2, "c": 0.5})
        cand = make_run("r2", "v2", {"a": 0.3, "b": 0.9, "c": 0.5})
        result = diff_runs(base, cand)
        assert len(result.regressions) == 1
        assert len(result.improvements) == 1
        assert result.regressions[0].case_id == "a"
        assert result.improvements[0].case_id == "b"


class TestGate:
    def test_passes_when_nothing_moved(self) -> None:
        result = diff_runs(make_run("r1", "v1", {"a": 1.0}), make_run("r2", "v2", {"a": 1.0}))
        ok, reasons = gate(result)
        assert ok
        assert reasons == []

    def test_fails_on_mean_drop_beyond_allowance(self) -> None:
        result = diff_runs(make_run("r1", "v1", {"a": 1.0}), make_run("r2", "v2", {"a": 0.5}))
        ok, reasons = gate(result, max_mean_drop=0.1)
        assert not ok
        assert "mean score dropped" in reasons[0]

    def test_tolerates_a_drop_within_allowance(self) -> None:
        result = diff_runs(make_run("r1", "v1", {"a": 1.0}), make_run("r2", "v2", {"a": 0.95}))
        ok, _ = gate(result, max_mean_drop=0.1)
        assert ok

    def test_improvement_never_fails_the_gate(self) -> None:
        result = diff_runs(make_run("r1", "v1", {"a": 0.5}), make_run("r2", "v2", {"a": 1.0}))
        ok, _ = gate(result)
        assert ok

    def test_fail_on_any_regression_catches_a_single_case(self) -> None:
        """A prompt change can lift the mean while breaking one important case."""
        base = make_run("r1", "v1", {"a": 1.0, "b": 0.0, "c": 0.0})
        cand = make_run("r2", "v2", {"a": 0.5, "b": 1.0, "c": 1.0})
        result = diff_runs(base, cand)
        assert result.mean_delta > 0
        ok_default, _ = gate(result, max_mean_drop=0.0)
        assert ok_default
        ok_strict, reasons = gate(result, fail_on_any_regression=True)
        assert not ok_strict
        assert "1 case(s) regressed" in reasons[0]

    def test_max_regressions_allows_a_budget(self) -> None:
        base = make_run("r1", "v1", {"a": 1.0, "b": 1.0, "c": 1.0})
        cand = make_run("r2", "v2", {"a": 0.2, "b": 0.2, "c": 1.0})
        result = diff_runs(base, cand)
        assert not gate(result, max_mean_drop=1.0, max_regressions=1)[0]
        assert gate(result, max_mean_drop=1.0, max_regressions=2)[0]

    def test_multiple_violations_are_all_reported(self) -> None:
        base = make_run("r1", "v1", {"a": 1.0, "b": 1.0})
        cand = make_run("r2", "v2", {"a": 0.0, "b": 0.0})
        ok, reasons = gate(diff_runs(base, cand), max_mean_drop=0.1, fail_on_any_regression=True)
        assert not ok
        assert len(reasons) == 2


class TestPersistence:
    def test_round_trip_preserves_scores(self, tmp_path: Path) -> None:
        run = make_run("r1", "v1", {"a": 0.75, "b": 1.0})
        path = save_run(run, tmp_path / "nested" / "run.json")
        assert path.is_file()
        loaded = load_run(path)
        assert loaded.run_id == run.run_id
        assert loaded.mean_score == pytest.approx(run.mean_score)
        assert [c.case_id for c in loaded.cases] == ["a", "b"]

    def test_diff_of_reloaded_runs_matches_in_memory_diff(self, tmp_path: Path) -> None:
        base = make_run("r1", "v1", {"a": 1.0, "b": 0.8})
        cand = make_run("r2", "v2", {"a": 0.4, "b": 0.8})
        in_memory = diff_runs(base, cand)
        reloaded = diff_runs(
            load_run(save_run(base, tmp_path / "b.json")),
            load_run(save_run(cand, tmp_path / "c.json")),
        )
        assert reloaded.mean_delta == pytest.approx(in_memory.mean_delta)
        assert [c.status for c in reloaded.cases] == [c.status for c in in_memory.cases]

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(DiffError, match="not found"):
            load_run(tmp_path / "nope.json")

    def test_malformed_json_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.json"
        bad.write_text("{not json", encoding="utf-8")
        with pytest.raises(DiffError, match="not valid JSON"):
            load_run(bad)

    def test_wrong_shape_raises(self, tmp_path: Path) -> None:
        bad = tmp_path / "wrong.json"
        bad.write_text('{"hello": "world"}', encoding="utf-8")
        with pytest.raises(DiffError, match="not a valid run result"):
            load_run(bad)
