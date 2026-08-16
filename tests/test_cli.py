"""CLI behaviour, including the exit codes CI depends on."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from llm_eval.cli import EXIT_CONFIG_ERROR, EXIT_GATE_FAILED, EXIT_OK, app

runner = CliRunner()


class TestListAndVersion:
    def test_list_shows_scorers_and_providers(self) -> None:
        result = runner.invoke(app, ["list"])
        assert result.exit_code == EXIT_OK
        assert "faithfulness" in result.stdout
        assert "json_schema_valid" in result.stdout
        assert "mock" in result.stdout

    def test_version_prints_a_version(self) -> None:
        result = runner.invoke(app, ["version"])
        assert result.exit_code == EXIT_OK
        assert "llm-eval-harness" in result.stdout


class TestRun:
    def test_runs_a_suite_offline(self, suite_v1: Path) -> None:
        result = runner.invoke(app, ["run", str(suite_v1)])
        assert result.exit_code == EXIT_OK
        assert "support-qa" in result.stdout
        assert "mean score" in result.stdout

    def test_writes_a_run_artifact(self, suite_v1: Path, tmp_path: Path) -> None:
        out = tmp_path / "run.json"
        result = runner.invoke(app, ["run", str(suite_v1), "-o", str(out)])
        assert result.exit_code == EXIT_OK
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["suite_name"] == "support-qa"
        assert len(payload["cases"]) == 6

    def test_writes_an_html_report(self, suite_v1: Path, tmp_path: Path) -> None:
        html = tmp_path / "report.html"
        result = runner.invoke(app, ["run", str(suite_v1), "--html", str(html)])
        assert result.exit_code == EXIT_OK
        assert html.read_text(encoding="utf-8").startswith("<!doctype html>")

    def test_limit_flag(self, suite_v1: Path, tmp_path: Path) -> None:
        out = tmp_path / "run.json"
        runner.invoke(app, ["run", str(suite_v1), "-n", "2", "-o", str(out)])
        assert len(json.loads(out.read_text(encoding="utf-8"))["cases"]) == 2

    def test_version_flag_labels_the_run(self, suite_v1: Path, tmp_path: Path) -> None:
        out = tmp_path / "run.json"
        runner.invoke(app, ["run", str(suite_v1), "-V", "candidate-x", "-o", str(out)])
        assert json.loads(out.read_text(encoding="utf-8"))["target_version"] == "candidate-x"

    def test_missing_suite_exits_with_config_error(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["run", str(tmp_path / "nope.yaml")])
        assert result.exit_code == EXIT_CONFIG_ERROR

    def test_malformed_suite_exits_with_config_error(self, tmp_path: Path) -> None:
        bad = tmp_path / "bad.yaml"
        bad.write_text("name: [unclosed", encoding="utf-8")
        assert runner.invoke(app, ["run", str(bad)]).exit_code == EXIT_CONFIG_ERROR


class TestDiff:
    def _run_pair(self, suite_v1: Path, suite_v2: Path, tmp_path: Path) -> tuple[Path, Path]:
        base = tmp_path / "v1.json"
        cand = tmp_path / "v2.json"
        assert runner.invoke(app, ["run", str(suite_v1), "-o", str(base)]).exit_code == EXIT_OK
        assert runner.invoke(app, ["run", str(suite_v2), "-o", str(cand)]).exit_code == EXIT_OK
        return base, cand

    def test_identical_runs_pass_the_gate(self, suite_v1: Path, tmp_path: Path) -> None:
        out = tmp_path / "run.json"
        runner.invoke(app, ["run", str(suite_v1), "-o", str(out)])
        result = runner.invoke(app, ["diff", str(out), str(out)])
        assert result.exit_code == EXIT_OK
        assert "gate passed" in result.stdout

    def test_regression_fails_the_gate_with_exit_1(
        self, suite_v1: Path, suite_v2: Path, tmp_path: Path
    ) -> None:
        """This exit code is what makes the GitHub Action able to block a PR."""
        base, cand = self._run_pair(suite_v1, suite_v2, tmp_path)
        result = runner.invoke(app, ["diff", str(base), str(cand)])
        assert result.exit_code == EXIT_GATE_FAILED
        assert "gate failed" in result.stdout

    def test_generous_allowance_lets_the_same_diff_pass(
        self, suite_v1: Path, suite_v2: Path, tmp_path: Path
    ) -> None:
        base, cand = self._run_pair(suite_v1, suite_v2, tmp_path)
        result = runner.invoke(app, ["diff", str(base), str(cand), "--max-mean-drop", "0.5"])
        assert result.exit_code == EXIT_OK

    def test_fail_on_any_regression_is_stricter(
        self, suite_v1: Path, suite_v2: Path, tmp_path: Path
    ) -> None:
        base, cand = self._run_pair(suite_v1, suite_v2, tmp_path)
        result = runner.invoke(
            app,
            ["diff", str(base), str(cand), "--max-mean-drop", "1.0", "--fail-on-any-regression"],
        )
        assert result.exit_code == EXIT_GATE_FAILED

    def test_writes_diff_artifacts(self, suite_v1: Path, suite_v2: Path, tmp_path: Path) -> None:
        base, cand = self._run_pair(suite_v1, suite_v2, tmp_path)
        html = tmp_path / "diff.html"
        out = tmp_path / "diff.json"
        runner.invoke(app, ["diff", str(base), str(cand), "--html", str(html), "-o", str(out)])
        assert html.read_text(encoding="utf-8").startswith("<!doctype html>")
        payload = json.loads(out.read_text(encoding="utf-8"))
        assert payload["baseline_label"] == "support-bot@v1"
        assert payload["candidate_label"] == "support-bot@v2"

    def test_missing_run_file_exits_with_config_error(self, tmp_path: Path) -> None:
        result = runner.invoke(app, ["diff", str(tmp_path / "a.json"), str(tmp_path / "b.json")])
        assert result.exit_code == EXIT_CONFIG_ERROR
