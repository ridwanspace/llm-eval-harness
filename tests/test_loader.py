"""Suite YAML, dataset, and prompt loading."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_eval.errors import ConfigError
from llm_eval.loader import load_dataset, load_prompt, load_suite

VALID_SUITE = """
name: demo
dataset:
  path: data.jsonl
target:
  name: bot
  version: v1
  prompt: "Answer: {input}"
scorers:
  - type: exact_match
"""


def write(tmp_path: Path, name: str, content: str) -> Path:
    path = tmp_path / name
    path.write_text(content, encoding="utf-8")
    return path


class TestSuiteLoading:
    def test_loads_a_valid_suite(self, tmp_path: Path) -> None:
        suite, base_dir = load_suite(write(tmp_path, "s.yaml", VALID_SUITE))
        assert suite.name == "demo"
        assert suite.target.version == "v1"
        assert len(suite.scorers) == 1
        assert base_dir == tmp_path

    def test_example_suites_are_valid(self, suite_v1: Path, suite_v2: Path) -> None:
        for path in (suite_v1, suite_v2):
            suite, _ = load_suite(path)
            assert suite.name == "support-qa"
            assert suite.scorers

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="not found"):
            load_suite(tmp_path / "nope.yaml")

    def test_invalid_yaml_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="not valid YAML"):
            load_suite(write(tmp_path, "s.yaml", "name: [unclosed"))

    def test_non_mapping_top_level_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="mapping"):
            load_suite(write(tmp_path, "s.yaml", "- just\n- a list"))

    def test_missing_required_field_names_the_field(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="dataset"):
            load_suite(
                write(
                    tmp_path,
                    "s.yaml",
                    "name: demo\ntarget:\n  prompt: x\nscorers:\n  - type: exact_match\n",
                )
            )

    def test_empty_scorer_list_rejected(self, tmp_path: Path) -> None:
        bad = VALID_SUITE.replace("scorers:\n  - type: exact_match\n", "scorers: []\n")
        with pytest.raises(ConfigError, match="scorers"):
            load_suite(write(tmp_path, "s.yaml", bad))

    def test_both_prompt_and_prompt_file_rejected(self, tmp_path: Path) -> None:
        bad = VALID_SUITE.replace('prompt: "Answer: {input}"', 'prompt: "x"\n  prompt_file: p.txt')
        with pytest.raises(ConfigError, match="exactly one"):
            load_suite(write(tmp_path, "s.yaml", bad))

    def test_neither_prompt_nor_prompt_file_rejected(self, tmp_path: Path) -> None:
        bad = VALID_SUITE.replace('  prompt: "Answer: {input}"\n', "")
        with pytest.raises(ConfigError, match="exactly one"):
            load_suite(write(tmp_path, "s.yaml", bad))

    def test_unknown_top_level_key_rejected(self, tmp_path: Path) -> None:
        """extra='forbid' catches typos in suite files instead of ignoring them."""
        with pytest.raises(ConfigError):
            load_suite(write(tmp_path, "s.yaml", VALID_SUITE + "\nscorerz: []\n"))

    def test_judge_defaults_to_the_target_provider(self, tmp_path: Path) -> None:
        suite, _ = load_suite(write(tmp_path, "s.yaml", VALID_SUITE))
        assert suite.judge is None
        assert suite.judge_provider == suite.target.provider


class TestDatasetLoading:
    def test_loads_jsonl(self, tmp_path: Path) -> None:
        path = write(
            tmp_path,
            "d.jsonl",
            '{"id": "a", "input": "q1"}\n{"id": "b", "input": "q2", "context": ["c"]}\n',
        )
        cases = load_dataset(path)
        assert [c.id for c in cases] == ["a", "b"]
        assert cases[1].context == ["c"]

    def test_skips_blank_and_comment_lines(self, tmp_path: Path) -> None:
        path = write(tmp_path, "d.jsonl", '# a comment\n\n{"id": "a", "input": "q"}\n\n')
        assert len(load_dataset(path)) == 1

    def test_generates_ids_when_absent(self, tmp_path: Path) -> None:
        path = write(tmp_path, "d.jsonl", '{"input": "q1"}\n{"input": "q2"}\n')
        assert [c.id for c in load_dataset(path)] == ["case-001", "case-002"]

    def test_limit_truncates(self, tmp_path: Path) -> None:
        lines = "".join(f'{{"id": "c{i}", "input": "q"}}\n' for i in range(10))
        assert len(load_dataset(write(tmp_path, "d.jsonl", lines), limit=3)) == 3

    def test_relative_path_resolves_against_the_suite_dir(self, tmp_path: Path) -> None:
        nested = tmp_path / "sub"
        nested.mkdir()
        (nested / "d.jsonl").write_text('{"id": "a", "input": "q"}\n', encoding="utf-8")
        assert len(load_dataset("d.jsonl", base_dir=nested)) == 1

    def test_duplicate_ids_rejected(self, tmp_path: Path) -> None:
        path = write(tmp_path, "d.jsonl", '{"id": "a", "input": "q"}\n{"id": "a", "input": "r"}\n')
        with pytest.raises(ConfigError, match="duplicate case id"):
            load_dataset(path)

    def test_malformed_line_reports_the_line_number(self, tmp_path: Path) -> None:
        path = write(tmp_path, "d.jsonl", '{"id": "a", "input": "q"}\n{oops\n')
        with pytest.raises(ConfigError, match=r"d\.jsonl:2"):
            load_dataset(path)

    def test_unknown_case_field_rejected(self, tmp_path: Path) -> None:
        path = write(tmp_path, "d.jsonl", '{"id": "a", "input": "q", "expected": "typo"}\n')
        with pytest.raises(ConfigError, match="not a valid case"):
            load_dataset(path)

    def test_empty_dataset_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="no cases"):
            load_dataset(write(tmp_path, "d.jsonl", "# only a comment\n"))

    def test_missing_dataset_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="not found"):
            load_dataset(tmp_path / "nope.jsonl")

    def test_example_dataset_loads(self, examples_dir: Path) -> None:
        cases = load_dataset(examples_dir / "datasets" / "support_qa.jsonl")
        assert len(cases) == 6
        assert all(c.context for c in cases)


class TestPromptLoading:
    def test_inline_prompt_wins(self, tmp_path: Path) -> None:
        assert load_prompt(tmp_path, "inline {input}", None) == "inline {input}"

    def test_reads_prompt_file(self, tmp_path: Path) -> None:
        write(tmp_path, "p.txt", "from file {input}")
        assert load_prompt(tmp_path, None, "p.txt") == "from file {input}"

    def test_missing_prompt_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="not found"):
            load_prompt(tmp_path, None, "nope.txt")

    def test_neither_source_raises(self, tmp_path: Path) -> None:
        with pytest.raises(ConfigError, match="neither"):
            load_prompt(tmp_path, None, None)
