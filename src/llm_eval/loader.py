"""Loading suites, datasets, and prompt files from disk.

All relative paths inside a suite YAML resolve against the suite file's own directory,
not the process working directory. That means a suite can be run from anywhere and
still find its dataset - a small thing that removes a whole class of CI confusion.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import yaml
from pydantic import ValidationError

from .errors import ConfigError
from .models import Case, SuiteConfig

logger = logging.getLogger(__name__)


def load_suite(path: str | Path) -> tuple[SuiteConfig, Path]:
    """Parse a suite YAML file. Returns ``(suite, base_dir)``."""
    suite_path = Path(path).expanduser()
    if not suite_path.is_file():
        raise ConfigError(f"Suite file not found: {suite_path}")
    try:
        raw = yaml.safe_load(suite_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{suite_path} is not valid YAML: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"{suite_path} must contain a YAML mapping at the top level.")
    try:
        suite = SuiteConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"{suite_path} is not a valid suite:\n{_format_errors(exc)}") from exc
    return suite, suite_path.parent


def _format_errors(exc: ValidationError) -> str:
    lines = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"]) or "<root>"
        lines.append(f"  - {loc}: {err['msg']}")
    return "\n".join(lines)


def load_dataset(
    path: str | Path, base_dir: Path | None = None, limit: int | None = None
) -> list[Case]:
    """Read a JSONL golden dataset into :class:`Case` objects.

    One JSON object per line; blank lines and ``#`` comment lines are skipped. Cases
    without an ``id`` get a positional one so small ad-hoc datasets stay ergonomic.
    """
    dataset_path = _resolve(path, base_dir)
    if not dataset_path.is_file():
        raise ConfigError(f"Dataset file not found: {dataset_path}")

    cases: list[Case] = []
    seen: set[str] = set()
    for lineno, line in enumerate(dataset_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ConfigError(f"{dataset_path}:{lineno} is not valid JSON: {exc.msg}") from exc
        if not isinstance(payload, dict):
            raise ConfigError(f"{dataset_path}:{lineno} must be a JSON object.")
        payload.setdefault("id", f"case-{len(cases) + 1:03d}")
        try:
            case = Case.model_validate(payload)
        except ValidationError as exc:
            raise ConfigError(
                f"{dataset_path}:{lineno} is not a valid case:\n{_format_errors(exc)}"
            ) from exc
        if case.id in seen:
            raise ConfigError(f"{dataset_path}:{lineno} duplicate case id {case.id!r}.")
        seen.add(case.id)
        cases.append(case)

    if not cases:
        raise ConfigError(f"{dataset_path} contains no cases.")
    if limit is not None and limit > 0:
        cases = cases[:limit]
    logger.debug("loaded %d cases from %s", len(cases), dataset_path)
    return cases


def load_prompt(suite_dir: Path, prompt: str | None, prompt_file: str | None) -> str:
    """Return the prompt template, from either the inline string or a file."""
    if prompt is not None:
        return prompt
    if prompt_file is None:
        raise ConfigError("Target defines neither 'prompt' nor 'prompt_file'.")
    resolved = _resolve(prompt_file, suite_dir)
    if not resolved.is_file():
        raise ConfigError(f"Prompt file not found: {resolved}")
    return resolved.read_text(encoding="utf-8")


def _resolve(path: str | Path, base_dir: Path | None) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute() or base_dir is None:
        return candidate
    return (base_dir / candidate).resolve()
