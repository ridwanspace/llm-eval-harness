"""Regression diffing between two runs.

This is the point of the whole harness. A single eval score is a vanity metric; what you
actually need before shipping a prompt change is "which specific cases did this make
worse, and by how much".

Classification uses a **tolerance band** rather than exact float comparison. LLM judges
are noisy: with ``judge_repeat`` sampling you routinely see +-0.05 movement on an
unchanged prompt. Calling that a regression trains people to ignore the tool. The default
tolerance is 0.02; raise it if your judge is noisier, and lower it for suites made
entirely of deterministic scorers, where exact comparison is safe.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .errors import DiffError
from .models import CaseDelta, DiffResult, RunResult

logger = logging.getLogger(__name__)

DEFAULT_TOLERANCE = 0.02

# Scores are built from binary floats, so a movement of *exactly* the tolerance can land
# a few ULPs outside it (0.80 -> 0.78 gives -0.020000000000000018). Comparing against a
# slightly relaxed bound keeps "moved by exactly the tolerance" classified as unchanged,
# which is what a user reading `--tolerance 0.02` expects.
_EPSILON = 1e-9


def load_run(path: str | Path) -> RunResult:
    """Read a persisted run JSON file."""
    run_path = Path(path).expanduser()
    if not run_path.is_file():
        raise DiffError(f"Run file not found: {run_path}")
    try:
        payload = json.loads(run_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DiffError(f"{run_path} is not valid JSON: {exc.msg}") from exc
    try:
        return RunResult.model_validate(payload)
    except ValueError as exc:
        raise DiffError(f"{run_path} is not a valid run result: {exc}") from exc


def save_run(run: RunResult, path: str | Path) -> Path:
    """Persist a run to JSON, creating parent directories as needed."""
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(run.model_dump_json(indent=2), encoding="utf-8")
    return out


def diff_runs(
    baseline: RunResult,
    candidate: RunResult,
    tolerance: float = DEFAULT_TOLERANCE,
) -> DiffResult:
    """Compare two runs case by case.

    Cases are matched on ``case_id``. Ids present in only one run are reported as
    ``added``/``removed`` rather than silently dropped, because a dataset that changed
    underneath you invalidates the comparison and you should be told.
    """
    if tolerance < 0:
        raise DiffError("tolerance must be non-negative.")
    if baseline.suite_name != candidate.suite_name:
        logger.warning(
            "comparing runs from different suites: %r vs %r",
            baseline.suite_name,
            candidate.suite_name,
        )

    base_cases = baseline.case_map()
    cand_cases = candidate.case_map()
    all_ids = sorted(set(base_cases) | set(cand_cases))
    if not all_ids:
        raise DiffError("Neither run contains any cases.")

    deltas: list[CaseDelta] = []
    for case_id in all_ids:
        base = base_cases.get(case_id)
        cand = cand_cases.get(case_id)

        if base is None and cand is not None:
            deltas.append(
                CaseDelta(
                    case_id=case_id,
                    candidate_score=cand.weighted_score,
                    candidate_passed=cand.passed,
                    status="added",
                )
            )
            continue
        if cand is None and base is not None:
            deltas.append(
                CaseDelta(
                    case_id=case_id,
                    baseline_score=base.weighted_score,
                    baseline_passed=base.passed,
                    status="removed",
                )
            )
            continue
        assert base is not None and cand is not None  # noqa: S101 - narrowing for mypy

        base_score = base.weighted_score
        cand_score = cand.weighted_score
        delta = cand_score - base_score
        bound = tolerance + _EPSILON
        if delta < -bound:
            status: str = "regressed"
        elif delta > bound:
            status = "improved"
        else:
            status = "unchanged"

        base_scores = base.score_map()
        cand_scores = cand.score_map()
        scorer_deltas = {
            name: cand_scores[name].score - base_scores[name].score
            for name in sorted(set(base_scores) & set(cand_scores))
        }

        deltas.append(
            CaseDelta(
                case_id=case_id,
                baseline_score=base_score,
                candidate_score=cand_score,
                delta=delta,
                status=status,  # type: ignore[arg-type]
                baseline_passed=base.passed,
                candidate_passed=cand.passed,
                scorer_deltas=scorer_deltas,
            )
        )

    base_means = baseline.scorer_means()
    cand_means = candidate.scorer_means()
    aggregate_scorer_deltas = {
        name: cand_means[name] - base_means[name]
        for name in sorted(set(base_means) & set(cand_means))
    }

    return DiffResult(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        baseline_label=_label(baseline),
        candidate_label=_label(candidate),
        baseline_mean=baseline.mean_score,
        candidate_mean=candidate.mean_score,
        baseline_pass_rate=baseline.pass_rate,
        candidate_pass_rate=candidate.pass_rate,
        scorer_deltas=aggregate_scorer_deltas,
        cases=deltas,
        tolerance=tolerance,
    )


def _label(run: RunResult) -> str:
    return f"{run.target_name}@{run.target_version}"


def gate(
    result: DiffResult,
    max_mean_drop: float = 0.0,
    max_regressions: int | None = None,
    fail_on_any_regression: bool = False,
) -> tuple[bool, list[str]]:
    """Apply CI pass/fail policy to a diff.

    Returns ``(ok, reasons)``. ``reasons`` is empty when the gate passes, and otherwise
    contains one human-readable line per violated rule - which is what the GitHub Action
    prints into the job summary.
    """
    reasons: list[str] = []

    drop = -result.mean_delta
    if drop > max_mean_drop:
        reasons.append(
            f"mean score dropped {drop:.3f} ({result.baseline_mean:.3f} -> "
            f"{result.candidate_mean:.3f}), allowed drop is {max_mean_drop:.3f}"
        )

    regressions = result.regressions
    if fail_on_any_regression and regressions:
        ids = ", ".join(c.case_id for c in regressions[:5])
        suffix = "..." if len(regressions) > 5 else ""
        reasons.append(f"{len(regressions)} case(s) regressed: {ids}{suffix}")
    elif max_regressions is not None and len(regressions) > max_regressions:
        reasons.append(
            f"{len(regressions)} case(s) regressed, allowed maximum is {max_regressions}"
        )

    return (not reasons), reasons
