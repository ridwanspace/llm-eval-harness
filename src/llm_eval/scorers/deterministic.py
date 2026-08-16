"""Deterministic scorers.

These need no model call, so they are free, instant, and perfectly repeatable. Reach for
them first: an LLM judge that could have been a regex is wasted money and added variance.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from jsonschema import Draft202012Validator, SchemaError
from jsonschema import ValidationError as JSONSchemaValidationError

from ..errors import ScorerError
from .base import Scorer, ScoringContext, register

logger = logging.getLogger(__name__)


def _normalize(text: str, *, ignore_case: bool, strip: bool) -> str:
    if strip:
        text = text.strip()
    if ignore_case:
        text = text.lower()
    return text


@register("exact_match")
class ExactMatchScorer(Scorer):
    """1.0 when the output equals the case's ``expected_output``, else 0.0.

    Options: ``ignore_case`` (default true), ``strip`` (default true).
    """

    default_threshold = 1.0

    def score(self, ctx: ScoringContext) -> tuple[float, str | None]:
        expected = ctx.case.expected_output
        if expected is None:
            raise ScorerError(
                f"Case {ctx.case.id!r} has no expected_output, required by scorer {self.name!r}."
            )
        ignore_case = bool(self.option("ignore_case", True))
        strip = bool(self.option("strip", True))
        got = _normalize(ctx.output, ignore_case=ignore_case, strip=strip)
        want = _normalize(expected, ignore_case=ignore_case, strip=strip)
        if got == want:
            return 1.0, None
        return 0.0, f"expected {want[:120]!r}, got {got[:120]!r}"


@register("regex_match")
class RegexMatchScorer(Scorer):
    """1.0 when ``pattern`` is found in the output.

    Options: ``pattern`` (required), ``flags`` (list of ``i``/``m``/``s``),
    ``negate`` (pass when the pattern is *absent*).
    """

    default_threshold = 1.0

    def validate_options(self) -> None:
        pattern = self.option("pattern", required=True)
        flags = self._flags()
        try:
            self._regex = re.compile(str(pattern), flags)
        except re.error as exc:
            raise ScorerError(f"Scorer {self.name!r} has an invalid regex: {exc}") from exc

    def _flags(self) -> int:
        mapping = {"i": re.IGNORECASE, "m": re.MULTILINE, "s": re.DOTALL}
        flags = 0
        raw = self.option("flags", [])
        if isinstance(raw, str):
            raw = list(raw)
        for flag in raw or []:
            key = str(flag).lower()
            if key not in mapping:
                raise ScorerError(
                    f"Scorer {self.name!r}: unknown regex flag {flag!r}. Use i, m, or s."
                )
            flags |= mapping[key]
        return flags

    def score(self, ctx: ScoringContext) -> tuple[float, str | None]:
        found = self._regex.search(ctx.output) is not None
        negate = bool(self.option("negate", False))
        ok = (not found) if negate else found
        if ok:
            return 1.0, None
        verb = "matched (negated)" if negate else "did not match"
        return 0.0, f"pattern {self._regex.pattern!r} {verb}"


@register("contains_all")
class ContainsAllScorer(Scorer):
    """Fraction of required substrings present in the output.

    Options: ``values`` (required list), ``ignore_case`` (default true).
    Partial credit makes this useful as a graded scorer, not just a gate.
    """

    default_threshold = 1.0

    def validate_options(self) -> None:
        values = self.option("values", required=True)
        if not isinstance(values, list) or not values:
            raise ScorerError(f"Scorer {self.name!r}: 'values' must be a non-empty list.")

    def score(self, ctx: ScoringContext) -> tuple[float, str | None]:
        ignore_case = bool(self.option("ignore_case", True))
        values = [str(v) for v in self.option("values")]
        haystack = ctx.output.lower() if ignore_case else ctx.output
        missing = [v for v in values if (v.lower() if ignore_case else v) not in haystack]
        score = (len(values) - len(missing)) / len(values)
        if missing:
            return score, f"missing: {', '.join(repr(m) for m in missing)}"
        return score, None


@register("json_schema_valid")
class JSONSchemaScorer(Scorer):
    """1.0 when the output parses as JSON and validates against ``schema``.

    Options: ``schema`` (required, inline JSON Schema), ``allow_fenced`` (default true -
    tolerate ```` ```json ```` fences, which chat models add unprompted).
    """

    default_threshold = 1.0

    def validate_options(self) -> None:
        schema = self.option("schema", required=True)
        if not isinstance(schema, dict):
            raise ScorerError(f"Scorer {self.name!r}: 'schema' must be a mapping.")
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError as exc:
            raise ScorerError(f"Scorer {self.name!r} has an invalid JSON Schema: {exc}") from exc
        self._validator = Draft202012Validator(schema)

    def score(self, ctx: ScoringContext) -> tuple[float, str | None]:
        text = ctx.output.strip()
        if self.option("allow_fenced", True):
            text = _strip_fence(text)
        try:
            payload: Any = json.loads(text)
        except json.JSONDecodeError as exc:
            return 0.0, f"output is not valid JSON: {exc.msg} (at char {exc.pos})"
        try:
            self._validator.validate(payload)
        except JSONSchemaValidationError as exc:
            path = "/".join(str(p) for p in exc.absolute_path) or "<root>"
            return 0.0, f"schema violation at {path}: {exc.message}"
        return 1.0, None


_FENCE_RE = re.compile(r"^```(?:json)?\s*(.*?)\s*```$", re.DOTALL | re.IGNORECASE)


def _strip_fence(text: str) -> str:
    match = _FENCE_RE.match(text.strip())
    return match.group(1) if match else text


@register("latency_budget")
class LatencyBudgetScorer(Scorer):
    """1.0 when generation latency is within ``max_ms``.

    Options: ``max_ms`` (required). With ``graded: true`` the score decays linearly from
    1.0 at ``max_ms`` down to 0.0 at twice the budget, instead of being a hard gate.

    Note: this measures wall-clock latency of the harness's own request, so it includes
    network time from wherever you run it. It is a budget check, not a benchmark.
    """

    default_threshold = 1.0

    def validate_options(self) -> None:
        max_ms = self.option("max_ms", required=True)
        try:
            self._max_ms = float(max_ms)
        except (TypeError, ValueError) as exc:
            raise ScorerError(f"Scorer {self.name!r}: 'max_ms' must be a number.") from exc
        if self._max_ms <= 0:
            raise ScorerError(f"Scorer {self.name!r}: 'max_ms' must be positive.")

    def score(self, ctx: ScoringContext) -> tuple[float, str | None]:
        actual = ctx.latency_ms
        if actual <= self._max_ms:
            return 1.0, f"{actual:.0f}ms within {self._max_ms:.0f}ms budget"
        if self.option("graded", False):
            overshoot = (actual - self._max_ms) / self._max_ms
            return max(0.0, 1.0 - overshoot), f"{actual:.0f}ms over {self._max_ms:.0f}ms budget"
        return 0.0, f"{actual:.0f}ms exceeds {self._max_ms:.0f}ms budget"


@register("cost_budget")
class CostBudgetScorer(Scorer):
    """1.0 when the generation's cost is within ``max_usd``.

    Options: ``max_usd`` (required), ``graded`` (as above). Cost is whatever the provider
    reported; providers that cannot price a request report 0.0 rather than guessing, so
    this scorer trivially passes for them.
    """

    default_threshold = 1.0

    def validate_options(self) -> None:
        max_usd = self.option("max_usd", required=True)
        try:
            self._max_usd = float(max_usd)
        except (TypeError, ValueError) as exc:
            raise ScorerError(f"Scorer {self.name!r}: 'max_usd' must be a number.") from exc
        if self._max_usd <= 0:
            raise ScorerError(f"Scorer {self.name!r}: 'max_usd' must be positive.")

    def score(self, ctx: ScoringContext) -> tuple[float, str | None]:
        actual = ctx.cost_usd
        if actual <= self._max_usd:
            return 1.0, f"${actual:.6f} within ${self._max_usd:.6f} budget"
        if self.option("graded", False):
            overshoot = (actual - self._max_usd) / self._max_usd
            return max(0.0, 1.0 - overshoot), f"${actual:.6f} over ${self._max_usd:.6f} budget"
        return 0.0, f"${actual:.6f} exceeds ${self._max_usd:.6f} budget"
