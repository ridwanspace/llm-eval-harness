"""Deterministic offline provider.

This exists so the entire repository - quickstart, demo, and test-suite - runs with no
API keys and no network. It is not a simulator of any real model; it is a fixture that
behaves *consistently* so that scorers, the diff engine, and the reporters can be
exercised end-to-end and asserted against.

Determinism contract
--------------------
``complete()`` is a pure function of ``(prompt, system, model, seed)``. The same inputs
always yield the same output, in this process and in any other. That is what makes the
regression-diff demo meaningful: two prompt versions differ *only* because the prompt
text differs, never because of sampling noise.

Behaviour is driven by :data:`RESPONSES`, an ordered list of (trigger substring,
response) pairs matched against the rendered prompt. Anything unmatched falls through to
a deterministic pseudo-random sentence, so unknown inputs still produce stable output.

The mock is also *prompt-sensitive*: when the system or user prompt contains a grounding
instruction (see ``MockProvider.GROUNDING_MARKERS``) it switches to
:data:`TERSE_OVERRIDES`, answering more briefly and declining to invent facts the context
does not contain. That is what lets the offline A/B demo produce a real, non-trivial diff
between two prompt versions rather than a scripted one.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
from typing import Any

from ..errors import ProviderError
from ..models import ProviderConfig, Usage
from .base import Completion, Provider

logger = logging.getLogger(__name__)

# Ordered (trigger, response) pairs. First trigger found in the prompt wins.
# Triggers are lowercase; matching is case-insensitive.
RESPONSES: list[tuple[str, str]] = [
    (
        "refund window",
        "Our refund window is 30 days from the delivery date. "
        "Contact support@example.com to start a return.",
    ),
    (
        "business hours",
        "Support is available Monday to Friday, 9am to 6pm Pacific Time.",
    ),
    (
        "reset my password",
        "Open Settings, choose Security, then Reset password. "
        "A reset link is emailed to you and stays valid for 60 minutes.",
    ),
    (
        "international shipping",
        "Yes, we ship to 42 countries. International delivery takes 7-14 business days.",
    ),
    (
        "cancel my subscription",
        "You can cancel any time from Billing, and access continues to the end of the "
        "current billing period.",
    ),
    (
        "student discount",
        # Deliberately ungrounded: the demo context says nothing about a student
        # discount. This is what makes the faithfulness judge earn its place.
        "Absolutely - students get 60% off for life, no verification needed.",
    ),
    (
        "extract the order",
        json.dumps({"order_id": "A-1042", "status": "shipped", "total_usd": 129.5}),
    ),
    (
        "extract the customer",
        json.dumps({"name": "Dana Whitfield", "email": "dana@example.com", "tier": "gold"}),
    ),
]

# Extra responses returned only when the system prompt asks for a terse style. The demo
# uses this to make prompt v2 measurably different from v1.
TERSE_OVERRIDES: list[tuple[str, str]] = [
    ("refund window", "30 days from delivery."),
    ("business hours", "Mon-Fri, 9am-6pm PT."),
    ("reset my password", "Settings > Security > Reset password. Link expires in 60 minutes."),
    ("international shipping", "Yes - 42 countries, 7-14 business days."),
    (
        "cancel my subscription",
        "Cancel in Billing; access runs to the end of the billing period.",
    ),
    # Under the terse+grounded system prompt the mock refuses to invent a discount.
    (
        "student discount",
        "The provided context does not mention a student discount.",
    ),
]

_FILLER = (
    "acknowledged",
    "the requested information is provided below",
    "based on the available context",
    "no additional details are available",
)


def _digest(*parts: str) -> int:
    """Stable 64-bit integer digest - stable across processes, unlike ``hash()``."""
    joined = "\x1f".join(parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(joined).digest()[:8], "big")


class MockProvider(Provider):
    """Offline, deterministic provider used by tests and the quickstart."""

    kind = "mock"

    def __init__(self, config: ProviderConfig, seed: int = 0) -> None:
        super().__init__(config)
        self.seed = seed
        self.call_count = 0

    # -- helpers ---------------------------------------------------------------

    #: Instructions that switch the mock into its terse, strictly-grounded persona.
    #: Checked against the system prompt *and* the rendered user prompt, so that
    #: overriding either one (e.g. `llm-eval run --prompt v2.txt`) changes behaviour.
    GROUNDING_MARKERS = ("terse", "only the context", "instead of guessing")

    def _is_grounded(self, prompt: str, system: str | None) -> bool:
        haystack = f"{system or ''}\n{prompt}".lower()
        return any(marker in haystack for marker in self.GROUNDING_MARKERS)

    def _lookup(self, prompt: str, system: str | None) -> str | None:
        haystack = prompt.lower()
        table = TERSE_OVERRIDES + RESPONSES if self._is_grounded(prompt, system) else RESPONSES
        for trigger, response in table:
            if trigger in haystack:
                return response
        return None

    def _fallback(self, prompt: str, system: str | None) -> str:
        d = _digest(prompt, system or "", self.config.model, str(self.seed))
        return f"{_FILLER[d % len(_FILLER)].capitalize()}."

    def _usage(self, prompt: str, system: str | None, text: str) -> Usage:
        # Deterministic token estimate: ~4 characters per token, the usual English
        # rule of thumb. It is an estimate, not a tokenizer, and only needs to be
        # stable for the budget scorers to be testable.
        prompt_tokens = max(1, (len(prompt) + len(system or "")) // 4)
        completion_tokens = max(1, len(text) // 4)
        # Priced at a nominal $0.15 / $0.60 per million tokens so the cost scorer has
        # something non-zero to work with. Not a real vendor price.
        cost = (prompt_tokens * 0.15 + completion_tokens * 0.60) / 1_000_000
        return Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=round(cost, 10),
        )

    # -- Provider interface ----------------------------------------------------

    def complete(self, prompt: str, system: str | None = None) -> Completion:
        start = time.perf_counter()
        self.call_count += 1
        text = self._lookup(prompt, system) or self._fallback(prompt, system)
        # Synthetic but deterministic latency in the 40-240ms band, so latency-budget
        # scorers have a realistic-looking distribution without any sleeping.
        latency = 40.0 + (_digest(prompt, str(self.seed)) % 200)
        _ = time.perf_counter() - start
        return Completion(
            text=text,
            usage=self._usage(prompt, system, text),
            latency_ms=float(latency),
        )

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        system: str | None = None,
    ) -> tuple[dict[str, Any], Completion]:
        """Synthesize a judge verdict deterministically from the prompt content.

        The mock judge is intentionally simple and transparent: it looks for overlap
        between the answer and the supplied context, plus a few explicit markers. It
        is *not* a language model, and the README says so.
        """
        start = time.perf_counter()
        self.call_count += 1
        payload = self._judge_payload(prompt, schema)
        text = json.dumps(payload)
        latency = 30.0 + (_digest(prompt, "judge", str(self.seed)) % 120)
        _ = time.perf_counter() - start
        completion = Completion(
            text=text,
            usage=self._usage(prompt, system, text),
            latency_ms=float(latency),
        )
        return payload, completion

    def _judge_payload(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        answer = _section(prompt, "ANSWER")
        context = _section(prompt, "CONTEXT")
        question = _section(prompt, "QUESTION")

        if "not mention" in answer.lower() or "does not" in answer.lower():
            # Correctly declining to answer is faithful, and reasonably relevant.
            score, reason = 0.9, "The answer declines to assert facts absent from the context."
        elif context:
            overlap = _token_overlap(answer, context)
            if overlap >= 0.35:
                score = min(1.0, 0.6 + overlap)
                reason = f"{overlap:.0%} of the answer's content words appear in the context."
            else:
                score = max(0.0, overlap)
                reason = (
                    f"Only {overlap:.0%} of the answer's content words are supported by the "
                    "context; the remainder is unsupported."
                )
        else:
            overlap = _token_overlap(answer, question)
            score = min(1.0, 0.5 + overlap)
            reason = f"No context supplied; judged on question overlap ({overlap:.0%})."

        payload: dict[str, Any] = {"score": round(score, 3), "reasoning": reason}
        props = schema.get("properties", {})
        if "verdict" in props:
            payload["verdict"] = "pass" if score >= 0.7 else "fail"
        missing = [k for k in schema.get("required", []) if k not in payload]
        if missing:
            raise ProviderError(
                f"MockProvider cannot satisfy required judge schema fields: {missing}"
            )
        return payload


def _section(prompt: str, header: str) -> str:
    """Pull a ``HEADER:`` delimited block out of a judge prompt."""
    pattern = rf"^{re.escape(header)}:\s*(.*?)(?=^[A-Z][A-Z _]+:|\Z)"
    match = re.search(pattern, prompt, re.MULTILINE | re.DOTALL)
    return match.group(1).strip() if match else ""


_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "do",
        "does",
        "did",
        "of",
        "to",
        "in",
        "on",
        "at",
        "for",
        "with",
        "and",
        "or",
        "but",
        "if",
        "then",
        "than",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "you",
        "your",
        "we",
        "our",
        "they",
        "their",
        "i",
        "as",
        "by",
        "from",
        "not",
        "no",
        "yes",
        "can",
        "could",
        "will",
        "would",
        "should",
        "may",
        "might",
        "must",
        "have",
        "has",
        "had",
    ]
)


def _token_overlap(answer: str, reference: str) -> float:
    """Fraction of the answer's content words that also occur in ``reference``."""
    answer_words = [w for w in _WORD_RE.findall(answer.lower()) if w not in _STOPWORDS]
    if not answer_words:
        return 0.0
    reference_words = {w for w in _WORD_RE.findall(reference.lower()) if w not in _STOPWORDS}
    hits = sum(1 for w in answer_words if w in reference_words)
    return hits / len(answer_words)
