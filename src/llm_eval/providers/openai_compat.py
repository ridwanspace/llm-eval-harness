"""OpenAI-compatible chat-completions provider, implemented directly on httpx.

Deliberately no vendor SDK: the ``/v1/chat/completions`` request and response shape is
implemented by OpenAI, Azure OpenAI, Together, Groq, Fireworks, OpenRouter, vLLM,
Ollama and LM Studio alike, so one adapter plus a ``base_url`` covers all of them.

Structured output uses ``response_format={"type": "json_schema", ...}`` when the
endpoint supports it and falls back to ``{"type": "json_object"}``. Both paths validate
the parsed payload against the requested schema before returning it, so a scorer never
sees an unvalidated dict.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any

import httpx
from jsonschema import ValidationError, validate

from ..errors import ProviderError
from ..models import ProviderConfig, Usage
from .base import Completion, Provider

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.openai.com/v1"

# Per-million-token prices used only when the caller supplies them; otherwise cost is
# reported as 0.0 rather than guessed. Guessing prices would put an unverifiable number
# into the report, so the harness declines to.
PriceTable = dict[str, tuple[float, float]]


def _is_response_format_rejection(exc: Exception) -> bool:
    """True when an error looks like the endpoint refusing ``response_format``.

    Vendors word this rejection differently. OpenAI names the offending parameter;
    DeepSeek answers ``"This response_format type is unavailable now"`` and never
    says ``json_schema`` at all. Matching a single vendor's prose silently disables
    the fallback everywhere else -- which shows up as every judge scoring 0.0 rather
    than as an obvious error -- so this matches the *shape* of the rejection: a 4xx
    naming either the parameter or its value.

    5xx responses and transport failures deliberately do not match. Those are real
    failures, and retrying them in a degraded mode would hide an outage behind
    slightly-worse structured output.
    """
    text = str(exc).lower()
    if "returned http 4" not in text:
        return False
    return "json_schema" in text or "response_format" in text


class OpenAICompatProvider(Provider):
    """Chat-completions over any OpenAI-compatible HTTP endpoint."""

    kind = "openai"

    def __init__(
        self,
        config: ProviderConfig,
        client: httpx.Client | None = None,
        prices: PriceTable | None = None,
    ) -> None:
        super().__init__(config)
        self.base_url = (config.base_url or DEFAULT_BASE_URL).rstrip("/")
        self.prices = prices or {}
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=config.timeout_s)

    def _api_key(self) -> str:
        env_name = self.config.api_key_env or "OPENAI_API_KEY"
        key = os.environ.get(env_name)
        if not key:
            raise ProviderError(
                f"Environment variable {env_name!r} is not set. Export it, or point the "
                "suite at the mock provider with `provider: {kind: mock}` to run offline."
            )
        return key

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key()}",
            "Content-Type": "application/json",
            **self.config.extra_headers,
        }

    def _messages(self, prompt: str, system: str | None) -> list[dict[str, str]]:
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return messages

    def _post(self, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        url = f"{self.base_url}/chat/completions"
        start = time.perf_counter()
        try:
            response = self._client.post(url, json=payload, headers=self._headers())
        except httpx.HTTPError as exc:
            raise ProviderError(f"Request to {url} failed: {exc}") from exc
        latency_ms = (time.perf_counter() - start) * 1000
        if response.status_code >= 400:
            raise ProviderError(
                f"{url} returned HTTP {response.status_code}: {response.text[:500]}"
            )
        try:
            body: dict[str, Any] = response.json()
        except json.JSONDecodeError as exc:
            raise ProviderError(f"{url} returned non-JSON body: {response.text[:200]}") from exc
        return body, latency_ms

    def _usage_from(self, body: dict[str, Any]) -> Usage:
        raw = body.get("usage") or {}
        prompt_tokens = int(raw.get("prompt_tokens", 0) or 0)
        completion_tokens = int(raw.get("completion_tokens", 0) or 0)
        cost = 0.0
        price = self.prices.get(self.config.model)
        if price is not None:
            cost = (prompt_tokens * price[0] + completion_tokens * price[1]) / 1_000_000
        return Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost,
        )

    @staticmethod
    def _text_from(body: dict[str, Any]) -> str:
        choices = body.get("choices") or []
        if not choices:
            raise ProviderError(f"Response contained no choices: {json.dumps(body)[:300]}")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if content is None:
            raise ProviderError("Response message had no 'content' field.")
        return str(content)

    def complete(self, prompt: str, system: str | None = None) -> Completion:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._messages(prompt, system),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
        }
        body, latency_ms = self._post(payload)
        return Completion(
            text=self._text_from(body),
            usage=self._usage_from(body),
            latency_ms=latency_ms,
        )

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        system: str | None = None,
    ) -> tuple[dict[str, Any], Completion]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": self._messages(prompt, system),
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "verdict", "schema": schema, "strict": False},
            },
        }
        try:
            body, latency_ms = self._post(payload)
        except ProviderError as exc:
            # Endpoints that predate json_schema reject the field, but they disagree on
            # the wording: OpenAI names the offending parameter, while DeepSeek answers
            # "This response_format type is unavailable now" without ever saying
            # "json_schema". Matching one vendor's phrasing silently disables the
            # fallback on every other vendor, so match the shape of the rejection
            # instead -- any 4xx mentioning the field we just sent.
            if not _is_response_format_rejection(exc):
                raise
            logger.debug("json_schema response_format rejected, retrying with json_object")
            payload["response_format"] = {"type": "json_object"}
            body, latency_ms = self._post(payload)

        text = self._text_from(body)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            # Truncation is the common cause and the confusing one: reasoning models
            # spend part of max_tokens thinking before emitting any answer, so a budget
            # that looks generous can still cut the JSON mid-string. Say so, instead of
            # reporting a bare parse error that reads like a model-quality problem.
            if (body.get("choices") or [{}])[0].get("finish_reason") == "length":
                reasoning = (
                    (body.get("usage") or {}).get("completion_tokens_details") or {}
                ).get("reasoning_tokens")
                hint = (
                    f" The response hit max_tokens ({self.config.max_tokens})"
                    f"{f', spending {reasoning} of them on reasoning' if reasoning else ''}"
                    " and was cut off. Raise max_tokens for this provider."
                )
                raise ProviderError(
                    f"Judge response was truncated before valid JSON.{hint} "
                    f"Got: {text[:200]!r}"
                ) from exc
            raise ProviderError(f"Judge did not return valid JSON (got: {text[:200]!r})") from exc
        if not isinstance(parsed, dict):
            raise ProviderError(f"Judge returned {type(parsed).__name__}, expected a JSON object.")
        try:
            validate(instance=parsed, schema=schema)
        except ValidationError as exc:
            raise ProviderError(f"Judge JSON failed schema validation: {exc.message}") from exc
        completion = Completion(
            text=text,
            usage=self._usage_from(body),
            latency_ms=latency_ms,
            raw=body,
        )
        return parsed, completion

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
