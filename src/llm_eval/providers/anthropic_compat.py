"""Anthropic Messages API adapter (httpx, no SDK).

STATUS: verified against an Anthropic-*compatible* endpoint (DeepSeek's
``/anthropic`` surface, 2026-08-16) for both plain completion and structured
output. It has **not** been run against api.anthropic.com itself -- no Anthropic
key was available -- so treat first-party support as documented-but-unverified.

Structured output is obtained by declaring a single tool and forcing it with
``tool_choice``, which is the documented way to make Claude emit a
schema-conforming object. Reasoning models on compatible endpoints reject a
forced choice ("Thinking mode does not support this tool_choice"), so the
adapter falls back to ``{"type": "auto"}``, which still yields a ``tool_use``
block alongside the thinking blocks.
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

DEFAULT_BASE_URL = "https://api.anthropic.com/v1"
API_VERSION = "2023-06-01"


def _is_forced_tool_choice_rejection(exc: Exception) -> bool:
    """True when an error looks like the endpoint refusing a forced ``tool_choice``.

    Matches the shape of the rejection -- a 4xx naming ``tool_choice`` -- rather than
    one vendor's prose, for the same reason the OpenAI adapter matches on shape: a
    literal-string match works on exactly the endpoint it was written against and
    silently disables the fallback everywhere else.

    5xx responses and transport failures deliberately do not match; retrying those in
    a degraded mode would hide an outage behind weaker structured output.
    """
    text = str(exc).lower()
    return "returned http 4" in text and "tool_choice" in text


class AnthropicProvider(Provider):
    """Anthropic Messages API.

    Verified against an Anthropic-compatible endpoint; not against
    api.anthropic.com itself. See the module docstring.
    """

    kind = "anthropic"

    def __init__(self, config: ProviderConfig, client: httpx.Client | None = None) -> None:
        super().__init__(config)
        self.base_url = (config.base_url or DEFAULT_BASE_URL).rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=config.timeout_s)

    def _headers(self) -> dict[str, str]:
        env_name = self.config.api_key_env or "ANTHROPIC_API_KEY"
        key = os.environ.get(env_name)
        if not key:
            raise ProviderError(f"Environment variable {env_name!r} is not set.")
        return {
            "x-api-key": key,
            "anthropic-version": API_VERSION,
            "Content-Type": "application/json",
            **self.config.extra_headers,
        }

    def _post(self, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        url = f"{self.base_url}/messages"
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
        body: dict[str, Any] = response.json()
        return body, latency_ms

    @staticmethod
    def _usage_from(body: dict[str, Any]) -> Usage:
        raw = body.get("usage") or {}
        return Usage(
            prompt_tokens=int(raw.get("input_tokens", 0) or 0),
            completion_tokens=int(raw.get("output_tokens", 0) or 0),
        )

    def _base_payload(self, prompt: str, system: str | None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "max_tokens": self.config.max_tokens,
            "temperature": self.config.temperature,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system
        return payload

    def complete(self, prompt: str, system: str | None = None) -> Completion:
        body, latency_ms = self._post(self._base_payload(prompt, system))
        blocks = body.get("content") or []
        text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        if not text:
            raise ProviderError(f"No text content in response: {json.dumps(body)[:300]}")
        return Completion(
            text=text, usage=self.price_usage(self._usage_from(body)), latency_ms=latency_ms
        )

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        system: str | None = None,
    ) -> tuple[dict[str, Any], Completion]:
        payload = self._base_payload(prompt, system)
        payload["tools"] = [
            {
                "name": "record_verdict",
                "description": "Record the evaluation verdict.",
                "input_schema": schema,
            }
        ]
        payload["tool_choice"] = {"type": "tool", "name": "record_verdict"}
        try:
            body, latency_ms = self._post(payload)
        except ProviderError as exc:
            # Reasoning models on Anthropic-compatible endpoints reject a forced
            # tool_choice -- DeepSeek answers "Thinking mode does not support this
            # tool_choice". `auto` is accepted and still emits a tool_use block next
            # to the thinking blocks, so retry there rather than losing the provider.
            # A 5xx or transport failure must not be swallowed as a capability probe.
            if not _is_forced_tool_choice_rejection(exc):
                raise
            logger.debug("forced tool_choice rejected, retrying with tool_choice=auto")
            payload["tool_choice"] = {"type": "auto"}
            body, latency_ms = self._post(payload)

        parsed: dict[str, Any] | None = None
        for block in body.get("content") or []:
            if block.get("type") == "tool_use" and block.get("name") == "record_verdict":
                candidate = block.get("input")
                if isinstance(candidate, dict):
                    parsed = candidate
                break
        if parsed is None:
            # With tool_choice=auto the model may legitimately answer in prose instead
            # of calling the tool, so say which case this is rather than reporting a
            # bare "no tool call" that reads like a transport fault.
            raise ProviderError(
                "Model did not call record_verdict. With a reasoning model this usually "
                "means it answered in prose under tool_choice=auto; a stricter judge "
                f"prompt or a non-reasoning model fixes it. Response: {json.dumps(body)[:300]}"
            )
        try:
            validate(instance=parsed, schema=schema)
        except ValidationError as exc:
            raise ProviderError(f"Judge JSON failed schema validation: {exc.message}") from exc
        completion = Completion(
            text=json.dumps(parsed),
            usage=self.price_usage(self._usage_from(body)),
            latency_ms=latency_ms,
            raw=body,
        )
        return parsed, completion

    def close(self) -> None:
        if self._owns_client:
            self._client.close()
