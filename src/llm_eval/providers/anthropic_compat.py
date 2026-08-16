"""Anthropic Messages API adapter (httpx, no SDK).

STATUS: UNTESTED against the live API. It is written against the documented
``POST /v1/messages`` contract but has only ever been exercised against a stub
transport in the test-suite. Treat it as a starting point, not a validated
integration - the README says the same thing.

Structured output is obtained via a single-tool ``tool_choice`` forcing function, which
is the documented way to make Claude emit a schema-conforming object.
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


class AnthropicProvider(Provider):
    """Anthropic Messages API. Untested against the live service."""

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
        body, latency_ms = self._post(payload)

        parsed: dict[str, Any] | None = None
        for block in body.get("content") or []:
            if block.get("type") == "tool_use" and block.get("name") == "record_verdict":
                candidate = block.get("input")
                if isinstance(candidate, dict):
                    parsed = candidate
                break
        if parsed is None:
            raise ProviderError(f"Model did not call record_verdict: {json.dumps(body)[:300]}")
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
