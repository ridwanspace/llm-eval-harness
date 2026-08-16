"""Google Gemini generateContent adapter (httpx, no SDK).

STATUS: UNTESTED against the live API - same caveat as the Anthropic adapter. Written
against the documented ``POST /v1beta/models/{model}:generateContent`` contract and
exercised only against a stub transport in the test-suite.

If you have a key and want a supported path today, Gemini also exposes an
OpenAI-compatible endpoint; point :class:`~llm_eval.providers.openai_compat.
OpenAICompatProvider` at it via ``base_url`` instead.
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

DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"


class GeminiProvider(Provider):
    """Gemini generateContent. Untested against the live service."""

    kind = "gemini"

    def __init__(self, config: ProviderConfig, client: httpx.Client | None = None) -> None:
        super().__init__(config)
        self.base_url = (config.base_url or DEFAULT_BASE_URL).rstrip("/")
        self._owns_client = client is None
        self._client = client or httpx.Client(timeout=config.timeout_s)

    def _api_key(self) -> str:
        env_name = self.config.api_key_env or "GEMINI_API_KEY"
        key = os.environ.get(env_name)
        if not key:
            raise ProviderError(f"Environment variable {env_name!r} is not set.")
        return key

    def _post(self, payload: dict[str, Any]) -> tuple[dict[str, Any], float]:
        url = f"{self.base_url}/models/{self.config.model}:generateContent"
        headers = {
            "x-goog-api-key": self._api_key(),
            "Content-Type": "application/json",
            **self.config.extra_headers,
        }
        start = time.perf_counter()
        try:
            response = self._client.post(url, json=payload, headers=headers)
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
        raw = body.get("usageMetadata") or {}
        return Usage(
            prompt_tokens=int(raw.get("promptTokenCount", 0) or 0),
            completion_tokens=int(raw.get("candidatesTokenCount", 0) or 0),
        )

    @staticmethod
    def _text_from(body: dict[str, Any]) -> str:
        candidates = body.get("candidates") or []
        if not candidates:
            raise ProviderError(f"Response contained no candidates: {json.dumps(body)[:300]}")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts)
        if not text:
            raise ProviderError("Candidate contained no text parts.")
        return text

    def _payload(self, prompt: str, system: str | None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.config.temperature,
                "maxOutputTokens": self.config.max_tokens,
            },
        }
        if system:
            payload["systemInstruction"] = {"parts": [{"text": system}]}
        return payload

    def complete(self, prompt: str, system: str | None = None) -> Completion:
        body, latency_ms = self._post(self._payload(prompt, system))
        return Completion(
            text=self._text_from(body),
            usage=self.price_usage(self._usage_from(body)),
            latency_ms=latency_ms,
        )

    def complete_json(
        self,
        prompt: str,
        schema: dict[str, Any],
        system: str | None = None,
    ) -> tuple[dict[str, Any], Completion]:
        payload = self._payload(prompt, system)
        payload["generationConfig"]["responseMimeType"] = "application/json"
        payload["generationConfig"]["responseSchema"] = _to_gemini_schema(schema)
        body, latency_ms = self._post(payload)
        text = self._text_from(body)
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"Judge did not return valid JSON (got: {text[:200]!r})") from exc
        if not isinstance(parsed, dict):
            raise ProviderError(f"Judge returned {type(parsed).__name__}, expected a JSON object.")
        try:
            validate(instance=parsed, schema=schema)
        except ValidationError as exc:
            raise ProviderError(f"Judge JSON failed schema validation: {exc.message}") from exc
        completion = Completion(
            text=text,
            usage=self.price_usage(self._usage_from(body)),
            latency_ms=latency_ms,
            raw=body,
        )
        return parsed, completion

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


_UNSUPPORTED_KEYS = frozenset({"additionalProperties", "$schema", "title", "default"})


def _to_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip JSON Schema keywords Gemini's responseSchema subset rejects."""
    cleaned: dict[str, Any] = {}
    for key, value in schema.items():
        if key in _UNSUPPORTED_KEYS:
            continue
        if key == "properties" and isinstance(value, dict):
            cleaned[key] = {
                k: _to_gemini_schema(v) if isinstance(v, dict) else v for k, v in value.items()
            }
        elif isinstance(value, dict):
            cleaned[key] = _to_gemini_schema(value)
        else:
            cleaned[key] = value
    return cleaned
