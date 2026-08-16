"""Provider behaviour. The HTTP adapters are exercised against stub transports only."""

from __future__ import annotations

import json

import httpx
import pytest

from llm_eval.errors import ProviderError
from llm_eval.models import ProviderConfig
from llm_eval.providers import available_providers, build_provider
from llm_eval.providers.anthropic_compat import AnthropicProvider
from llm_eval.providers.mock import MockProvider
from llm_eval.providers.openai_compat import OpenAICompatProvider
from llm_eval.scorers.judges import VERDICT_SCHEMA


class TestRegistry:
    def test_known_kinds_are_registered(self) -> None:
        assert set(available_providers()) == {"mock", "openai", "anthropic", "gemini"}

    def test_build_mock(self) -> None:
        provider = build_provider(ProviderConfig(kind="mock"))
        assert isinstance(provider, MockProvider)

    def test_unknown_kind_rejected_by_the_config_model(self) -> None:
        """Pydantic's Literal catches typos before the registry ever sees them."""
        with pytest.raises(ValueError, match="Input should be"):
            ProviderConfig(kind="nope")  # type: ignore[arg-type]

    def test_registry_rejects_an_unregistered_kind(self) -> None:
        """The registry guard still matters for configs built programmatically."""
        config = ProviderConfig(kind="mock")
        object.__setattr__(config, "kind", "not_registered")
        with pytest.raises(ProviderError, match="Unknown provider kind"):
            build_provider(config)


class TestMockDeterminism:
    """The offline demo is only meaningful if the mock is genuinely deterministic."""

    def test_same_input_gives_identical_output(self, mock_provider: MockProvider) -> None:
        a = mock_provider.complete("What is your refund window?")
        b = mock_provider.complete("What is your refund window?")
        assert a.text == b.text
        assert a.latency_ms == b.latency_ms
        assert a.usage.completion_tokens == b.usage.completion_tokens

    def test_determinism_holds_across_instances(self) -> None:
        cfg = ProviderConfig(kind="mock", model="mock-1")
        first = MockProvider(cfg).complete("How do I reset my password?")
        second = MockProvider(cfg).complete("How do I reset my password?")
        assert first.text == second.text
        assert first.latency_ms == second.latency_ms

    def test_different_inputs_give_different_output(self, mock_provider: MockProvider) -> None:
        a = mock_provider.complete("What is your refund window?")
        b = mock_provider.complete("What are your business hours?")
        assert a.text != b.text

    def test_unknown_input_still_deterministic(self, mock_provider: MockProvider) -> None:
        a = mock_provider.complete("something entirely unmapped")
        b = mock_provider.complete("something entirely unmapped")
        assert a.text == b.text
        assert a.text

    def test_terse_system_prompt_changes_the_answer(self, mock_provider: MockProvider) -> None:
        """This is what makes the A/B prompt demo produce a real diff."""
        loose = mock_provider.complete("What is your refund window?", system="Be helpful.")
        terse = mock_provider.complete("What is your refund window?", system="Be terse.")
        assert loose.text != terse.text
        assert len(terse.text) < len(loose.text)

    def test_grounding_instruction_suppresses_the_invented_discount(
        self, mock_provider: MockProvider
    ) -> None:
        loose = mock_provider.complete("Is there a student discount?")
        grounded = mock_provider.complete("Is there a student discount?", system="Be terse.")
        assert "60%" in loose.text
        assert "60%" not in grounded.text

    def test_usage_and_cost_are_populated(self, mock_provider: MockProvider) -> None:
        completion = mock_provider.complete("What are your business hours?")
        assert completion.usage.prompt_tokens > 0
        assert completion.usage.completion_tokens > 0
        assert completion.usage.cost_usd > 0

    def test_call_count_tracks_invocations(self, mock_provider: MockProvider) -> None:
        mock_provider.complete("a")
        mock_provider.complete("b")
        assert mock_provider.call_count == 2


class TestMockJudge:
    def test_returns_schema_valid_payload(self, mock_provider: MockProvider) -> None:
        payload, completion = mock_provider.complete_json(
            "QUESTION: q\nCONTEXT: refunds within 30 days\nANSWER: refunds within 30 days",
            VERDICT_SCHEMA,
        )
        assert set(payload) >= {"score", "reasoning"}
        assert 0.0 <= payload["score"] <= 1.0
        assert json.loads(completion.text) == payload

    def test_grounded_answer_beats_ungrounded(self, mock_provider: MockProvider) -> None:
        grounded, _ = mock_provider.complete_json(
            "QUESTION: q\nCONTEXT: refunds accepted within 30 days of delivery\n"
            "ANSWER: refunds accepted within 30 days of delivery",
            VERDICT_SCHEMA,
        )
        ungrounded, _ = mock_provider.complete_json(
            "QUESTION: q\nCONTEXT: refunds accepted within 30 days of delivery\n"
            "ANSWER: bananas are purple on Tuesdays in Reykjavik",
            VERDICT_SCHEMA,
        )
        assert grounded["score"] > ungrounded["score"]

    def test_judging_is_deterministic(self, mock_provider: MockProvider) -> None:
        prompt = "QUESTION: q\nCONTEXT: c\nANSWER: a"
        first, _ = mock_provider.complete_json(prompt, VERDICT_SCHEMA)
        second, _ = mock_provider.complete_json(prompt, VERDICT_SCHEMA)
        assert first == second

    def test_unsatisfiable_schema_raises(self, mock_provider: MockProvider) -> None:
        schema = {
            "type": "object",
            "properties": {"nope": {"type": "string"}},
            "required": ["nope"],
        }
        with pytest.raises(ProviderError, match="cannot satisfy"):
            mock_provider.complete_json("QUESTION: q\nANSWER: a", schema)


def stub_openai(handler: object) -> OpenAICompatProvider:
    transport = httpx.MockTransport(handler)  # type: ignore[arg-type]
    client = httpx.Client(transport=transport)
    config = ProviderConfig(kind="openai", model="gpt-test", api_key_env="TEST_KEY")
    return OpenAICompatProvider(config, client=client)


class TestOpenAICompat:
    """Exercised against httpx.MockTransport - no network, no key, no vendor SDK."""

    def test_parses_a_normal_completion(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_KEY", "sk-test")

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.headers["Authorization"] == "Bearer sk-test"
            body = json.loads(request.content)
            assert body["model"] == "gpt-test"
            assert body["messages"][0]["role"] == "system"
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "hello there"}}],
                    "usage": {"prompt_tokens": 11, "completion_tokens": 3},
                },
            )

        completion = stub_openai(handler).complete("hi", system="be nice")
        assert completion.text == "hello there"
        assert completion.usage.prompt_tokens == 11

    def test_missing_api_key_is_a_clear_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TEST_KEY", raising=False)
        provider = stub_openai(lambda r: httpx.Response(200, json={}))
        with pytest.raises(ProviderError, match="TEST_KEY"):
            provider.complete("hi")

    def test_http_error_surfaces_status_and_body(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_KEY", "sk-test")
        provider = stub_openai(lambda r: httpx.Response(429, text="rate limited"))
        with pytest.raises(ProviderError, match="HTTP 429"):
            provider.complete("hi")

    def test_empty_choices_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_KEY", "sk-test")
        provider = stub_openai(lambda r: httpx.Response(200, json={"choices": []}))
        with pytest.raises(ProviderError, match="no choices"):
            provider.complete("hi")

    def test_structured_output_requests_json_schema(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_KEY", "sk-test")
        seen: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            seen.update(body)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": '{"score": 0.8, "reasoning": "fine"}'}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 5},
                },
            )

        payload, _ = stub_openai(handler).complete_json("judge this", VERDICT_SCHEMA)
        assert payload == {"score": 0.8, "reasoning": "fine"}
        assert seen["response_format"]["type"] == "json_schema"  # type: ignore[index]

    def test_invalid_json_from_judge_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_KEY", "sk-test")
        provider = stub_openai(
            lambda r: httpx.Response(
                200, json={"choices": [{"message": {"content": "Score: eight out of ten"}}]}
            )
        )
        with pytest.raises(ProviderError, match="valid JSON"):
            provider.complete_json("judge", VERDICT_SCHEMA)

    def test_schema_violating_judge_output_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A judge returning score=5 on a 0..1 scale must be rejected, not silently used."""
        monkeypatch.setenv("TEST_KEY", "sk-test")
        provider = stub_openai(
            lambda r: httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"score": 5, "reasoning": "great"}'}}]},
            )
        )
        with pytest.raises(ProviderError, match="schema validation"):
            provider.complete_json("judge", VERDICT_SCHEMA)

    def test_falls_back_to_json_object_mode(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Older endpoints reject json_schema; the retry keeps them working."""
        monkeypatch.setenv("TEST_KEY", "sk-test")
        attempts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            mode = body["response_format"]["type"]
            attempts.append(mode)
            if mode == "json_schema":
                return httpx.Response(400, text="unsupported parameter: json_schema")
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"score": 1, "reasoning": "ok"}'}}]},
            )

        payload, _ = stub_openai(handler).complete_json("judge", VERDICT_SCHEMA)
        assert attempts == ["json_schema", "json_object"]
        assert payload["score"] == 1

    def test_falls_back_when_the_error_never_says_json_schema(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression: DeepSeek rejects the field without naming it.

        Its 400 reads "This response_format type is unavailable now". Matching on the
        literal string "json_schema" -- as this fallback originally did -- left the
        retry dead on every endpoint that words the rejection differently, which
        surfaced as every judge silently scoring 0.0 rather than as an obvious error.
        """
        monkeypatch.setenv("TEST_KEY", "sk-test")
        attempts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            mode = json.loads(request.content)["response_format"]["type"]
            attempts.append(mode)
            if mode == "json_schema":
                return httpx.Response(
                    400,
                    text='{"error":{"message":"This response_format type is unavailable now"}}',
                )
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": '{"score": 1, "reasoning": "ok"}'}}]},
            )

        payload, _ = stub_openai(handler).complete_json("judge", VERDICT_SCHEMA)
        assert attempts == ["json_schema", "json_object"]
        assert payload["score"] == 1

    def test_server_errors_are_not_mistaken_for_capability_probes(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A 5xx must propagate, not silently downgrade to json_object mode."""
        monkeypatch.setenv("TEST_KEY", "sk-test")
        attempts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(json.loads(request.content)["response_format"]["type"])
            return httpx.Response(503, text="response_format service unavailable")

        with pytest.raises(ProviderError):
            stub_openai(handler).complete_json("judge", VERDICT_SCHEMA)
        assert attempts == ["json_schema"], "a 5xx must not trigger the fallback retry"

    def test_truncated_json_reports_the_token_budget(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Regression: reasoning models exhaust max_tokens before emitting an answer.

        The bare parse error read like a model-quality problem; it was a budget
        problem, and the message now says which.
        """
        monkeypatch.setenv("TEST_KEY", "sk-test")

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {"content": '{"score": 1.0, "reasoning": "The ans'},
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {"completion_tokens_details": {"reasoning_tokens": 58}},
                },
            )

        with pytest.raises(ProviderError, match="truncated"):
            stub_openai(handler).complete_json("judge", VERDICT_SCHEMA)

    def test_cost_stays_zero_without_a_price_table(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The harness reports 0.0 rather than guessing a vendor price."""
        monkeypatch.setenv("TEST_KEY", "sk-test")
        provider = stub_openai(
            lambda r: httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "hi"}}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 1000},
                },
            )
        )
        assert provider.complete("hi").usage.cost_usd == 0.0

    def test_every_provider_prices_from_the_same_config_field(self) -> None:
        """Regression: pricing was wired into the OpenAI adapter only.

        Gemini and Anthropic reported cost_usd 0.0 no matter what the suite
        declared, so `cost_budget` was silently inert for them -- a scorer that
        always passes is worse than one that is absent. Pricing now lives on the
        Provider base class, so a new adapter inherits it.
        """
        from llm_eval.models import ProviderConfig, Usage
        from llm_eval.providers.base import Completion, Provider

        class _Bare(Provider):
            def complete(self, prompt: str, system: str | None = None) -> Completion:  # noqa: ARG002
                raise NotImplementedError

            def complete_json(self, prompt, schema, system=None):  # type: ignore[no-untyped-def]
                raise NotImplementedError

        cfg = ProviderConfig(
            kind="mock",
            model="some-model",
            prices_per_mtok={"some-model": (0.14, 0.28)},
        )
        priced = _Bare(cfg).price_usage(Usage(prompt_tokens=1_000_000, completion_tokens=1_000_000))
        assert priced.cost_usd == pytest.approx(0.42)

        unpriced = ProviderConfig(kind="mock", model="unlisted-model")
        assert _Bare(unpriced).price_usage(Usage(prompt_tokens=1_000_000)).cost_usd == 0.0


def stub_anthropic(handler: object, **cfg_kwargs: object) -> AnthropicProvider:
    transport = httpx.MockTransport(handler)  # type: ignore[arg-type]
    client = httpx.Client(transport=transport)
    config = ProviderConfig(
        kind="anthropic", model="claude-test", api_key_env="TEST_KEY", **cfg_kwargs
    )
    return AnthropicProvider(config, client=client)


class TestAnthropicCompat:
    """Exercised against httpx.MockTransport - no network, no key, no vendor SDK."""

    def test_sends_the_documented_auth_headers(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_KEY", "sk-ant-test")
        seen: dict[str, str] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.update(request.headers)
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "hi"}],
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            )

        stub_anthropic(handler).complete("hi")
        assert seen["x-api-key"] == "sk-ant-test"
        assert seen["anthropic-version"] == "2023-06-01"

    def test_structured_output_forces_the_tool(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_KEY", "sk-ant-test")
        seen: dict[str, object] = {}

        def handler(request: httpx.Request) -> httpx.Response:
            seen.update(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "content": [
                        {
                            "type": "tool_use",
                            "name": "record_verdict",
                            "input": {"score": 1.0, "reasoning": "ok"},
                        }
                    ],
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            )

        payload, _ = stub_anthropic(handler).complete_json("judge", VERDICT_SCHEMA)
        assert seen["tool_choice"] == {"type": "tool", "name": "record_verdict"}
        assert payload["score"] == 1.0

    def test_falls_back_to_auto_when_a_forced_choice_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Regression: reasoning models reject a forced tool_choice.

        DeepSeek's Anthropic-compatible endpoint answers 400 "Thinking mode does
        not support this tool_choice". `auto` is accepted and still emits a
        tool_use block, so the provider stays usable instead of failing outright.
        """
        monkeypatch.setenv("TEST_KEY", "sk-ant-test")
        choices: list[object] = []

        def handler(request: httpx.Request) -> httpx.Response:
            choice = json.loads(request.content)["tool_choice"]
            choices.append(choice)
            if choice.get("type") == "tool":
                return httpx.Response(
                    400,
                    text='{"error":{"message":"Thinking mode does not support this tool_choice"}}',
                )
            return httpx.Response(
                200,
                json={
                    "content": [
                        {"type": "thinking", "thinking": "..."},
                        {
                            "type": "tool_use",
                            "name": "record_verdict",
                            "input": {"score": 0.5, "reasoning": "partial"},
                        },
                    ],
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            )

        payload, _ = stub_anthropic(handler).complete_json("judge", VERDICT_SCHEMA)
        assert choices == [{"type": "tool", "name": "record_verdict"}, {"type": "auto"}]
        assert payload["score"] == 0.5

    def test_server_errors_do_not_trigger_the_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TEST_KEY", "sk-ant-test")
        attempts: list[object] = []

        def handler(request: httpx.Request) -> httpx.Response:
            attempts.append(json.loads(request.content)["tool_choice"])
            return httpx.Response(503, text="tool_choice service unavailable")

        with pytest.raises(ProviderError):
            stub_anthropic(handler).complete_json("judge", VERDICT_SCHEMA)
        assert len(attempts) == 1, "a 5xx must not be retried as a capability probe"

    def test_prose_answer_under_auto_explains_itself(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """tool_choice=auto lets the model decline the tool; say which case it is."""
        monkeypatch.setenv("TEST_KEY", "sk-ant-test")

        def handler(request: httpx.Request) -> httpx.Response:
            if json.loads(request.content)["tool_choice"].get("type") == "tool":
                return httpx.Response(400, text='{"error":{"message":"bad tool_choice"}}')
            return httpx.Response(
                200,
                json={
                    "content": [{"type": "text", "text": "I think it is fine."}],
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                },
            )

        with pytest.raises(ProviderError, match="tool_choice=auto"):
            stub_anthropic(handler).complete_json("judge", VERDICT_SCHEMA)
