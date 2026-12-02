import importlib
import inspect
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx2
import openai
import pytest
from google.genai import errors as genai_errors
from google.genai import types as genai_types

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import providers.config as provider_config
import providers.discovery as discovery
import providers.factory as factory
import providers.gemini as gemini_mod
import providers.openai_compatible as openai_mod
import providers.openrouter_catalog as openrouter_catalog
from providers.base import BaseProvider, GenerationOptions, ModelResponse, ProviderError
from providers.eligibility import (
    ModelEligibility,
    check_model_eligibility,
    classify_model_eligibility,
    explicit_free,
    load_eligibility_results,
    save_eligibility_results,
)


def _make_httpx_response(status_code: int, headers: dict | None = None) -> httpx2.Response:
    req = httpx2.Request("POST", "https://api.example.com/v1/chat/completions")
    return httpx2.Response(status_code=status_code, headers=headers or {}, request=req)


def _make_openai_completion(
    content="Canberra",
    reasoning_content=None,
    finish_reason="stop",
    prompt_tokens=10,
    completion_tokens=4,
    reasoning_tokens=None,
    request_id="req_test_1",
):
    message = SimpleNamespace(
        content=content,
        reasoning_content=reasoning_content,
        model_extra={},
    )
    choice = SimpleNamespace(message=message, finish_reason=finish_reason)
    details = SimpleNamespace(reasoning_tokens=reasoning_tokens)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        completion_tokens_details=details,
    )
    return SimpleNamespace(
        id="chatcmpl_1",
        _request_id=request_id,
        model="test-model",
        choices=[choice],
        usage=usage,
    )


def test_base_provider_signature_and_provider_error_contract():
    sig = inspect.signature(BaseProvider.generate)
    params = list(sig.parameters.keys())
    assert params == [
        "self",
        "model",
        "prompt",
        "temperature",
        "max_tokens",
        "system_instruction",
        "seed",
        "timeout_seconds",
        "max_retries",
        "provider_params",
        "extra_body",
        "options",
    ]
    assert sig.parameters["temperature"].default == 0.0
    assert sig.parameters["max_tokens"].default == 512

    err = ProviderError(
        "rate limited",
        category="rate_limit",
        status_code=429,
        retryable=True,
        retry_count=2,
        body={"error": "too many requests"},
    )
    assert str(err) == "rate limited"
    assert err.args == ("rate limited",)
    assert err.retryable is True
    assert err.status_code == 429
    assert err.retry_count == 2


def test_openai_valid_response_and_options_precedence(monkeypatch):
    captured_requests = []

    class FakeCompletions:
        def create(self, **kwargs):
            captured_requests.append(kwargs)
            return _make_openai_completion(content="Canberra", finish_reason="stop")

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    monkeypatch.setattr(openai_mod, "OpenAI", lambda **kwargs: fake_client)

    provider = openai_mod.OpenAICompatibleProvider(
        provider_name="openrouter",
        api_key="sk-test",
        base_url="https://openrouter.ai/api/v1",
    )

    resp = provider.generate(
        model="dots-studio/dots-3-note-preview:free",
        prompt="What is the capital of Australia?",
        temperature=0.1,
        max_tokens=128,
        system_instruction="Be concise",
        seed=42,
        timeout_seconds=15.0,
        max_retries=1,
        provider_params={"top_p": 0.9},
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        options=GenerationOptions(
            system_instruction="Default system",
            seed=99,
            timeout_seconds=60.0,
            max_retries=3,
            provider_params={"from_options": True},
        ),
    )

    assert isinstance(resp, ModelResponse)
    assert resp.text == "Canberra"
    assert resp.api_status == "success"
    assert resp.http_status == 200
    assert resp.retry_count == 0
    assert resp.request_id == "req_test_1"
    assert resp.input_tokens == 10
    assert resp.output_tokens == 4

    sent = captured_requests[0]
    assert sent["messages"][0] == {"role": "system", "content": "Be concise"}
    assert sent["seed"] == 42
    assert sent["timeout"] == 15.0
    assert sent["extra_body"] == {
        "from_options": True,
        "top_p": 0.9,
        "chat_template_kwargs": {"enable_thinking": False},
    }


@pytest.mark.parametrize(
    "exc_cls,status_code",
    [
        (openai.AuthenticationError, 401),
        (openai.PermissionDeniedError, 403),
    ],
)
def test_openai_auth_error_401_403_no_retry(monkeypatch, exc_cls, status_code):
    calls = {"count": 0}

    def fake_create(**kwargs):
        calls["count"] += 1
        raise exc_cls(
            "Invalid API key",
            response=_make_httpx_response(status_code),
            body={"error": "unauthorized"},
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    monkeypatch.setattr(openai_mod, "OpenAI", lambda **kwargs: fake_client)
    monkeypatch.setattr(openai_mod.time, "sleep", lambda _: pytest.fail("Should not sleep"))

    provider = openai_mod.OpenAICompatibleProvider(
        provider_name="nvidia",
        api_key="bad-key",
        base_url="https://integrate.api.nvidia.com/v1",
    )

    with pytest.raises(ProviderError) as exc_info:
        provider.generate(model="test-model", prompt="hi", max_retries=2)

    assert calls["count"] == 1
    assert exc_info.value.category == "auth_error"
    assert exc_info.value.status_code == status_code
    assert exc_info.value.retryable is False
    assert exc_info.value.retry_count == 0


def test_openai_model_not_found_404_no_retry(monkeypatch):
    calls = {"count": 0}

    def fake_create(**kwargs):
        calls["count"] += 1
        raise openai.NotFoundError(
            "Model not found",
            response=_make_httpx_response(404),
            body={"error": "not_found"},
        )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    monkeypatch.setattr(openai_mod, "OpenAI", lambda **kwargs: fake_client)

    provider = openai_mod.OpenAICompatibleProvider(
        provider_name="groq",
        api_key="sk-test",
        base_url="https://api.groq.com/openai/v1",
    )

    with pytest.raises(ProviderError) as exc_info:
        provider.generate(model="nonexistent-model", prompt="hi", max_retries=2)

    assert calls["count"] == 1
    assert exc_info.value.category == "model_not_found"
    assert exc_info.value.status_code == 404
    assert exc_info.value.retryable is False
    assert exc_info.value.retry_count == 0


def test_openai_rate_limit_429_retry_backoff_and_retry_after(monkeypatch):
    sleep_delays = []
    monkeypatch.setattr(openai_mod.time, "sleep", lambda s: sleep_delays.append(s))
    monkeypatch.setattr(openai_mod.random, "random", lambda: 0.5)  # jitter factor = 1.0

    calls = {"count": 0}

    def fake_create(**kwargs):
        calls["count"] += 1
        if calls["count"] <= 2:
            raise openai.RateLimitError(
                "Too many requests",
                response=_make_httpx_response(429, headers={"Retry-After": "3"}),
                body={"error": "rate_limit"},
            )
        return _make_openai_completion(content="Paris")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    monkeypatch.setattr(openai_mod, "OpenAI", lambda **kwargs: fake_client)

    provider = openai_mod.OpenAICompatibleProvider(
        provider_name="openrouter",
        api_key="sk-test",
        base_url="https://openrouter.ai/api/v1",
    )
    resp = provider.generate(model="test:free", prompt="Capital of France?", max_retries=2)

    assert resp.text == "Paris"
    assert resp.retry_count == 2
    assert calls["count"] == 3
    assert sleep_delays == [3.0, 3.0]

    # Without Retry-After, verify retry_backoff_seconds + exhaustion
    sleep_delays.clear()
    calls["count"] = 0

    def always_429(**kwargs):
        calls["count"] += 1
        raise openai.RateLimitError(
            "Rate limited",
            response=_make_httpx_response(429),
            body=None,
        )

    fake_client.chat.completions.create = always_429
    with pytest.raises(ProviderError) as exc_info:
        provider.generate(
            model="test:free",
            prompt="Capital of France?",
            options=GenerationOptions(max_retries=2, retry_backoff_seconds=0.5),
        )

    assert calls["count"] == 3
    assert sleep_delays == [0.5, 1.0]
    assert exc_info.value.category == "rate_limit"
    assert exc_info.value.status_code == 429
    assert exc_info.value.retryable is True
    assert exc_info.value.retry_count == 2


def test_openai_server_error_5xx_retry(monkeypatch):
    sleep_delays = []
    monkeypatch.setattr(openai_mod.time, "sleep", lambda s: sleep_delays.append(s))
    monkeypatch.setattr(openai_mod.random, "random", lambda: 0.5)

    calls = {"count": 0}

    def fake_create(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise openai.InternalServerError(
                "Service unavailable",
                response=_make_httpx_response(503),
                body={"error": "overloaded"},
            )
        return _make_openai_completion(content="Recovered")

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create))
    )
    monkeypatch.setattr(openai_mod, "OpenAI", lambda **kwargs: fake_client)

    provider = openai_mod.OpenAICompatibleProvider(
        provider_name="nvidia",
        api_key="sk-test",
        base_url="https://integrate.api.nvidia.com/v1",
    )
    resp = provider.generate(model="m", prompt="p", max_retries=2)
    assert resp.text == "Recovered"
    assert resp.retry_count == 1
    assert sleep_delays == [1.0]

    # Exhaustion check
    calls["count"] = 0

    def always_503(**kwargs):
        calls["count"] += 1
        raise openai.InternalServerError(
            "Still 503",
            response=_make_httpx_response(503),
            body=None,
        )

    fake_client.chat.completions.create = always_503
    with pytest.raises(ProviderError) as exc_info:
        provider.generate(model="m", prompt="p", max_retries=1)

    assert exc_info.value.category == "server_error"
    assert exc_info.value.status_code == 503
    assert exc_info.value.retryable is True
    assert exc_info.value.retry_count == 1


def test_openai_api_timeout_and_connection_error_retry(monkeypatch):
    req = httpx2.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    timeout_exc = openai.APITimeoutError(request=req)
    conn_exc = openai.APIConnectionError(request=req)

    # Confirm SDK MRO gap that motivated explicit catching
    assert not isinstance(timeout_exc, TimeoutError)
    assert not isinstance(conn_exc, ConnectionError)

    sleep_delays = []
    monkeypatch.setattr(openai_mod.time, "sleep", lambda s: sleep_delays.append(s))

    for exc, expected_category in [
        (timeout_exc, "timeout"),
        (conn_exc, "connection_error"),
    ]:
        calls = {"count": 0}

        def fail_fn(**kwargs):
            calls["count"] += 1
            raise exc

        fake_client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=fail_fn))
        )
        monkeypatch.setattr(openai_mod, "OpenAI", lambda **kwargs: fake_client)

        provider = openai_mod.OpenAICompatibleProvider(
            provider_name="openrouter",
            api_key="sk-test",
            base_url="https://openrouter.ai/api/v1",
        )
        with pytest.raises(ProviderError) as exc_info:
            provider.generate(model="m", prompt="p", max_retries=2)

        assert calls["count"] == 3
        assert exc_info.value.category == expected_category
        assert exc_info.value.retryable is True
        assert exc_info.value.retry_count == 2


def test_openai_empty_and_malformed_response(monkeypatch):
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: None))
    )
    monkeypatch.setattr(openai_mod, "OpenAI", lambda **kwargs: fake_client)

    provider = openai_mod.OpenAICompatibleProvider(
        provider_name="openrouter",
        api_key="sk-test",
        base_url="https://openrouter.ai/api/v1",
    )

    # Empty string content
    fake_client.chat.completions.create = lambda **kw: _make_openai_completion(content="   ")
    resp = provider.generate(model="m", prompt="p")
    assert resp.text == "   "
    assert resp.api_status == "empty_response"

    # None content
    fake_client.chat.completions.create = lambda **kw: _make_openai_completion(content=None)
    resp_none = provider.generate(model="m", prompt="p")
    assert resp_none.text == ""
    assert resp_none.api_status == "empty_response"

    # Malformed choices=[]
    fake_client.chat.completions.create = lambda **kw: SimpleNamespace(choices=[])
    with pytest.raises(ProviderError) as exc_info:
        provider.generate(model="m", prompt="p")
    assert exc_info.value.category == "malformed_response"
    assert exc_info.value.retryable is False


def test_openai_reasoning_only_does_not_copy_to_text(monkeypatch):
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: _make_openai_completion(
                    content=None,
                    reasoning_content="Internal chain of thought",
                    reasoning_tokens=512,
                    finish_reason="length",
                )
            )
        )
    )
    monkeypatch.setattr(openai_mod, "OpenAI", lambda **kwargs: fake_client)

    provider = openai_mod.OpenAICompatibleProvider(
        provider_name="nvidia",
        api_key="sk-test",
        base_url="https://integrate.api.nvidia.com/v1",
    )
    resp = provider.generate(model="nvidia/nemotron-3.5-lightning-30b-a3b", prompt="Q")

    assert resp.text == ""
    assert "Internal chain of thought" not in resp.text
    assert resp.reasoning_text == "Internal chain of thought"
    assert resp.reasoning_tokens == 512
    assert resp.finish_reason == "length"
    assert resp.api_status == "empty_response"


def test_openai_truncated_finish_reason_length(monkeypatch):
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **kw: _make_openai_completion(
                    content="Canberra is",
                    finish_reason="length",
                )
            )
        )
    )
    monkeypatch.setattr(openai_mod, "OpenAI", lambda **kwargs: fake_client)

    provider = openai_mod.OpenAICompatibleProvider(
        provider_name="openrouter",
        api_key="sk-test",
        base_url="https://openrouter.ai/api/v1",
    )
    resp = provider.generate(model="m", prompt="Q")

    assert resp.text == "Canberra is"
    assert resp.finish_reason == "length"
    assert resp.api_status == "success"


def test_gemini_config_ms_timeout_and_retry(monkeypatch):
    sleep_delays = []
    monkeypatch.setattr(gemini_mod.time, "sleep", lambda s: sleep_delays.append(s))
    monkeypatch.setattr(gemini_mod.random, "random", lambda: 0.5)

    captured = []
    calls = {"count": 0}

    def fake_generate_content(*, model, contents, config):
        calls["count"] += 1
        captured.append((model, contents, config))
        if calls["count"] == 1:
            raise genai_errors.ServerError(503, {"error": {"message": "Overloaded"}})
        thought_part = SimpleNamespace(text="Thinking step", thought=True)
        answer_part = SimpleNamespace(text="Canberra", thought=False)
        return SimpleNamespace(
            text="Canberra",
            candidates=[
                SimpleNamespace(
                    content=SimpleNamespace(parts=[thought_part, answer_part]),
                    finish_reason="STOP",
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=12,
                candidates_token_count=3,
                thoughts_token_count=7,
            ),
            response_id="gem_req_1",
            model_version="gemini-2.5-flash-001",
            prompt_feedback=None,
            sdk_http_response=None,
        )

    fake_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=fake_generate_content)
    )
    monkeypatch.setattr(gemini_mod.genai, "Client", lambda **kwargs: fake_client)

    provider = gemini_mod.GeminiProvider(api_key="gem-key")
    resp = provider.generate(
        model="gemini-2.5-flash",
        prompt="Capital of Australia?",
        system_instruction="Answer concisely.",
        seed=123,
        timeout_seconds=15.0,
        max_retries=2,
        provider_params={"top_p": 0.95},
        extra_body={},  # must NOT crash GenerateContentConfig(extra='forbid')
    )

    assert resp.text == "Canberra"
    assert resp.reasoning_text == "Thinking step"
    assert resp.reasoning_tokens == 7
    assert resp.api_status == "success"
    assert resp.http_status == 200
    assert resp.retry_count == 1
    assert resp.request_id == "gem_req_1"
    assert sleep_delays == [1.0]

    _, _, cfg = captured[0]
    assert isinstance(cfg, genai_types.GenerateContentConfig)
    assert cfg.http_options.timeout == 15000
    assert cfg.http_options.retry_options.attempts == 1
    assert cfg.system_instruction == "Answer concisely."
    assert cfg.seed == 123
    assert cfg.top_p == 0.95

    # Auth error (401) must fail fast without retrying
    calls["count"] = 0
    fake_client.models.generate_content = MagicMock(
        side_effect=genai_errors.ClientError(401, {"error": {"message": "Bad key"}})
    )
    with pytest.raises(ProviderError) as auth_exc:
        provider.generate(model="gemini-2.5-flash", prompt="Q", max_retries=2)
    assert fake_client.models.generate_content.call_count == 1
    assert auth_exc.value.category == "auth_error"
    assert auth_exc.value.retryable is False

    # Empty response sets api_status == "empty_response" and never copies thought text
    fake_client.models.generate_content = lambda **kw: SimpleNamespace(
        text=None,
        candidates=[
            SimpleNamespace(
                content=SimpleNamespace(
                    parts=[SimpleNamespace(text="Hidden thought", thought=True)]
                ),
                finish_reason="MAX_TOKENS",
            )
        ],
        usage_metadata=None,
        response_id=None,
        model_version=None,
        prompt_feedback=None,
        sdk_http_response=None,
    )
    empty_resp = provider.generate(model="gemini-2.5-flash", prompt="Q")
    assert empty_resp.text == ""
    assert empty_resp.reasoning_text == "Hidden thought"
    assert empty_resp.api_status == "empty_response"

    # httpx2.TimeoutException is retried
    sleep_delays.clear()
    calls["count"] = 0

    def timeout_fn(**kw):
        calls["count"] += 1
        raise httpx2.TimeoutException("timed out")

    fake_client.models.generate_content = timeout_fn
    with pytest.raises(ProviderError) as timeout_exc:
        provider.generate(model="gemini-2.5-flash", prompt="Q", max_retries=1)
    assert calls["count"] == 2
    assert timeout_exc.value.category == "timeout"
    assert timeout_exc.value.retryable is True


def test_gemini_retry_after_reads_retry_info_body():
    error = SimpleNamespace(
        response=None,
        details={
            "error": {
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "31s",
                    }
                ]
            }
        },
    )
    assert gemini_mod.GeminiProvider._extract_retry_after(error) == 31.0

    json_error = SimpleNamespace(
        response=None,
        body='{"error":{"details":[{"retryDelay":"27.5s"}]}}',
    )
    assert gemini_mod.GeminiProvider._extract_retry_after(json_error) == 27.5


def test_ollama_config_factory_routing_and_offline_error(monkeypatch):
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435/v1")
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)

    statuses = provider_config.check_provider_configuration()
    assert statuses["ollama"] == "CONFIGURED (OPTIONAL KEY)"

    created_clients = []

    def fake_openai(**kwargs):
        created_clients.append(kwargs)
        req = httpx2.Request("POST", "http://127.0.0.1:11435/v1/chat/completions")
        return SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=MagicMock(side_effect=openai.APIConnectionError(request=req))
                )
            )
        )

    monkeypatch.setattr(openai_mod, "OpenAI", fake_openai)
    monkeypatch.setattr(openai_mod.time, "sleep", lambda _: None)

    provider = factory.get_provider("ollama")
    assert provider.provider_name == "ollama"
    assert provider.requires_api_key is False
    assert provider.base_url == "http://127.0.0.1:11435/v1"
    assert created_clients[0]["api_key"] == "ollama"
    assert created_clients[0]["max_retries"] == 0

    with pytest.raises(ProviderError) as exc_info:
        provider.generate(model="llama3.2", prompt="Hello", max_retries=1)

    assert exc_info.value.category == "connection_error"
    assert exc_info.value.retryable is True
    assert "127.0.0.1:11435" in exc_info.value.message

    # Factory overrides work too
    custom = factory.get_provider(
        "openrouter",
        api_key="override-key",
        base_url="https://custom.example.com/v1",
    )
    assert custom.base_url == "https://custom.example.com/v1"


def test_eligibility_classification_paid_blocking_and_persistence(tmp_path):
    catalog_path = tmp_path / "openrouter_catalog.json"
    catalog_path.write_text(
        json.dumps(
            [
                {
                    "provider": "openrouter",
                    "model_id": "openai/gpt-4o",
                    "pricing_status": "paid",
                    "prompt_price": 0.000005,
                    "completion_price": 0.000015,
                },
                {
                    "provider": "openrouter",
                    "model_id": "openrouter/free",
                    "pricing_status": "free_variant",
                    "prompt_price": 0.0,
                    "completion_price": 0.0,
                },
                {
                    "provider": "openrouter",
                    "model_id": "community/zero-model",
                    "pricing_status": "zero_price_check_account_requirements",
                    "prompt_price": 0.0,
                    "completion_price": 0.0,
                },
            ]
        ),
        encoding="utf-8",
    )

    free_or = check_model_eligibility(
        "openrouter",
        "dots-studio/dots-3-note-preview:free",
        catalog_path=catalog_path,
    )
    assert free_or.status == "explicitly_free"
    assert free_or.estimated_cost == 0.0
    assert free_or.allowed is True

    local_ollama = check_model_eligibility("ollama", "llama3.2", catalog_path=catalog_path)
    assert local_ollama.status == "explicitly_free"
    assert local_ollama.estimated_cost == 0.0

    nim = check_model_eligibility(
        "nvidia", "nvidia/nemotron-3-ultra-550b-a55b", catalog_path=catalog_path
    )
    assert nim.status == "free_tier"

    gem = check_model_eligibility("gemini", "models/gemini-2.5-flash", catalog_path=catalog_path)
    assert gem.status == "free_but_rate_limited"

    groq = check_model_eligibility("groq", "openai/gpt-oss-20b", catalog_path=catalog_path)
    assert groq.status == "free_but_rate_limited"

    with pytest.raises(ProviderError) as paid_exc:
        check_model_eligibility(
            "openrouter", "openai/gpt-4o", allow_paid=False, catalog_path=catalog_path
        )
    assert paid_exc.value.category == "permanent"
    assert paid_exc.value.retryable is False

    allowed_paid = check_model_eligibility(
        "openrouter", "openai/gpt-4o", allow_paid=True, catalog_path=catalog_path
    )
    assert allowed_paid.status == "paid"
    assert allowed_paid.allowed is True

    # Backward-compatible helper still works
    compat = explicit_free("dots-studio/dots-3-note-preview:free", "openrouter")
    assert compat.status == "explicitly_free"

    out_file = save_eligibility_results(
        [free_or, local_ollama, nim, gem, groq, classify_model_eligibility("openrouter", "openai/gpt-4o", catalog_path=catalog_path)],
        output_path=tmp_path / "model_eligibility.json",
    )
    loaded = load_eligibility_results(out_file)
    assert loaded["total_models"] == 6
    assert loaded["generated_at"]
    assert loaded["summary"]["by_provider"]["openrouter"] == 2


def test_discovery_filtering_timestamps_and_offline_ollama(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or")
    monkeypatch.setenv("NVIDIA_API_KEY", "sk-nv")
    monkeypatch.setenv("GROQ_API_KEY", "sk-gq")
    monkeypatch.setenv("GEMINI_API_KEY", "sk-gm")

    def fake_openai_for_discovery(**kwargs):
        base_url = kwargs.get("base_url", "")
        if "11434" in str(base_url):
            req = httpx2.Request("GET", "http://localhost:11434/v1/models")
            return SimpleNamespace(
                models=SimpleNamespace(
                    list=MagicMock(side_effect=openai.APIConnectionError(request=req))
                )
            )
        if "openrouter" in str(base_url):
            ids = [
                "dots-studio/dots-3-note-preview:free",
                "dots-studio/dots-3-note-preview:batch",
                "google/gemini-3.1-flash-image",
                "openai/gpt-audio",
                "openai/gpt-oss-safeguard-20b",
            ]
        elif "nvidia" in str(base_url):
            ids = [
                "nvidia/nemotron-3-ultra-550b-a55b",
                "nvidia/embed-qa-4",
                "nvidia/llama-3.1-nemoguard-8b-topic-control",
            ]
        else:
            ids = [
                "openai/gpt-oss-20b",
                "whisper-large-v3",
                "canopylabs/orpheus-v1-english",
                "meta-llama/llama-prompt-guard-2-86m",
            ]
        return SimpleNamespace(
            models=SimpleNamespace(
                list=lambda: SimpleNamespace(data=[SimpleNamespace(id=m) for m in ids])
            )
        )

    monkeypatch.setattr(discovery, "OpenAI", fake_openai_for_discovery)
    monkeypatch.setattr(
        discovery.genai,
        "Client",
        lambda **kw: SimpleNamespace(
            models=SimpleNamespace(
                list=lambda: [
                    SimpleNamespace(
                        name="models/gemini-2.5-flash",
                        display_name="Gemini 2.5 Flash",
                        supported_actions=["generateContent"],
                    ),
                    SimpleNamespace(
                        name="models/gemini-embedding-001",
                        display_name="Gemini Embedding 001",
                        supported_actions=["embedContent"],
                    ),
                    SimpleNamespace(
                        name="models/gemini-2.5-flash-image",
                        display_name="Nano Banana",
                        supported_actions=["generateContent"],
                    ),
                ]
            )
        ),
    )

    # Offline Ollama returns [] cleanly without raising
    assert discovery.discover_ollama() == []

    filtered = discovery.discover_all_models(output_dir=tmp_path)
    returned_ids = {(m["provider"], m["model_id"]) for m in filtered}
    assert returned_ids == {
        ("openrouter", "dots-studio/dots-3-note-preview:free"),
        ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"),
        ("groq", "openai/gpt-oss-20b"),
        ("gemini", "models/gemini-2.5-flash"),
    }
    assert all(m.get("discovered_at") for m in filtered)

    discovered_list = json.loads((tmp_path / "discovered_models.json").read_text(encoding="utf-8"))
    assert isinstance(discovered_list, list)
    assert len(discovered_list) == 4

    catalog = json.loads((tmp_path / "model_catalog.json").read_text(encoding="utf-8"))
    assert catalog["total_raw"] == 15
    assert catalog["total_filtered"] == 4
    assert catalog["excluded_count"] == 11
    assert catalog["discovered_at"]

    # Also test openrouter_catalog filtering + timestamp
    fake_or_payload = {
        "data": [
            {
                "id": "dots-studio/dots-3-note-preview:free",
                "name": "Dots3",
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                "pricing": {"prompt": "0", "completion": "0", "request": "0"},
            },
            {
                "id": "google/lyria-3-pro-preview",
                "name": "Lyria",
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text", "audio"]},
                "pricing": {"prompt": "0", "completion": "0", "request": "0"},
            },
            {
                "id": "openai/gpt-oss-safeguard-20b",
                "name": "Safeguard",
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                "pricing": {"prompt": "0.0001", "completion": "0.0001"},
            },
        ]
    }
    monkeypatch.setattr(
        openrouter_catalog.requests,
        "get",
        lambda *args, **kwargs: SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: fake_or_payload,
        ),
    )
    or_catalog = openrouter_catalog.build_catalog()
    assert [m["model_id"] for m in or_catalog] == ["dots-studio/dots-3-note-preview:free"]
    assert or_catalog[0]["discovered_at"]


@pytest.mark.parametrize("blank_val", ["", "   ", "\t\n"])
def test_config_whitespace_env_normalization_and_reload(monkeypatch, blank_val):
    monkeypatch.setenv("OLLAMA_BASE_URL", blank_val)
    monkeypatch.setenv("OLLAMA_API_KEY", blank_val)
    monkeypatch.setenv("OPENROUTER_API_KEY", blank_val)
    monkeypatch.setenv("NVIDIA_API_KEY", blank_val)
    monkeypatch.setenv("GROQ_API_KEY", blank_val)
    monkeypatch.setenv("GEMINI_API_KEY", blank_val)

    try:
        # Dynamic lookup without module reload
        ollama_cfg = provider_config.get_provider_config("ollama")
        assert ollama_cfg["base_url"] == provider_config.DEFAULT_OLLAMA_BASE_URL
        assert ollama_cfg["api_key"] is None

        for hosted in ("openrouter", "nvidia", "groq", "gemini"):
            assert provider_config.get_provider_config(hosted)["api_key"] is None

        statuses = provider_config.check_provider_configuration()
        assert statuses["ollama"] == "CONFIGURED (OPTIONAL KEY)"
        for hosted in ("openrouter", "nvidia", "groq", "gemini"):
            assert statuses[hosted] == "MISSING"

        # Module reload path
        importlib.reload(provider_config)
        assert provider_config.PROVIDERS["ollama"]["base_url"] == "http://localhost:11434/v1"
        assert provider_config.PROVIDERS["ollama"]["api_key"] is None
        assert provider_config.get_provider_config("ollama")["base_url"] == "http://localhost:11434/v1"
        for hosted in ("openrouter", "nvidia", "groq", "gemini"):
            assert provider_config.PROVIDERS[hosted]["api_key"] is None
    finally:
        monkeypatch.undo()
        importlib.reload(provider_config)
        importlib.reload(factory)


def test_factory_whitespace_base_url_and_empty_hosted_api_key(monkeypatch):
    created_clients = []
    monkeypatch.setattr(
        openai_mod,
        "OpenAI",
        lambda **kwargs: created_clients.append(kwargs)
        or SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace())),
    )

    monkeypatch.setenv("OLLAMA_BASE_URL", "   ")
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)

    ollama_blank = factory.get_provider("ollama", base_url="   ")
    assert ollama_blank.base_url == "http://localhost:11434/v1"
    assert created_clients[-1]["base_url"] == "http://localhost:11434/v1"
    assert created_clients[-1]["api_key"] == "ollama"

    ollama_empty = factory.get_provider("ollama", base_url="")
    assert ollama_empty.base_url == "http://localhost:11434/v1"

    ollama_trimmed = factory.get_provider("ollama", base_url="  http://127.0.0.1:11435/v1  ")
    assert ollama_trimmed.base_url == "http://127.0.0.1:11435/v1"

    # Hosted providers must still raise ValueError on explicit empty or whitespace api_key
    # and when env var is whitespace-only.
    for hosted in ("openrouter", "nvidia", "groq", "gemini"):
        with pytest.raises(ValueError):
            factory.get_provider(hosted, api_key="")
        with pytest.raises(ValueError):
            factory.get_provider(hosted, api_key="   ")

    monkeypatch.setenv("OPENROUTER_API_KEY", "   ")
    with pytest.raises(ValueError):
        factory.get_provider("openrouter")

