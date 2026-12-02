"""Offline-deterministic fixtures and isolation guards for the E2E suite.

All network SDKs, HTTP calls, sleeping, and production result/DB paths are
isolated by default unless a test is explicitly marked with ``@pytest.mark.live``.
"""

from __future__ import annotations

import functools
import inspect
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import httpx2
import pytest
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _is_prod_results_path(path: str | Path, *subparts: str) -> bool:
    try:
        target = Path(path).resolve()
    except OSError:
        return False
    prod = (PROJECT_ROOT / "results").joinpath(*subparts).resolve()
    return target == prod


def _is_prod_db_path(path: str | Path) -> bool:
    return _is_prod_results_path(path, "benchmark.db")


def _is_prod_checkpoints_dir(directory: str | Path) -> bool:
    return _is_prod_results_path(directory, "checkpoints")


@pytest.fixture
def sleep_recorder() -> list[float]:
    """Collects sleep durations passed to ``time.sleep`` during a test."""
    return []


@pytest.fixture(autouse=True)
def offline_isolation_guard(request, monkeypatch, tmp_path, sleep_recorder):
    """Enforce 100% offline-deterministic isolation unless ``@pytest.mark.live``."""
    if request.node.get_closest_marker("live") is not None:
        yield
        return

    # Deterministic dummy API keys (Ollama intentionally remains keyless by default)
    dummy_env = {
        "OPENROUTER_API_KEY": "test-openrouter-key",
        "NVIDIA_API_KEY": "test-nvidia-key",
        "GROQ_API_KEY": "test-groq-key",
        "GEMINI_API_KEY": "test-gemini-key",
        "OLLAMA_BASE_URL": "http://localhost:11434/v1",
    }
    for key, value in dummy_env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)

    # Sync providers.config.PROVIDERS if already imported in this process
    if "providers.config" in sys.modules:
        cfg_mod = sys.modules["providers.config"]
        providers_dict = getattr(cfg_mod, "PROVIDERS", None)
        if isinstance(providers_dict, dict):
            for prov_name, env_key in (
                ("openrouter", "OPENROUTER_API_KEY"),
                ("nvidia", "NVIDIA_API_KEY"),
                ("groq", "GROQ_API_KEY"),
                ("gemini", "GEMINI_API_KEY"),
            ):
                if prov_name in providers_dict and isinstance(providers_dict[prov_name], dict):
                    monkeypatch.setitem(providers_dict[prov_name], "api_key", dummy_env[env_key])

    # Patch time.sleep globally (preserving Streamlit's internal 1ms polling yields)
    orig_sleep = time.sleep

    def _fake_sleep(seconds: float) -> None:
        caller_file = sys._getframe(1).f_code.co_filename
        if "streamlit" in caller_file:
            orig_sleep(seconds)
            return
        sleep_recorder.append(float(seconds))

    monkeypatch.setattr(time, "sleep", _fake_sleep)
    if "providers.openai_compatible" in sys.modules:
        mod = sys.modules["providers.openai_compatible"]
        if hasattr(mod, "sleep_time"):
            monkeypatch.setattr(mod.sleep_time, "sleep", _fake_sleep)

    # Block live HTTP requests via requests & urllib
    def _blocked_requests_request(self, method, url, *args, **kwargs):
        raise RuntimeError(f"Live HTTP request blocked in offline E2E suite: {method} {url}")

    def _blocked_urlopen(url, *args, **kwargs):
        raise RuntimeError(f"Live urllib request blocked in offline E2E suite: {url}")

    monkeypatch.setattr(requests.Session, "request", _blocked_requests_request)
    import urllib.request

    monkeypatch.setattr(urllib.request, "urlopen", _blocked_urlopen)

    # Default guard stubs for openai.OpenAI and google.genai.Client
    import openai
    from google import genai

    class _BlockedOpenAIClient:
        def __init__(self, api_key=None, base_url=None, **kwargs):
            self.api_key = api_key
            self.base_url = base_url
            self.kwargs = kwargs
            self.chat = SimpleNamespace(
                completions=SimpleNamespace(create=self._blocked_create)
            )
            self.models = SimpleNamespace(list=self._blocked_list)

        def _blocked_create(self, **kwargs):
            raise RuntimeError("Unmocked openai.OpenAI chat.completions.create call blocked")

        def _blocked_list(self, **kwargs):
            raise RuntimeError("Unmocked openai.OpenAI models.list call blocked")

    class _BlockedGeminiClient:
        def __init__(self, api_key=None, **kwargs):
            self.api_key = api_key
            self.kwargs = kwargs
            self.models = SimpleNamespace(
                generate_content=self._blocked_generate,
                list=self._blocked_list,
            )

        def _blocked_generate(self, **kwargs):
            raise RuntimeError("Unmocked google.genai.Client.models.generate_content call blocked")

        def _blocked_list(self, **kwargs):
            raise RuntimeError("Unmocked google.genai.Client.models.list call blocked")

    monkeypatch.setattr(openai, "OpenAI", _BlockedOpenAIClient)
    monkeypatch.setattr(genai, "Client", _BlockedGeminiClient)

    for mod_name in ("providers.openai_compatible", "providers.discovery"):
        if mod_name in sys.modules and hasattr(sys.modules[mod_name], "OpenAI"):
            monkeypatch.setattr(sys.modules[mod_name], "OpenAI", _BlockedOpenAIClient)
    for mod_name in ("providers.gemini", "providers.discovery"):
        if mod_name in sys.modules and hasattr(sys.modules[mod_name], "genai"):
            monkeypatch.setattr(sys.modules[mod_name].genai, "Client", _BlockedGeminiClient)

    # Guard production SQLite DB & checkpoint directories from accidental writes
    import storage.database as storage_db_mod

    orig_db_init = storage_db_mod.BenchmarkDatabase.__init__

    def _guarded_db_init(self, path="results/benchmark.db"):
        if _is_prod_db_path(path):
            path = tmp_path / "guarded_benchmark.db"
        orig_db_init(self, path=path)

    monkeypatch.setattr(storage_db_mod.BenchmarkDatabase, "__init__", _guarded_db_init)

    import experiments.checkpoint as checkpoint_mod

    orig_checkpoint_path = checkpoint_mod.checkpoint_path

    def _guarded_checkpoint_path(experiment_id: str, directory="results/checkpoints"):
        if _is_prod_checkpoints_dir(directory):
            directory = tmp_path / "guarded_checkpoints"
        return orig_checkpoint_path(experiment_id, directory=directory)

    monkeypatch.setattr(checkpoint_mod, "checkpoint_path", _guarded_checkpoint_path)

    # Guard production results/experiments, results/reports, and results/model_eligibility.json
    import experiments.run_benchmark as rb_mod

    if hasattr(rb_mod, "save_results"):
        orig_save_results = rb_mod.save_results
        save_sig = inspect.signature(orig_save_results)

        @functools.wraps(orig_save_results)
        def _guarded_save_results(*args, **kwargs):
            bound = save_sig.bind(*args, **kwargs)
            bound.apply_defaults()
            out_dir = bound.arguments.get("output_dir")
            if out_dir is not None and _is_prod_results_path(out_dir, "experiments"):
                bound.arguments["output_dir"] = tmp_path / "guarded_experiments"
            return orig_save_results(*bound.args, **bound.kwargs)

        monkeypatch.setattr(rb_mod, "save_results", _guarded_save_results)

    if hasattr(rb_mod, "run_benchmark"):
        orig_run_benchmark = rb_mod.run_benchmark
        rb_sig = inspect.signature(orig_run_benchmark)
        if any(p in rb_sig.parameters for p in ("output_dir", "db_path", "checkpoint_dir")):
            @functools.wraps(orig_run_benchmark)
            def _guarded_run_benchmark(*args, **kwargs):
                bound = rb_sig.bind(*args, **kwargs)
                bound.apply_defaults()
                if "output_dir" in bound.arguments:
                    val = bound.arguments["output_dir"]
                    if val is not None and _is_prod_results_path(val, "experiments"):
                        bound.arguments["output_dir"] = tmp_path / "guarded_experiments"
                if "db_path" in bound.arguments:
                    val = bound.arguments["db_path"]
                    if val is not None and _is_prod_db_path(val):
                        bound.arguments["db_path"] = tmp_path / "guarded_benchmark.db"
                if "checkpoint_dir" in bound.arguments:
                    val = bound.arguments["checkpoint_dir"]
                    if val is not None and _is_prod_checkpoints_dir(val):
                        bound.arguments["checkpoint_dir"] = tmp_path / "guarded_checkpoints"
                return orig_run_benchmark(*bound.args, **bound.kwargs)

            monkeypatch.setattr(rb_mod, "run_benchmark", _guarded_run_benchmark)

    import reporting.report_generator as report_mod

    if hasattr(report_mod, "generate_report"):
        orig_generate_report = report_mod.generate_report
        report_sig = inspect.signature(orig_generate_report)

        @functools.wraps(orig_generate_report)
        def _guarded_generate_report(*args, **kwargs):
            bound = report_sig.bind(*args, **kwargs)
            bound.apply_defaults()
            out_dir = bound.arguments.get("output_dir")
            if out_dir is not None and _is_prod_results_path(out_dir, "reports"):
                bound.arguments["output_dir"] = tmp_path / "guarded_reports"
            db_arg = bound.arguments.get("db_path")
            if db_arg is not None and _is_prod_db_path(db_arg):
                bound.arguments["db_path"] = tmp_path / "guarded_benchmark.db"
            return orig_generate_report(*bound.args, **bound.kwargs)

        monkeypatch.setattr(report_mod, "generate_report", _guarded_generate_report)

    import providers.eligibility as elig_mod

    if hasattr(elig_mod, "save_eligibility_results"):
        orig_save_elig = elig_mod.save_eligibility_results
        elig_sig = inspect.signature(orig_save_elig)

        @functools.wraps(orig_save_elig)
        def _guarded_save_elig(*args, **kwargs):
            bound = elig_sig.bind(*args, **kwargs)
            bound.apply_defaults()
            out_path = bound.arguments.get("output_path")
            if out_path is not None and _is_prod_results_path(out_path, "model_eligibility.json"):
                bound.arguments["output_path"] = tmp_path / "guarded_model_eligibility.json"
            return orig_save_elig(*bound.args, **bound.kwargs)

        monkeypatch.setattr(elig_mod, "save_eligibility_results", _guarded_save_elig)

    yield


@pytest.fixture
def isolated_env(tmp_path) -> SimpleNamespace:
    """Provides isolated ``tmp_path`` subdirectories for DB, checkpoints, runs, reports."""
    paths = SimpleNamespace(
        root=tmp_path,
        db_path=tmp_path / "benchmark.db",
        checkpoints_dir=tmp_path / "checkpoints",
        experiments_dir=tmp_path / "experiments",
        reports_dir=tmp_path / "reports",
        catalog_path=tmp_path / "model_catalog.json",
        eligibility_path=tmp_path / "model_eligibility.json",
    )
    for attr in ("checkpoints_dir", "experiments_dir", "reports_dir"):
        getattr(paths, attr).mkdir(parents=True, exist_ok=True)
    return paths


class SDKHelpers:
    """Factory helpers for realistic OpenAI & Google GenAI responses and exceptions."""

    @staticmethod
    def make_openai_chat_response(
        content: str | None = "Canberra",
        *,
        reasoning_content: str | None = None,
        finish_reason: str = "stop",
        prompt_tokens: int = 12,
        completion_tokens: int = 4,
        reasoning_tokens: int | None = None,
        request_id: str = "req-test-001",
    ) -> SimpleNamespace:
        message = SimpleNamespace(content=content, reasoning_content=reasoning_content)
        choice = SimpleNamespace(message=message, finish_reason=finish_reason)
        details = (
            SimpleNamespace(reasoning_tokens=reasoning_tokens)
            if reasoning_tokens is not None
            else None
        )
        usage = SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            completion_tokens_details=details,
        )
        return SimpleNamespace(
            id=request_id,
            _request_id=request_id,
            choices=[choice],
            usage=usage,
        )

    @staticmethod
    def make_openai_status_error(
        status_code: int,
        message: str = "API error",
        *,
        retry_after: str | None = None,
        body: Any = None,
    ):
        import openai

        headers = {}
        if retry_after is not None:
            headers["Retry-After"] = str(retry_after)
        req = httpx2.Request("POST", "https://api.example.com/v1/chat/completions")
        resp = httpx2.Response(status_code=status_code, headers=headers, request=req)
        return openai.APIStatusError(
            message,
            response=resp,
            body=body if body is not None else {"error": {"message": message}},
        )

    @staticmethod
    def make_openai_timeout_error(url: str = "https://api.example.com/v1/chat/completions"):
        import openai

        req = httpx2.Request("POST", url)
        return openai.APITimeoutError(request=req)

    @staticmethod
    def make_openai_connection_error(
        message: str = "Connection error.",
        url: str = "https://api.example.com/v1/chat/completions",
    ):
        import openai

        req = httpx2.Request("POST", url)
        return openai.APIConnectionError(message=message, request=req)

    @staticmethod
    def make_gemini_response(
        text: str | None = "Canberra",
        *,
        thought_text: str | None = None,
        finish_reason: str = "STOP",
        prompt_token_count: int = 10,
        candidates_token_count: int = 4,
        thoughts_token_count: int | None = None,
        response_id: str = "gem-req-001",
    ) -> SimpleNamespace:
        parts = []
        if thought_text is not None:
            parts.append(SimpleNamespace(text=thought_text, thought=True))
        if text is not None and text != "":
            parts.append(SimpleNamespace(text=text, thought=False))
        candidate = SimpleNamespace(
            finish_reason=finish_reason,
            content=SimpleNamespace(parts=parts),
        )
        usage_metadata = SimpleNamespace(
            prompt_token_count=prompt_token_count,
            candidates_token_count=candidates_token_count,
            thoughts_token_count=thoughts_token_count,
        )
        return SimpleNamespace(
            text=text,
            candidates=[candidate],
            usage_metadata=usage_metadata,
            response_id=response_id,
        )

    @staticmethod
    def make_gemini_client_error(code: int = 429, message: str = "Resource exhausted"):
        from google.genai import errors as genai_errors

        return genai_errors.ClientError(code, {"error": {"message": message}}, None)

    @staticmethod
    def make_gemini_server_error(code: int = 503, message: str = "Service unavailable"):
        from google.genai import errors as genai_errors

        return genai_errors.ServerError(code, {"error": {"message": message}}, None)

    @staticmethod
    def make_gemini_api_error(code: int = 500, message: str = "Internal error"):
        from google.genai import errors as genai_errors

        return genai_errors.APIError(code, {"error": {"message": message}}, None)


@pytest.fixture
def sdk_helpers() -> SDKHelpers:
    return SDKHelpers()


@pytest.fixture
def fake_openai_factory(monkeypatch):
    """Install a scripted fake ``openai.OpenAI`` client tracking all calls."""

    def _install(
        handler: Callable[[dict[str, Any]], Any] | list[Any] | None = None,
        *,
        models_by_base_url: dict[str, list[str]] | list[str] | None = None,
        models_error_base_urls: set[str] | None = None,
    ) -> SimpleNamespace:
        import openai

        state = SimpleNamespace(
            calls=[],
            client_inits=[],
            models_calls=[],
        )
        script = list(handler) if isinstance(handler, list) else None
        cursor = {"idx": 0}

        class _FakeOpenAI:
            def __init__(self, api_key=None, base_url=None, **kwargs):
                self.api_key = api_key
                self.base_url = base_url
                state.client_inits.append(
                    {"api_key": api_key, "base_url": base_url, "kwargs": kwargs}
                )
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )
                self.models = SimpleNamespace(list=self._list_models)

            def _create(self, **kwargs):
                call_record = {
                    "api_key": self.api_key,
                    "base_url": self.base_url,
                    **kwargs,
                }
                state.calls.append(call_record)
                if script is not None:
                    item = script[cursor["idx"]]
                    cursor["idx"] += 1
                    if isinstance(item, BaseException):
                        raise item
                    if callable(item):
                        result = item(call_record)
                        if isinstance(result, BaseException):
                            raise result
                        return result
                    return item
                if callable(handler):
                    result = handler(call_record)
                    if isinstance(result, BaseException):
                        raise result
                    return result
                return SDKHelpers.make_openai_chat_response()

            def _list_models(self):
                state.models_calls.append({"base_url": self.base_url, "api_key": self.api_key})
                if models_error_base_urls and any(
                    marker in str(self.base_url or "") for marker in models_error_base_urls
                ):
                    raise SDKHelpers.make_openai_connection_error(url=str(self.base_url or ""))
                if isinstance(models_by_base_url, dict):
                    ids = []
                    for key, val in models_by_base_url.items():
                        if key in str(self.base_url or ""):
                            ids = val
                            break
                elif isinstance(models_by_base_url, list):
                    ids = models_by_base_url
                else:
                    ids = []
                return SimpleNamespace(data=[SimpleNamespace(id=mid) for mid in ids])

        monkeypatch.setattr(openai, "OpenAI", _FakeOpenAI)
        for mod_name in ("providers.openai_compatible", "providers.discovery"):
            if mod_name in sys.modules and hasattr(sys.modules[mod_name], "OpenAI"):
                monkeypatch.setattr(sys.modules[mod_name], "OpenAI", _FakeOpenAI)

        return state

    return _install


@pytest.fixture
def fake_gemini_factory(monkeypatch):
    """Install a scripted fake ``google.genai.Client`` tracking all calls."""

    def _install(
        handler: Callable[[dict[str, Any]], Any] | list[Any] | None = None,
        *,
        models_list: list[tuple[str, str]] | list[str] | None = None,
        raise_on_list: BaseException | None = None,
    ) -> SimpleNamespace:
        from google import genai

        state = SimpleNamespace(
            calls=[],
            client_inits=[],
            models_calls=[],
        )
        script = list(handler) if isinstance(handler, list) else None
        cursor = {"idx": 0}

        class _FakeGeminiClient:
            def __init__(self, api_key=None, **kwargs):
                self.api_key = api_key
                state.client_inits.append({"api_key": api_key, "kwargs": kwargs})
                self.models = SimpleNamespace(
                    generate_content=self._generate_content,
                    list=self._list_models,
                )

            def _generate_content(self, **kwargs):
                call_record = {"api_key": self.api_key, **kwargs}
                state.calls.append(call_record)
                if script is not None:
                    item = script[cursor["idx"]]
                    cursor["idx"] += 1
                    if isinstance(item, BaseException):
                        raise item
                    if callable(item):
                        result = item(call_record)
                        if isinstance(result, BaseException):
                            raise result
                        return result
                    return item
                if callable(handler):
                    result = handler(call_record)
                    if isinstance(result, BaseException):
                        raise result
                    return result
                return SDKHelpers.make_gemini_response()

            def _list_models(self):
                state.models_calls.append({"api_key": self.api_key})
                if raise_on_list is not None:
                    raise raise_on_list
                items = []
                for entry in models_list or []:
                    if isinstance(entry, tuple):
                        name, display = entry
                    else:
                        name, display = entry, entry
                    items.append(SimpleNamespace(name=name, display_name=display))
                return items

        monkeypatch.setattr(genai, "Client", _FakeGeminiClient)
        for mod_name in ("providers.gemini", "providers.discovery"):
            if mod_name in sys.modules and hasattr(sys.modules[mod_name], "genai"):
                monkeypatch.setattr(sys.modules[mod_name].genai, "Client", _FakeGeminiClient)

        return state

    return _install


@pytest.fixture
def fake_http_catalog_factory(monkeypatch):
    """Install a fake HTTP responder for OpenRouter catalog / HTTP discovery."""

    def _install(
        payload_or_handler: Any,
        *,
        status_code: int = 200,
    ) -> SimpleNamespace:
        state = SimpleNamespace(calls=[])

        def _fake_get(url, headers=None, params=None, timeout=None, **kwargs):
            state.calls.append(
                {"method": "GET", "url": url, "headers": headers, "params": params, "timeout": timeout}
            )
            if callable(payload_or_handler):
                result = payload_or_handler(url, headers=headers, params=params, timeout=timeout)
                if isinstance(result, BaseException):
                    raise result
                data = result
            elif isinstance(payload_or_handler, BaseException):
                raise payload_or_handler
            else:
                data = payload_or_handler

            resp = SimpleNamespace(
                status_code=status_code,
                json=lambda: data,
                text=json.dumps(data),
                raise_for_status=lambda: _raise_if_err(status_code),
            )
            return resp

        def _raise_if_err(code: int):
            if code >= 400:
                raise requests.HTTPError(f"HTTP {code}")

        monkeypatch.setattr(requests, "get", _fake_get)
        return state

    return _install
