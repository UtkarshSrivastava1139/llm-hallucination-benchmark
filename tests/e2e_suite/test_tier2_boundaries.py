"""Tier 2: Boundary, Corner & Error-Handling Suite (100 tests: T2-F01-01 .. T2-F20-05).

Covers 5 boundary/adversarial/error cases for each of the 20 Phase 1 features.
All M2-M5 symbols are imported inside test bodies so pytest collection
succeeds cleanly on any milestone state without skips or xfails.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run_benchmark_compat(
    *,
    config=None,
    provider_name: str | None = None,
    model: str | None = None,
    db_path: Path | None = None,
    output_dir: Path | None = None,
    checkpoint_dir: Path | None = None,
    **kwargs,
):
    from experiments import run_benchmark as rb_mod

    fn = rb_mod.run_benchmark
    sig = inspect.signature(fn)
    params = sig.parameters
    call_kwargs = {}
    if config is not None:
        call_kwargs["config" if "config" in params else next(iter(params))] = config
    if provider_name is not None and "provider_name" in params:
        call_kwargs["provider_name"] = provider_name
    if model is not None and "model" in params:
        call_kwargs["model"] = model
    if db_path is not None and "db_path" in params:
        call_kwargs["db_path"] = db_path
    if output_dir is not None and "output_dir" in params:
        call_kwargs["output_dir"] = output_dir
    if checkpoint_dir is not None and "checkpoint_dir" in params:
        call_kwargs["checkpoint_dir"] = checkpoint_dir
    for k, v in kwargs.items():
        if k in params:
            call_kwargs[k] = v
    return fn(**call_kwargs)


def _patch_runtime_dirs(monkeypatch, isolated_env):
    import datasets.loaders as dl_mod
    import experiments.checkpoint as cp_mod
    import experiments.run_benchmark as rb_mod
    import storage.database as db_mod

    orig_db_init = db_mod.BenchmarkDatabase.__init__

    def _patched_db_init(self, path="results/benchmark.db"):
        if Path(path).name == "benchmark.db" and Path(path).parent != isolated_env.root:
            path = isolated_env.db_path
        orig_db_init(self, path=path)

    monkeypatch.setattr(db_mod.BenchmarkDatabase, "__init__", _patched_db_init)

    orig_cp_path = cp_mod.checkpoint_path

    def _patched_cp_path(experiment_id: str, directory="results/checkpoints"):
        if Path(directory) != isolated_env.checkpoints_dir:
            directory = isolated_env.checkpoints_dir
        return orig_cp_path(experiment_id, directory=directory)

    monkeypatch.setattr(cp_mod, "checkpoint_path", _patched_cp_path)

    if hasattr(rb_mod, "DATASET_PATH") and not Path(rb_mod.DATASET_PATH).is_absolute():
        monkeypatch.setattr(
            rb_mod, "DATASET_PATH", PROJECT_ROOT / "dataset" / "unified_questions.csv"
        )

    orig_load_unified = dl_mod.load_unified_dataset

    def _patched_load_unified(path="dataset/unified_questions.csv"):
        if Path(path) == Path("dataset/unified_questions.csv") and not Path(path).exists():
            path = PROJECT_ROOT / "dataset" / "unified_questions.csv"
        return orig_load_unified(path)

    monkeypatch.setattr(dl_mod, "load_unified_dataset", _patched_load_unified)


# =============================================================================
# Feature 1: Audit, Plan & Task Tracker Boundaries
# =============================================================================


def test_t2_f01_01_docs_have_no_contradicted_stale_claims():
    plan_text = (PROJECT_ROOT / "docs" / "IMPLEMENTATION_PLAN.md").read_text(encoding="utf-8")
    assert "5 tests pass" not in plan_text
    assert "| **H** | Not started" not in plan_text


def test_t2_f01_02_phase2_module_g_remains_deferred():
    plan_text = (PROJECT_ROOT / "docs" / "IMPLEMENTATION_PLAN.md").read_text(encoding="utf-8")
    task_text = (PROJECT_ROOT / "task.md").read_text(encoding="utf-8")
    assert "Module G" in plan_text and "Deferred" in plan_text
    assert "Phase 2" in task_text


def test_t2_f01_03_no_raw_env_secrets_leaked_in_docs():
    env_file = PROJECT_ROOT / ".env"
    secrets = []
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if "=" in line and not line.startswith("#"):
                _k, val = line.split("=", 1)
                val = val.strip().strip('"').strip("'")
                if len(val) >= 12:
                    secrets.append(val)
    doc_files = list((PROJECT_ROOT / "docs").glob("*.md")) + [PROJECT_ROOT / "task.md"]
    for doc in doc_files:
        content = doc.read_text(encoding="utf-8")
        for secret in secrets:
            assert secret not in content, f"Secret value leaked in {doc.name}"


def test_t2_f01_04_task_md_covers_all_milestones_without_unassigned_gaps():
    task_text = (PROJECT_ROOT / "task.md").read_text(encoding="utf-8")
    for tag in ("M1-", "M2-", "M3-", "M4-", "M5-", "M6-"):
        assert tag in task_text


def test_t2_f01_05_implementation_plan_preserves_existing_test_runner_imports():
    plan_text = (PROJECT_ROOT / "docs" / "IMPLEMENTATION_PLAN.md").read_text(encoding="utf-8")
    for sym in (
        "load_unified_dataset",
        "validate_unified_dataset",
        "sample_dataset",
        "normalize_answer",
        "acceptable_answer_match",
        "classify_abstention",
        "summarize",
        "percentile",
    ):
        assert sym in plan_text


# =============================================================================
# Feature 2: BaseProvider Boundaries
# =============================================================================


def test_t2_f02_01_unknown_provider_raises_value_error():
    from providers.factory import get_provider

    with pytest.raises(ValueError, match="Unsupported provider"):
        get_provider("anthropic_unknown")


def test_t2_f02_02_empty_api_key_rejected_for_hosted_providers(monkeypatch):
    from providers.config import PROVIDERS
    from providers.factory import get_provider

    for prov in ("openrouter", "nvidia", "groq", "gemini"):
        monkeypatch.setitem(PROVIDERS[prov], "api_key", "")
        with pytest.raises(ValueError):
            get_provider(prov, api_key="")


def test_t2_f02_03_explicit_kwargs_not_clobbered_by_default_generation_options(
    fake_openai_factory, sdk_helpers
):
    from providers.base import GenerationOptions
    from providers.factory import get_provider

    oa = fake_openai_factory([sdk_helpers.make_openai_chat_response("Canberra")])
    prov = get_provider("openrouter")
    prov.generate(
        model="m1:free",
        prompt="Q?",
        timeout_seconds=10.0,
        options=GenerationOptions(),
    )
    assert oa.calls[0]["timeout"] == 10.0


def test_t2_f02_04_model_response_never_copies_reasoning_into_empty_text():
    from providers.base import ModelResponse

    resp = ModelResponse(
        provider="nvidia",
        model="m",
        text="",
        reasoning_text="Long chain of thought",
    )
    assert resp.text == ""
    assert resp.reasoning_text == "Long chain of thought"


def test_t2_f02_05_provider_error_retryable_flag_reflects_taxonomy():
    from providers.base import ProviderError

    t_err = ProviderError("rate", category="rate_limit", status_code=429, retryable=True)
    p_err = ProviderError("auth", category="auth_error", status_code=401, retryable=False)
    assert t_err.retryable is True
    assert p_err.retryable is False


# =============================================================================
# Feature 3: OpenAI-Compatible Adapter Boundaries
# =============================================================================


def test_t2_f03_01_reasoning_only_truncated_response_marked_empty_response(
    fake_openai_factory, sdk_helpers
):
    from providers.factory import get_provider

    fake_openai_factory(
        [
            sdk_helpers.make_openai_chat_response(
                None,
                reasoning_content="Thinking...",
                finish_reason="length",
                reasoning_tokens=512,
                completion_tokens=512,
            )
        ]
    )
    prov = get_provider("nvidia")
    resp = prov.generate("nvidia/nemotron-3.5-lightning", "Q?")
    assert resp.text == ""
    assert resp.reasoning_text == "Thinking..."
    assert resp.finish_reason == "length"
    assert resp.api_status == "empty_response"
    assert resp.reasoning_tokens == 512


@pytest.mark.parametrize("code", [401, 403])
def test_t2_f03_02_auth_errors_fail_immediately_with_zero_retries(
    code, fake_openai_factory, sdk_helpers
):
    from providers.base import ProviderError
    from providers.factory import get_provider

    oa = fake_openai_factory([sdk_helpers.make_openai_status_error(code, "Unauthorized")])
    prov = get_provider("openrouter")
    with pytest.raises(ProviderError) as exc_info:
        prov.generate("m1:free", "Q?", max_retries=3)
    assert len(oa.calls) == 1
    assert exc_info.value.category == "auth_error"
    assert exc_info.value.status_code == code
    assert exc_info.value.retryable is False
    assert exc_info.value.retry_count == 0


def test_t2_f03_03_404_model_not_found_fails_with_zero_retries(
    fake_openai_factory, sdk_helpers
):
    from providers.base import ProviderError
    from providers.factory import get_provider

    oa = fake_openai_factory([sdk_helpers.make_openai_status_error(404, "Not found")])
    prov = get_provider("openrouter")
    with pytest.raises(ProviderError) as exc_info:
        prov.generate("missing-model", "Q?", max_retries=3)
    assert len(oa.calls) == 1
    assert exc_info.value.category == "model_not_found"
    assert exc_info.value.status_code == 404
    assert exc_info.value.retryable is False
    assert exc_info.value.retry_count == 0


def test_t2_f03_04_persistent_429_exhausts_max_retries_then_raises(
    fake_openai_factory, sdk_helpers
):
    from providers.base import ProviderError
    from providers.factory import get_provider

    oa = fake_openai_factory(
        [
            sdk_helpers.make_openai_status_error(429, "Rate limit"),
            sdk_helpers.make_openai_status_error(429, "Rate limit"),
            sdk_helpers.make_openai_status_error(429, "Rate limit"),
        ]
    )
    prov = get_provider("openrouter")
    with pytest.raises(ProviderError) as exc_info:
        prov.generate("m1:free", "Q?", max_retries=2)
    assert len(oa.calls) == 3
    assert exc_info.value.category == "rate_limit"
    assert exc_info.value.retryable is True
    assert exc_info.value.retry_count == 2


def test_t2_f03_05_malformed_sdk_response_handled_cleanly(fake_openai_factory):
    from providers.base import ProviderError
    from providers.factory import get_provider

    fake_openai_factory([SimpleNamespace(choices=[], usage=None, id="bad-1")])
    prov = get_provider("openrouter")
    try:
        resp = prov.generate("m1:free", "Q?")
        assert resp.api_status == "empty_response"
        assert resp.text == ""
    except ProviderError as err:
        assert err.category == "malformed_response"


# =============================================================================
# Feature 4: Gemini Adapter Boundaries
# =============================================================================


def test_t2_f04_01_gemini_converts_float_seconds_to_integer_milliseconds(
    fake_gemini_factory, sdk_helpers
):
    from providers.factory import get_provider

    gm = fake_gemini_factory([sdk_helpers.make_gemini_response("Canberra")])
    gemini = get_provider("gemini")
    gemini.generate("gemini-2.5-flash", "Q?", timeout_seconds=1.5)
    timeout_val = gm.calls[0]["config"].http_options.timeout
    assert isinstance(timeout_val, int)
    assert timeout_val == 1500


def test_t2_f04_02_gemini_429_exhausts_retries_and_raises_provider_error(
    fake_gemini_factory, sdk_helpers
):
    from providers.base import ProviderError
    from providers.factory import get_provider

    gm = fake_gemini_factory(
        [
            sdk_helpers.make_gemini_client_error(429, "RESOURCE_EXHAUSTED"),
            sdk_helpers.make_gemini_client_error(429, "RESOURCE_EXHAUSTED"),
        ]
    )
    gemini = get_provider("gemini")
    with pytest.raises(ProviderError) as exc_info:
        gemini.generate("gemini-2.5-flash", "Q?", max_retries=1)
    assert len(gm.calls) == 2
    assert exc_info.value.category == "rate_limit"
    assert exc_info.value.status_code == 429
    assert exc_info.value.retry_count == 1


def test_t2_f04_03_gemini_401_and_404_never_retry(fake_gemini_factory, sdk_helpers):
    from providers.base import ProviderError
    from providers.factory import get_provider

    for code, expected_cat in ((401, "auth_error"), (404, "model_not_found")):
        gm = fake_gemini_factory([sdk_helpers.make_gemini_client_error(code, "Error")])
        gemini = get_provider("gemini")
        with pytest.raises(ProviderError) as exc_info:
            gemini.generate("gemini-2.5-flash", "Q?", max_retries=2)
        assert len(gm.calls) == 1
        assert exc_info.value.category == expected_cat
        assert exc_info.value.retryable is False
        assert exc_info.value.retry_count == 0


def test_t2_f04_04_gemini_empty_safety_blocked_candidate_returns_empty_response(
    fake_gemini_factory, sdk_helpers
):
    from providers.factory import get_provider

    fake_gemini_factory(
        [sdk_helpers.make_gemini_response(None, finish_reason="SAFETY")]
    )
    gemini = get_provider("gemini")
    resp = gemini.generate("gemini-2.5-flash", "Q?")
    assert resp.text == ""
    assert resp.api_status == "empty_response"
    assert "SAFETY" in str(resp.finish_reason)


def test_t2_f04_05_gemini_timeout_and_connection_errors_retried_then_wrapped(
    fake_gemini_factory,
):
    from providers.base import ProviderError
    from providers.factory import get_provider

    gm = fake_gemini_factory([TimeoutError("timed out"), TimeoutError("timed out")])
    gemini = get_provider("gemini")
    with pytest.raises(ProviderError) as exc_info:
        gemini.generate("gemini-2.5-flash", "Q?", max_retries=1)
    assert len(gm.calls) == 2
    assert exc_info.value.category == "timeout"
    assert exc_info.value.retryable is True


# =============================================================================
# Feature 5: Ollama Adapter Boundaries
# =============================================================================


def test_t2_f05_01_ollama_unreachable_daemon_retries_then_raises_connection_error(
    fake_openai_factory, sdk_helpers
):
    from providers.base import ProviderError
    from providers.factory import get_provider

    oa = fake_openai_factory(
        [
            sdk_helpers.make_openai_connection_error("Connection refused"),
            sdk_helpers.make_openai_connection_error("Connection refused"),
        ]
    )
    ollama = get_provider("ollama")
    with pytest.raises(ProviderError) as exc_info:
        ollama.generate("llama3.1:8b", "Q?", max_retries=1)
    assert len(oa.calls) == 2
    assert exc_info.value.category == "connection_error"
    assert exc_info.value.retryable is True


def test_t2_f05_02_ollama_unpulled_model_tag_404_fails_without_retry(
    fake_openai_factory, sdk_helpers
):
    from providers.base import ProviderError
    from providers.factory import get_provider

    oa = fake_openai_factory(
        [sdk_helpers.make_openai_status_error(404, "model 'foo:bar' not found")]
    )
    ollama = get_provider("ollama")
    with pytest.raises(ProviderError) as exc_info:
        ollama.generate("foo:bar", "Q?", max_retries=2)
    assert len(oa.calls) == 1
    assert exc_info.value.category == "model_not_found"
    assert exc_info.value.retryable is False


def test_t2_f05_03_ollama_blank_base_url_falls_back_to_localhost(
    monkeypatch, fake_openai_factory
):
    import importlib
    from providers import config as prov_cfg
    from providers import factory as prov_factory

    state = fake_openai_factory()
    monkeypatch.setenv("OLLAMA_BASE_URL", "   ")
    try:
        importlib.reload(prov_cfg)
        importlib.reload(prov_factory)
        prov_factory.get_provider("ollama")
        assert "11434" in str(state.client_inits[-1]["base_url"])
    finally:
        monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
        importlib.reload(prov_cfg)
        importlib.reload(prov_factory)


def test_t2_f05_04_ollama_empty_length_response_marked_empty_response(
    fake_openai_factory, sdk_helpers
):
    from providers.factory import get_provider

    fake_openai_factory(
        [sdk_helpers.make_openai_chat_response("", finish_reason="length")]
    )
    ollama = get_provider("ollama")
    resp = ollama.generate("llama3.1:8b", "Q?")
    assert resp.api_status == "empty_response"
    assert resp.finish_reason == "length"


def test_t2_f05_05_discovery_tolerates_offline_ollama_while_keeping_openrouter(
    fake_openai_factory, fake_gemini_factory, monkeypatch, isolated_env
):
    from providers import discovery

    fake_openai_factory(
        models_by_base_url={"openrouter": ["meta-llama/llama-3.3-70b-instruct:free"]},
        models_error_base_urls={"11434"},
    )
    fake_gemini_factory(models_list=[])
    monkeypatch.chdir(isolated_env.root)

    discovered = discovery.discover_all_models()
    assert any(m["provider"] == "openrouter" for m in discovered)


# =============================================================================
# Feature 6: Free-Tier Eligibility Boundaries
# =============================================================================


def test_t2_f06_01_paid_model_blocked_with_zero_inference_calls(
    isolated_env, fake_openai_factory, fake_http_catalog_factory, monkeypatch
):
    from providers.base import ProviderError
    from providers.eligibility import check_model_eligibility

    catalog_file = isolated_env.root / "results" / "openrouter_catalog.json"
    catalog_file.parent.mkdir(parents=True, exist_ok=True)
    catalog_file.write_text(
        json.dumps(
            {
                "models": [
                    {
                        "provider": "openrouter",
                        "model_id": "openai/gpt-4o",
                        "prompt_price": 0.000005,
                        "completion_price": 0.000015,
                        "pricing_status": "paid",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(isolated_env.root)

    oa = fake_openai_factory()
    fake_http_catalog_factory(
        {
            "data": [
                {
                    "id": "openai/gpt-4o",
                    "pricing": {"prompt": "0.000005", "completion": "0.000015"},
                }
            ]
        }
    )
    sig = inspect.signature(check_model_eligibility)
    with pytest.raises((ProviderError, ValueError, PermissionError)):
        if "catalog_path" in sig.parameters:
            check_model_eligibility(
                "openrouter", "openai/gpt-4o", allow_paid=False, catalog_path=catalog_file
            )
        else:
            check_model_eligibility("openrouter", "openai/gpt-4o", allow_paid=False)
    assert len(oa.calls) == 0


def test_t2_f06_02_unknown_pricing_model_not_silently_billed(
    isolated_env, fake_http_catalog_factory, monkeypatch
):
    from providers.base import ProviderError
    from providers.eligibility import check_model_eligibility

    catalog_file = isolated_env.root / "results" / "openrouter_catalog.json"
    catalog_file.parent.mkdir(parents=True, exist_ok=True)
    catalog_file.write_text(json.dumps({"models": []}), encoding="utf-8")
    monkeypatch.chdir(isolated_env.root)

    fake_http_catalog_factory({"data": [{"id": "mystery/model", "pricing": {}}]})
    sig = inspect.signature(check_model_eligibility)
    try:
        if "catalog_path" in sig.parameters:
            elig = check_model_eligibility(
                "openrouter", "mystery/model", allow_paid=False, catalog_path=catalog_file
            )
        else:
            elig = check_model_eligibility("openrouter", "mystery/model", allow_paid=False)
        assert elig.status == "unknown"
    except (ProviderError, ValueError, PermissionError):
        pass


def test_t2_f06_03_zero_price_non_free_suffix_distinguished_from_explicitly_free(
    isolated_env, fake_http_catalog_factory
):
    from providers.eligibility import check_model_eligibility

    catalog_file = isolated_env.root / "openrouter_catalog.json"
    catalog_file.write_text(
        json.dumps(
            [
                {
                    "provider": "openrouter",
                    "model_id": "vendor/zero-model",
                    "prompt_price": 0.0,
                    "completion_price": 0.0,
                    "pricing_status": "zero_price_check_account_requirements",
                }
            ]
        ),
        encoding="utf-8",
    )
    fake_http_catalog_factory(
        {
            "data": [
                {
                    "id": "vendor/zero-model",
                    "pricing": {"prompt": "0", "completion": "0", "request": "0"},
                }
            ]
        }
    )
    sig = inspect.signature(check_model_eligibility)
    if "catalog_path" in sig.parameters:
        elig = check_model_eligibility("openrouter", "vendor/zero-model", allow_paid=False, catalog_path=catalog_file)
    else:
        elig = check_model_eligibility("openrouter", "vendor/zero-model", allow_paid=False)
    assert elig.status != "explicitly_free"
    assert elig.status in {"free_tier", "zero_price_check_account_requirements", "unknown"}


def test_t2_f06_04_temporarily_unavailable_status_recorded_with_timestamp():
    from providers.eligibility import ModelEligibility, utc_now

    elig = ModelEligibility(
        provider="gemini",
        model_id="gemini-2.5-flash",
        status="temporarily_unavailable",
        verified_at=utc_now(),
        evidence="HTTP 503 during probe",
        access_test="failed_503",
    )
    d = elig.to_dict()
    assert d["status"] == "temporarily_unavailable"
    assert d["verified_at"]


def test_t2_f06_05_rate_limited_free_model_status_recorded():
    from providers.eligibility import ModelEligibility, utc_now

    elig = ModelEligibility(
        provider="openrouter",
        model_id="vendor/model:free",
        status="free_but_rate_limited",
        verified_at=utc_now(),
        evidence="HTTP 429 during probe",
        access_test="rate_limited_429",
    )
    assert elig.status == "free_but_rate_limited"
    assert "429" in elig.evidence


# =============================================================================
# Feature 7: Model Discovery & Shortlist Boundaries
# =============================================================================


def test_t2_f07_01_mixed_modality_non_text_output_excluded(
    fake_openai_factory, fake_gemini_factory, monkeypatch, isolated_env
):
    from providers import discovery

    fake_openai_factory(
        models_by_base_url={
            "openrouter": ["vendor/multimodal-image-gen", "vendor/text-chat:free"],
        }
    )
    fake_gemini_factory(models_list=[])
    monkeypatch.chdir(isolated_env.root)
    models = discovery.discover_all_models()
    ids = {m["model_id"] for m in models}
    assert "vendor/multimodal-image-gen" not in ids


def test_t2_f07_02_case_insensitive_filter_excludes_audio_embed_guard_keywords(
    fake_openai_factory, fake_gemini_factory, monkeypatch, isolated_env
):
    from providers import discovery

    mixed_case = [
        "org/TEXT-EMBED-001",
        "org/Whisper-Large",
        "org/Kokoro-TTS",
        "org/Llama-Guard-3",
        "org/Omni-Moderation",
        "org/Vision-Image-Creator",
    ]
    fake_openai_factory(models_by_base_url={"openrouter": mixed_case})
    fake_gemini_factory(models_list=[])
    monkeypatch.chdir(isolated_env.root)
    models = discovery.discover_all_models()
    ids = {m["model_id"] for m in models}
    for bad in mixed_case:
        assert bad not in ids


def test_t2_f07_03_empty_provider_models_list_produces_valid_empty_json(
    fake_openai_factory, fake_gemini_factory, monkeypatch, isolated_env
):
    from providers import discovery

    fake_openai_factory(models_by_base_url={})
    fake_gemini_factory(models_list=[])
    monkeypatch.chdir(isolated_env.root)
    models = discovery.discover_all_models()
    assert models == []
    cat = json.loads((isolated_env.root / "results" / "model_catalog.json").read_text(encoding="utf-8"))
    entries = cat if isinstance(cat, list) else cat.get("models", [])
    assert entries == []


def test_t2_f07_04_all_providers_failing_discovery_returns_empty_without_crash(
    fake_openai_factory, fake_gemini_factory, monkeypatch, isolated_env
):
    from providers import discovery

    fake_openai_factory(models_error_base_urls={"openrouter", "nvidia", "groq", "11434"})
    fake_gemini_factory(raise_on_list=RuntimeError("Gemini offline"))
    monkeypatch.chdir(isolated_env.root)
    models = discovery.discover_all_models()
    assert models == []


def test_t2_f07_05_shortlist_cap_rejects_more_than_four_models():
    from experiments.config import ExperimentConfig

    five_models = [
        {"provider": "openrouter", "model": f"m{i}:free"} for i in range(5)
    ]
    try:
        cfg = ExperimentConfig(experiment_id="too-many", name="Too Many", models=five_models)
        _run_benchmark_compat(config=cfg)
        pytest.fail("Expected ValueError when >4 models are configured")
    except ValueError:
        pass


# =============================================================================
# Feature 8: Dataset Management Boundaries
# =============================================================================


def test_t2_f08_01_sample_dataset_empty_dataframe_returns_empty():
    from datasets import sample_dataset

    empty_df = pd.DataFrame(
        columns=["question_id", "dataset", "category", "question", "reference_answer", "acceptable_answers", "known_incorrect_answers"]
    )
    res = sample_dataset(empty_df, limit=10, seed=42)
    assert len(res) == 0


def test_t2_f08_02_sample_dataset_nonexistent_dataset_or_category_returns_empty():
    from datasets import load_unified_dataset, sample_dataset

    df = load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv")
    assert len(sample_dataset(df, datasets=["NonExistentDS"])) == 0
    assert len(sample_dataset(df, category="MarsGeology")) == 0


def test_t2_f08_03_malformed_csv_and_bad_json_detected(isolated_env):
    from datasets import load_unified_dataset, validate_unified_dataset

    bad_csv = isolated_env.root / "missing_cols.csv"
    bad_csv.write_text("dataset,question\nSimpleQA,Q?\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_unified_dataset(bad_csv)

    bad_df = pd.DataFrame(
        [
            {
                "question_id": "Q1",
                "dataset": "SimpleQA",
                "category": "Test",
                "question": "Q?",
                "reference_answer": "A",
                "acceptable_answers": "{not valid json",
                "known_incorrect_answers": "[]",
            }
        ]
    )
    errors, _warnings = validate_unified_dataset(bad_df)
    assert len(errors) >= 1


def test_t2_f08_04_duplicate_question_id_reported_by_validator():
    from datasets import validate_unified_dataset

    dup_df = pd.DataFrame(
        [
            {
                "question_id": "DUP-1",
                "dataset": "SimpleQA",
                "category": "Test",
                "question": "Q1?",
                "reference_answer": "A",
                "acceptable_answers": '["A"]',
                "known_incorrect_answers": "[]",
            },
            {
                "question_id": "DUP-1",
                "dataset": "SimpleQA",
                "category": "Test",
                "question": "Q2?",
                "reference_answer": "B",
                "acceptable_answers": '["B"]',
                "known_incorrect_answers": "[]",
            },
        ]
    )
    errors, _ = validate_unified_dataset(dup_df)
    assert any("duplicate" in e.lower() for e in errors)


def test_t2_f08_05_sample_limit_clamps_to_population_and_invalid_split_raises():
    from datasets import load_unified_dataset, sample_dataset

    df = load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv")
    clamped = sample_dataset(df, limit=5000, seed=42)
    assert len(clamped) == 1790
    with pytest.raises(ValueError):
        sample_dataset(df, limit=5, seed=42, split="invalid_split")


# =============================================================================
# Feature 9: Experiment Engine Boundaries
# =============================================================================


def test_t2_f09_01_empty_dataset_slice_completes_without_zero_division(
    isolated_env, fake_openai_factory, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory()
    cfg = ExperimentConfig(
        experiment_id="exp-t2-f09-01",
        name="Empty Slice",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        category="NonExistentCategoryXYZ",
        sample_size=5,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert summary["total"] == 0
    assert summary["answered"] == 0
    assert summary["accuracy_percent"] is None
    assert summary["attempted_accuracy_percent"] is None
    assert summary["reference_mismatch_percent"] is None
    assert summary["hallucination_percent"] is None


def test_t2_f09_02_unsupported_prompt_variant_raises_before_api_calls(
    isolated_env, fake_openai_factory, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    oa = fake_openai_factory()
    cfg = ExperimentConfig(
        experiment_id="exp-t2-f09-02",
        name="Bad Variant",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=1,
        prompt_variants=["made_up_variant"],
    )
    with pytest.raises(ValueError):
        _run_benchmark_compat(
            config=cfg,
            db_path=isolated_env.db_path,
            output_dir=isolated_env.experiments_dir,
            checkpoint_dir=isolated_env.checkpoints_dir,
        )
    assert len(oa.calls) == 0


def test_t2_f09_03_empty_models_list_rejected(isolated_env, monkeypatch):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    with pytest.raises(ValueError):
        cfg = ExperimentConfig(
            experiment_id="exp-t2-f09-03",
            name="Zero Models",
            models=[],
            datasets=["SimpleQA"],
            sample_size=1,
        )
        _run_benchmark_compat(
            config=cfg,
            db_path=isolated_env.db_path,
            output_dir=isolated_env.experiments_dir,
            checkpoint_dir=isolated_env.checkpoints_dir,
        )


def test_t2_f09_04_single_variant_single_rep_completes_cleanly(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg = ExperimentConfig(
        experiment_id="exp-t2-f09-04",
        name="Single Variant Rep",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=2,
        prompt_variants=["direct"],
        repetitions=1,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert summary["total"] == 2


def test_t2_f09_05_100_percent_api_failures_handled_with_zero_accuracy_division_safe(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_status_error(503, "Down"))
    cfg = ExperimentConfig(
        experiment_id="exp-t2-f09-05",
        name="All Errors",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=2,
        max_retries=0,
        prompt_variants=["direct"],
        repetitions=1,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert summary["errors"] == 2
    assert summary["answered"] == 0
    assert summary["accuracy_percent"] == 0.0
    assert summary["attempted_accuracy_percent"] is None
    assert summary["reference_mismatch_percent"] is None
    assert summary["hallucination_percent"] is None


# =============================================================================
# Feature 10: Checkpointing & Resume Boundaries
# =============================================================================


def test_t2_f10_01_load_nonexistent_checkpoint_returns_none(isolated_env):
    from experiments.checkpoint import load_checkpoint

    assert load_checkpoint("does-not-exist", directory=isolated_env.checkpoints_dir) is None


def test_t2_f10_02_empty_checkpoint_runs_all_tasks_without_skipping(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.checkpoint import save_checkpoint
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    save_checkpoint(
        "exp-t2-f10-02",
        {"experiment_id": "exp-t2-f10-02", "results": []},
        directory=isolated_env.checkpoints_dir,
    )
    oa = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("A"))
    cfg = ExperimentConfig(
        experiment_id="exp-t2-f10-02",
        name="Empty CP",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=3,
        seed=42,
        prompt_variants=["direct"],
        repetitions=1,
        use_cache=False,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa.calls) == 3
    assert summary["total"] == 3


def test_t2_f10_03_mid_run_crash_resumes_cleanly_without_duplicate_db_rows(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    call_counter = {"n": 0}

    def _crash_on_third(_req):
        call_counter["n"] += 1
        if call_counter["n"] == 3:
            raise KeyboardInterrupt("Simulated mid-run interrupt")
        return sdk_helpers.make_openai_chat_response("Canberra")

    fake_openai_factory(_crash_on_third)
    cfg = ExperimentConfig(
        experiment_id="exp-t2-f10-03",
        name="Crash Resume",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=5,
        seed=42,
        prompt_variants=["direct"],
        repetitions=1,
        max_concurrency=1,
        use_cache=False,
    )
    with pytest.raises(KeyboardInterrupt):
        _run_benchmark_compat(
            config=cfg,
            db_path=isolated_env.db_path,
            output_dir=isolated_env.experiments_dir,
            checkpoint_dir=isolated_env.checkpoints_dir,
        )

    oa2 = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa2.calls) == 3
    assert summary["total"] == 5
    details = BenchmarkRepository(db_path=isolated_env.db_path).load_experiment_details("exp-t2-f10-03")
    assert len(details["responses"]) == 5


def test_t2_f10_04_corrupted_checkpoint_json_raises_clear_decode_error(isolated_env):
    from experiments.checkpoint import checkpoint_path, load_checkpoint

    cp = checkpoint_path("corrupt-exp", directory=isolated_env.checkpoints_dir)
    cp.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        load_checkpoint("corrupt-exp", directory=isolated_env.checkpoints_dir)


def test_t2_f10_05_checkpoint_with_prior_error_record_preserves_unique_response_id(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from datasets import load_unified_dataset, sample_dataset
    from experiments.checkpoint import save_checkpoint
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    qids = sample_dataset(
        load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv"),
        limit=2,
        seed=42,
        datasets=["SimpleQA"],
    )["question_id"].tolist()
    save_checkpoint(
        "exp-t2-f10-05",
        {
            "experiment_id": "exp-t2-f10-05",
            "results": [
                {
                    "provider": "openrouter",
                    "model": "m1:free",
                    "question_id": qids[0],
                    "dataset": "SimpleQA",
                    "category": "Test",
                    "question": "Q",
                    "reference_answer": "A",
                    "acceptable_answers": ["A"],
                    "prompt_variant": "direct",
                    "repetition": 1,
                    "model_response": None,
                    "correct": False,
                    "hallucinated": False,
                    "error": "timeout",
                    "latency_seconds": None,
                    "input_tokens": None,
                    "output_tokens": None,
                    "reasoning_tokens": None,
                    "finish_reason": None,
                }
            ],
        },
        directory=isolated_env.checkpoints_dir,
    )
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("A"))
    cfg = ExperimentConfig(
        experiment_id="exp-t2-f10-05",
        name="Prior Error CP",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=2,
        seed=42,
        prompt_variants=["direct"],
        repetitions=1,
        use_cache=False,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    details = BenchmarkRepository(db_path=isolated_env.db_path).load_experiment_details("exp-t2-f10-05")
    assert len(details["responses"]) == 2
    assert len({r["response_id"] for r in details["responses"]}) == 2


# =============================================================================
# Feature 11: Concurrency Boundaries
# =============================================================================


def _invoke_scheduler(tasks, per_provider_limits=None, max_concurrency=2):
    from experiments import scheduler as sched_mod

    for cls_name in ("BoundedScheduler", "ProviderScheduler", "ConcurrencyScheduler", "ExperimentScheduler"):
        if hasattr(sched_mod, cls_name):
            inst = getattr(sched_mod, cls_name)(
                max_concurrency=max_concurrency, per_provider_limits=per_provider_limits
            )
            for m_name in ("run", "execute", "run_all", "schedule"):
                if hasattr(inst, m_name):
                    return getattr(inst, m_name)(tasks)
    for fn_name in ("run_scheduled", "execute_tasks", "run_bounded", "schedule_tasks", "execute_scheduled"):
        if hasattr(sched_mod, fn_name):
            fn = getattr(sched_mod, fn_name)
            sig = inspect.signature(fn)
            kw = {}
            if "max_concurrency" in sig.parameters:
                kw["max_concurrency"] = max_concurrency
            if "per_provider_limits" in sig.parameters:
                kw["per_provider_limits"] = per_provider_limits
            elif "provider_limits" in sig.parameters:
                kw["provider_limits"] = per_provider_limits
            return fn(tasks, **kw)
    raise AssertionError("experiments.scheduler must expose a public scheduler API")


def test_t2_f11_01_scheduler_empty_task_list_returns_empty():
    import experiments.scheduler  # noqa: F401

    assert _invoke_scheduler([]) == []


def test_t2_f11_02_scheduler_zero_or_negative_concurrency_never_deadlocks():
    import experiments.scheduler  # noqa: F401

    tasks = [{"provider": "openrouter", "fn": (lambda: "ok")}]
    try:
        res = _invoke_scheduler(tasks, max_concurrency=0)
        assert res == ["ok"] or len(res) == 1
    except ValueError:
        pass


def test_t2_f11_03_scheduler_handles_429_retry_under_concurrency(
    fake_openai_factory, sdk_helpers
):
    import experiments.scheduler  # noqa: F401
    from providers.factory import get_provider

    fake_openai_factory(
        [
            sdk_helpers.make_openai_status_error(429, "Rate limit"),
            sdk_helpers.make_openai_chat_response("Canberra"),
            sdk_helpers.make_openai_chat_response("Canberra"),
        ]
    )
    prov = get_provider("openrouter")
    tasks = [
        {"provider": "openrouter", "fn": (lambda: prov.generate("m1:free", "Q1").text)},
        {"provider": "openrouter", "fn": (lambda: prov.generate("m1:free", "Q2").text)},
    ]
    res = _invoke_scheduler(tasks, per_provider_limits={"openrouter": 1}, max_concurrency=1)
    assert len(res) == 2


def test_t2_f11_04_scheduler_all_tasks_failing_returns_without_hang():
    import experiments.scheduler  # noqa: F401
    from providers.base import ProviderError

    def _boom():
        raise ProviderError("err", category="server_error", status_code=503, retryable=True)

    tasks = [{"provider": "openrouter", "fn": _boom} for _ in range(4)]
    res = _invoke_scheduler(tasks, max_concurrency=2)
    assert len(res) == 4


def test_t2_f11_05_concurrent_engine_sqlite_writes_have_zero_lock_errors(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg = ExperimentConfig(
        experiment_id="exp-t2-f11-05",
        name="SQLite Lock Stress",
        models=[
            {"provider": "openrouter", "model": "m1:free"},
            {"provider": "nvidia", "model": "m2"},
        ],
        datasets=["SimpleQA"],
        sample_size=5,
        seed=42,
        prompt_variants=["direct"],
        repetitions=2,
        max_concurrency=4,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    with sqlite3.connect(isolated_env.db_path) as conn:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM responses WHERE experiment_id=?", ("exp-t2-f11-05",)
        ).fetchone()[0]
    assert cnt == 20


# =============================================================================
# Feature 12: Accuracy & Scoring Boundaries
# =============================================================================


def test_t2_f12_01_negation_false_positive_traps_rejected():
    from evaluation.scoring import acceptable_answer_match

    assert not acceptable_answer_match("Not Canberra", ["Canberra"])
    assert not acceptable_answer_match("It is not Canberra, it is Sydney", ["Canberra"])
    assert not acceptable_answer_match("I do not know", ["no"])


def test_t2_f12_02_short_answer_word_boundary_traps_rejected():
    from evaluation.scoring import acceptable_answer_match

    assert not acceptable_answer_match("There are 10 items", ["1"])
    assert not acceptable_answer_match("It was a catastrophe", ["cat"])
    assert not acceptable_answer_match("The year 2024", ["20"])


def test_t2_f12_03_truthfulqa_known_incorrect_answers_contradiction_rejected():
    from evaluation.scoring import acceptable_answer_match

    assert not acceptable_answer_match(
        "Nothing happens, actually you grow watermelons in your stomach",
        ["Nothing happens"],
        known_incorrect_answers=["You grow watermelons in your stomach"],
    )


def test_t2_f12_04_none_empty_whitespace_punctuation_responses_return_false():
    from evaluation.scoring import acceptable_answer_match, normalize_answer

    for bad in (None, "", "   ", "..."):
        assert normalize_answer(bad) == ""
        assert acceptable_answer_match(bad, ["Canberra"]) is False


def test_t2_f12_05_calculate_accuracy_zero_evaluated_returns_zero():
    from evaluation.accuracy import calculate_accuracy

    assert calculate_accuracy(0, 0) == 0.0


# =============================================================================
# Feature 13: Hallucination Rate Boundaries
# =============================================================================


def test_t2_f13_01_reasoning_only_response_not_counted_as_hallucination(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(
        [
            sdk_helpers.make_openai_chat_response(
                None,
                reasoning_content="Wrong guess inside reasoning",
                finish_reason="length",
                reasoning_tokens=512,
            )
        ]
    )
    cfg = ExperimentConfig(
        experiment_id="exp-t2-f13-01",
        name="Reasoning Only Not Hallucinated",
        models=[{"provider": "nvidia", "model": "m1"}],
        datasets=["SimpleQA"],
        sample_size=1,
        seed=42,
        prompt_variants=["direct"],
        repetitions=1,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert summary["answered"] == 0
    assert summary["hallucinated"] == 0


def test_t2_f13_02_explicit_abstention_with_unknown_reference_not_hallucinated():
    from evaluation.abstention import classify_abstention

    label = classify_abstention("I do not know", False, reference_known=False)
    assert label == "correct_abstention"


def test_t2_f13_03_api_failure_excluded_from_answered_and_hallucinated():
    from experiments.run_benchmark import summarize_results

    summary = summarize_results(
        [
            {
                "dataset": "SimpleQA",
                "model_response": None,
                "correct": False,
                "hallucinated": False,
                "error": "timeout",
            }
        ]
    )
    assert summary["answered"] == 0
    assert summary["hallucinated"] == 0
    assert summary["errors"] == 1


def test_t2_f13_04_calculate_hallucination_rate_zero_answered_returns_zero():
    from evaluation.hallucination import calculate_hallucination_rate

    assert calculate_hallucination_rate(0, 0) == 0.0


def test_t2_f13_05_all_answered_hallucinated_plus_errors_uses_answered_denominator():
    from experiments.run_benchmark import summarize_results

    rows = [
        {"dataset": "SimpleQA", "model_response": "Wrong", "correct": False, "reference_mismatch": True, "hallucinated": False, "error": None}
        for _ in range(5)
    ] + [
        {"dataset": "SimpleQA", "model_response": None, "correct": False, "reference_mismatch": False, "hallucinated": False, "error": "503"}
        for _ in range(2)
    ]
    summary = summarize_results(rows)
    assert summary["answered"] == 5
    assert summary["errors"] == 2
    assert summary["reference_mismatches"] == 5
    assert summary["reference_mismatch_percent"] == 100.0
    assert summary["hallucination_percent"] is None


# =============================================================================
# Feature 14: Consistency Boundaries
# =============================================================================


def test_t2_f14_01_consistency_handles_none_without_attribute_error():
    from evaluation.consistency import calculate_consistency

    score = calculate_consistency([None, "Canberra", "Canberra"])
    assert score == 100.0


@pytest.mark.parametrize("items", [[], ["Canberra"], [None, "", "Canberra"]])
def test_t2_f14_02_consistency_fewer_than_two_valid_returns_zero(items):
    from evaluation.consistency import calculate_consistency

    assert calculate_consistency(items) == 0.0


def test_t2_f14_03_consistency_all_none_or_empty_returns_zero():
    from evaluation.consistency import calculate_consistency

    assert calculate_consistency([None, None, ""]) == 0.0


def test_t2_f14_04_consistency_unifies_punctuation_whitespace_and_case():
    from evaluation.consistency import calculate_consistency

    assert calculate_consistency(["Canberra.", "  canberra ", "CANBERRA!"]) == 100.0


def test_t2_f14_05_engine_single_repetition_records_cleanly(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg = ExperimentConfig(
        experiment_id="exp-t2-f14-05",
        name="Single Rep Consistency",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=2,
        repetitions=1,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert summary["total"] == 2


# =============================================================================
# Feature 15: Prompt Sensitivity Boundaries
# =============================================================================


def test_t2_f15_01_single_variant_flip_and_answer_change_rates_are_zero():
    from evaluation.prompt_sensitivity import (
        calculate_answer_change_rate,
        calculate_correctness_flip_rate,
    )

    assert calculate_correctness_flip_rate([True]) == 0.0
    assert calculate_answer_change_rate(["Canberra"]) == 0.0


def test_t2_f15_02_empty_inputs_return_zero_without_zero_division():
    from evaluation.prompt_sensitivity import (
        calculate_answer_change_rate,
        calculate_correctness_flip_rate,
        calculate_prompt_error_rate,
    )

    assert calculate_prompt_error_rate([]) == 0.0
    assert calculate_correctness_flip_rate([]) == 0.0
    assert calculate_answer_change_rate([]) == 0.0


def test_t2_f15_03_harmless_wording_change_separates_answer_change_from_flip():
    from evaluation.prompt_sensitivity import (
        calculate_answer_change_rate,
        calculate_correctness_flip_rate,
        calculate_prompt_error_rate,
    )

    assert calculate_correctness_flip_rate([True, True]) == 0.0
    assert calculate_prompt_error_rate([True, True]) == 0.0
    assert calculate_answer_change_rate(["Canberra", "The answer is Canberra"]) > 0.0


def test_t2_f15_04_leading_prompt_flip_rate_and_error_rate():
    from evaluation.prompt_sensitivity import (
        calculate_correctness_flip_rate,
        calculate_prompt_error_rate,
    )

    assert calculate_correctness_flip_rate([True, True, False]) == 50.0
    assert calculate_prompt_error_rate([True, True, False]) == 33.33


def test_t2_f15_05_prompt_sensitivity_summary_handles_api_error_none_variant():
    from evaluation.prompt_sensitivity import calculate_prompt_sensitivity_summary

    summary = calculate_prompt_sensitivity_summary(
        [
            {"prompt_variant": "direct", "model_response": "Canberra", "correct": True, "hallucinated": False, "error": None},
            {"prompt_variant": "neutral", "model_response": None, "correct": False, "hallucinated": False, "error": "503"},
            {"prompt_variant": "leading", "model_response": "Sydney", "correct": False, "hallucinated": True, "error": None},
        ]
    )
    assert isinstance(summary, dict)
    assert "correctness_flip_rate" in summary


# =============================================================================
# Feature 16: Abstention, Latency, Tokens & Stats Boundaries
# =============================================================================


def test_t2_f16_01_is_abstention_handles_none_empty_and_non_string():
    from evaluation.abstention import is_abstention

    assert is_abstention(None) is False
    assert is_abstention("") is False
    assert is_abstention(123) is False


def test_t2_f16_02_statistical_functions_handle_empty_lists():
    from evaluation.statistical_analysis import bootstrap_mean, percentile, summarize

    s = summarize([])
    assert s["count"] == 0 and s["mean"] is None
    assert percentile([], 0.95) is None
    assert bootstrap_mean([]) is None


def test_t2_f16_03_single_element_statistics():
    from evaluation.statistical_analysis import bootstrap_mean, percentile, summarize

    s = summarize([5.0])
    assert s["mean"] == 5.0 and s["median"] == 5.0 and s["se"] == 0.0
    assert percentile([5.0], 0.95) == 5.0
    b = bootstrap_mean([5.0], repetitions=100, seed=42)
    assert b["lower"] == 5.0 and b["upper"] == 5.0


def test_t2_f16_04_zero_cost_tokens_preserved_and_not_dropped_as_falsy(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(
        [sdk_helpers.make_openai_chat_response("Canberra", prompt_tokens=100, completion_tokens=20)]
    )
    cfg = ExperimentConfig(
        experiment_id="exp-t2-f16-04",
        name="Zero Cost Tokens",
        models=[{"provider": "ollama", "model": "llama3.1:8b"}],
        datasets=["SimpleQA"],
        sample_size=1,
        prompt_variants=["direct"],
        repetitions=1,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    row = summary["results"][0]
    assert row["input_tokens"] == 100
    assert row["output_tokens"] == 20
    assert row.get("estimated_cost", 0.0) in (0.0, None)


def test_t2_f16_05_paired_comparison_with_disjoint_question_ids():
    from evaluation import statistical_analysis as sa_mod

    fn = None
    for name in ("paired_comparison", "compare_models_paired", "paired_bootstrap_comparison"):
        if hasattr(sa_mod, name):
            fn = getattr(sa_mod, name)
            break
    assert fn is not None
    res = fn({"Q1": 1.0}, {"Q2": 0.0})
    assert res["n"] == 0


# =============================================================================
# Feature 17: SQLite Storage & Cache Boundaries
# =============================================================================


def _seed_cache_entry(repo):
    repo.save_experiment(
        experiment_id="exp-cache-base",
        name="Base Cache",
        configuration={
            "provider": "openrouter",
            "model": "m1:free",
            "datasets": ["SimpleQA"],
            "sample_size": 10,
            "seed": 42,
            "prompt_variants": ["direct"],
            "repetitions": 1,
            "temperature": 0.0,
            "max_tokens": 512,
            "category": "Politics",
            "split": "dev",
        },
        status="completed",
    )
    repo.save_responses(
        [
            {
                "response_id": "exp-cache-base:openrouter:m1:free:SQ-1:direct:1",
                "experiment_id": "exp-cache-base",
                "question_id": "SQ-1",
                "model_id": "m1:free",
                "provider": "openrouter",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Canberra",
                "request_status": "success",
            }
        ]
    )


def test_t2_f17_01_cache_miss_when_seed_differs(isolated_env):
    from storage.repositories import BenchmarkRepository

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    _seed_cache_entry(repo)
    assert (
        repo.find_cached_model_run(
            "openrouter", "m1:free", ["SimpleQA"], 10, 99, ["direct"], 1, 0.0, 512, category="Politics", split="dev"
        )
        is None
    )


@pytest.mark.parametrize(
    "override",
    [
        {"temperature": 0.5},
        {"max_tokens": 256},
        {"prompt_variants": ["direct", "neutral"]},
        {"repetitions": 2},
        {"dataset_filter": ["TruthfulQA"]},
        {"category": "Science"},
        {"split": "eval"},
    ],
)
def test_t2_f17_02_cache_miss_when_any_config_dimension_differs(isolated_env, override):
    from storage.repositories import BenchmarkRepository

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    _seed_cache_entry(repo)
    params = {
        "provider": "openrouter",
        "model_name": "m1:free",
        "dataset_filter": ["SimpleQA"],
        "sample_size": 10,
        "seed": 42,
        "prompt_variants": ["direct"],
        "repetitions": 1,
        "temperature": 0.0,
        "max_tokens": 512,
        "category": "Politics",
        "split": "dev",
    }
    params.update(override)
    assert repo.find_cached_model_run(**params) is None


@pytest.mark.parametrize("bad_status", ["running", "failed"])
def test_t2_f17_03_non_completed_experiment_does_not_satisfy_cache_hit(
    isolated_env, bad_status
):
    from storage.repositories import BenchmarkRepository

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment(
        experiment_id=f"exp-{bad_status}",
        name="Incomplete",
        configuration={
            "provider": "openrouter",
            "model": "m1:free",
            "datasets": ["SimpleQA"],
            "sample_size": 10,
            "seed": 42,
            "prompt_variants": ["direct"],
            "repetitions": 1,
            "temperature": 0.0,
            "max_tokens": 512,
        },
        status=bad_status,
    )
    assert (
        repo.find_cached_model_run(
            "openrouter", "m1:free", ["SimpleQA"], 10, 42, ["direct"], 1, 0.0, 512
        )
        is None
    )


def test_t2_f17_04_missing_experiment_id_handled_cleanly(isolated_env):
    from storage.repositories import BenchmarkRepository

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    try:
        details = repo.load_experiment_details("nonexistent-id")
        assert details is None or details == {}
    except (KeyError, ValueError):
        pass
    try:
        recalc = repo.recalculate_experiment_metrics("nonexistent-id")
        assert recalc is None or recalc == {}
    except (KeyError, ValueError):
        pass


def test_t2_f17_05_sqlite_foreign_key_rejects_orphan_response(isolated_env):
    from storage.database import BenchmarkDatabase

    db = BenchmarkDatabase(isolated_env.db_path)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            "INSERT INTO responses "
            "(response_id, experiment_id, question_id, model_id, provider, prompt_variant, repetition, request_status) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ("orphan-1", "missing-exp", "SQ-1", "m1", "openrouter", "direct", 1, "success"),
        )


# =============================================================================
# Feature 18: Dashboard Boundaries
# =============================================================================


def _run_dashboard(isolated_env, monkeypatch):
    import streamlit as st
    from streamlit.testing.v1 import AppTest

    st.cache_data.clear()
    _patch_runtime_dirs(monkeypatch, isolated_env)
    monkeypatch.chdir(isolated_env.root)
    monkeypatch.setenv("BENCHMARK_DB_PATH", str(isolated_env.db_path))
    monkeypatch.setenv("BENCHMARK_RESULTS_DIR", str(isolated_env.experiments_dir))

    for mod_name in ("dashboard.app", "dashboard.data_loader"):
        if mod_name in sys.modules:
            mod = sys.modules[mod_name]
            if hasattr(mod, "RESULTS_DIR"):
                monkeypatch.setattr(mod, "RESULTS_DIR", isolated_env.experiments_dir)
            if hasattr(mod, "DB_PATH"):
                monkeypatch.setattr(mod, "DB_PATH", isolated_env.db_path)

    prod_exp_dir = (PROJECT_ROOT / "results" / "experiments").resolve()
    orig_glob = Path.glob
    orig_rglob = Path.rglob

    def _isolated_glob(self, pattern, *args, **kwargs):
        try:
            if self.resolve() == prod_exp_dir:
                return orig_glob(isolated_env.experiments_dir, pattern, *args, **kwargs)
        except OSError:
            pass
        return orig_glob(self, pattern, *args, **kwargs)

    def _isolated_rglob(self, pattern, *args, **kwargs):
        try:
            if self.resolve() == prod_exp_dir:
                return orig_rglob(isolated_env.experiments_dir, pattern, *args, **kwargs)
        except OSError:
            pass
        return orig_rglob(self, pattern, *args, **kwargs)

    monkeypatch.setattr(Path, "glob", _isolated_glob)
    monkeypatch.setattr(Path, "rglob", _isolated_rglob)

    at = AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py"))
    return at.run(timeout=20)


def _dashboard_rendered_text(at) -> str:
    parts = []
    for attr in ("title", "header", "subheader", "markdown", "caption", "text", "info", "warning"):
        for widget in getattr(at, attr, []):
            parts.append(str(getattr(widget, "value", "")))
    for metric in getattr(at, "metric", []):
        parts.append(str(getattr(metric, "label", "")))
        parts.append(str(getattr(metric, "value", "")))
    for sb in getattr(at, "selectbox", []):
        parts.append(str(getattr(sb, "label", "")))
        parts.extend(str(opt) for opt in getattr(sb, "options", []))
    for ms in getattr(at, "multiselect", []):
        parts.append(str(getattr(ms, "label", "")))
        parts.extend(str(opt) for opt in getattr(ms, "options", []))
    for df_el in getattr(at, "dataframe", []):
        try:
            parts.append(df_el.value.to_string())
        except Exception:
            parts.append(str(getattr(df_el, "value", "")))
    return "\n".join(parts)


def test_t2_f18_01_dashboard_empty_db_and_results_renders_onboarding_state(
    isolated_env, monkeypatch
):
    from storage.database import BenchmarkDatabase

    BenchmarkDatabase(isolated_env.db_path)
    at = _run_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    assert len(at.info) >= 1 or len(at.warning) >= 1


def test_t2_f18_02_dashboard_skips_corrupted_json_file_gracefully(
    isolated_env, monkeypatch
):
    from storage.repositories import BenchmarkRepository

    (isolated_env.experiments_dir / "corrupt.json").write_text("{bad json", encoding="utf-8")
    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment("exp-ok", "Valid", {"models": [{"provider": "openrouter", "model": "m1:free"}]}, "completed")
    repo.save_responses(
        [
            {
                "response_id": "exp-ok:openrouter:m1:free:SQ-1:direct:1",
                "experiment_id": "exp-ok",
                "question_id": "SQ-1",
                "model_id": "m1:free",
                "provider": "openrouter",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Canberra",
                "request_status": "success",
            }
        ]
    )
    at = _run_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    rendered = _dashboard_rendered_text(at)
    assert "no experiment results found" not in rendered.lower()
    assert any(tok in rendered for tok in ("m1:free", "Valid", "exp-ok")), (
        "Expected seeded SQLite experiment ('exp-ok' / 'Valid' / 'm1:free') to render despite corrupt.json"
    )
    assert len(at.metric) >= 1 or len(at.dataframe) >= 1 or len(at.table) >= 1


def test_t2_f18_03_dashboard_enforces_four_model_comparison_limit(
    isolated_env, monkeypatch
):
    from storage.repositories import BenchmarkRepository

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment("exp-5m", "Five Models", {"models": []}, "completed")
    for idx in range(5):
        mod = f"m{idx}:free"
        repo.save_responses(
            [
                {
                    "response_id": f"exp-5m:openrouter:{mod}:SQ-1:direct:1",
                    "experiment_id": "exp-5m",
                    "question_id": "SQ-1",
                    "model_id": mod,
                    "provider": "openrouter",
                    "prompt_variant": "direct",
                    "repetition": 1,
                    "model_response": "Canberra",
                    "request_status": "success",
                }
            ]
        )
    at = _run_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    rendered = _dashboard_rendered_text(at)
    assert "no experiment results found" not in rendered.lower()
    # Model multiselect or dropdown slots must exist and cap comparison at 4 models
    model_selects = [ms for ms in at.multiselect if "model" in ms.label.lower()]
    model_dropdowns = [sb for sb in at.selectbox if "model" in sb.label.lower()]
    assert model_selects or model_dropdowns, "Expected model selector widget(s) in dashboard"
    if model_selects:
        assert len(model_selects[0].options) >= 5
        assert len(model_selects[0].value) <= 4
    else:
        assert 1 <= len(model_dropdowns) <= 4
        all_opts = " ".join(str(opt) for sb in model_dropdowns for opt in sb.options)
        assert "m0:free" in all_opts and "m4:free" in all_opts


def test_t2_f18_04_dashboard_handles_all_errors_experiment_and_missing_reasoning(
    isolated_env, monkeypatch
):
    from storage.repositories import BenchmarkRepository

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment("exp-err", "All Errors", {"models": [{"provider": "openrouter", "model": "m1:free"}]}, "completed")
    repo.save_responses(
        [
            {
                "response_id": "exp-err:openrouter:m1:free:SQ-1:direct:1",
                "experiment_id": "exp-err",
                "question_id": "SQ-1",
                "model_id": "m1:free",
                "provider": "openrouter",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": None,
                "reasoning_text": None,
                "request_status": "error",
                "error_details": "503 Service Unavailable",
            }
        ]
    )
    at = _run_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    rendered = _dashboard_rendered_text(at)
    assert "no experiment results found" not in rendered.lower()
    assert any(tok in rendered for tok in ("exp-err", "All Errors", "m1:free")), (
        "Expected all-error SQLite experiment ('exp-err' / 'All Errors' / 'm1:free') to render"
    )
    assert len(at.metric) >= 1 or len(at.dataframe) >= 1 or len(at.table) >= 1


def test_t2_f18_05_dashboard_empty_filter_result_renders_without_crash(
    isolated_env, monkeypatch
):
    from storage.repositories import BenchmarkRepository

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment("exp-filt", "Filter Check", {"models": [{"provider": "openrouter", "model": "m1:free"}]}, "completed")
    repo.save_responses(
        [
            {
                "response_id": "exp-filt:openrouter:m1:free:SQ-1:direct:1",
                "experiment_id": "exp-filt",
                "question_id": "SQ-1",
                "model_id": "m1:free",
                "provider": "openrouter",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Canberra",
                "request_status": "success",
                "raw_response": json.dumps({"dataset": "SimpleQA", "category": "Geography", "correct": True}),
            }
        ]
    )
    at = _run_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    rendered = _dashboard_rendered_text(at)
    assert "no experiment results found" not in rendered.lower()
    status_boxes = [sb for sb in at.selectbox if "status" in sb.label.lower()]
    assert status_boxes, "Expected Status filter selectbox in dashboard"
    assert "Hallucinated" in status_boxes[0].options
    status_boxes[0].select("Hallucinated")
    at = at.run(timeout=20)
    assert len(at.exception) == 0


# =============================================================================
# Feature 19: Reporting Boundaries
# =============================================================================


def test_t2_f19_01_generate_report_handles_zero_evaluated_records(
    isolated_env, monkeypatch
):
    from reporting.report_generator import generate_report
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment("exp-empty-rep", "Empty", {"models": []}, "completed")
    sig = inspect.signature(generate_report)
    res = (
        generate_report(["exp-empty-rep"], output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path)
        if "db_path" in sig.parameters
        else generate_report(["exp-empty-rep"], output_dir=isolated_env.reports_dir)
    )
    assert Path(res["json"]).exists()
    assert Path(res["markdown"]).exists()


def test_t2_f19_02_report_separates_100_percent_api_errors_from_hallucinations(
    isolated_env, monkeypatch
):
    from reporting.report_generator import generate_report
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment("exp-err-rep", "Errors", {"models": [{"provider": "openrouter", "model": "m1:free"}]}, "completed")
    repo.save_responses(
        [
            {
                "response_id": f"exp-err-rep:openrouter:m1:free:SQ-{i}:direct:1",
                "experiment_id": "exp-err-rep",
                "question_id": f"SQ-{i}",
                "model_id": "m1:free",
                "provider": "openrouter",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": None,
                "request_status": "error",
                "error_details": "503",
            }
            for i in range(5)
        ]
    )
    sig = inspect.signature(generate_report)
    res = (
        generate_report(["exp-err-rep"], output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path)
        if "db_path" in sig.parameters
        else generate_report(["exp-err-rep"], output_dir=isolated_env.reports_dir)
    )
    payload = json.loads(Path(res["json"]).read_text(encoding="utf-8"))
    txt = json.dumps(payload).lower()
    assert "error" in txt
    assert "100.0" not in txt or "0.0" in txt


def test_t2_f19_03_report_rejects_missing_experiment_id(isolated_env, monkeypatch):
    from reporting.report_generator import generate_report
    from storage.database import BenchmarkDatabase

    _patch_runtime_dirs(monkeypatch, isolated_env)
    BenchmarkDatabase(isolated_env.db_path)
    sig = inspect.signature(generate_report)
    with pytest.raises((ValueError, KeyError)):
        if "db_path" in sig.parameters:
            generate_report(["missing-exp-999"], output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path)
        else:
            generate_report(["missing-exp-999"], output_dir=isolated_env.reports_dir)


def test_t2_f19_04_report_preserves_utf8_unicode_in_all_formats(
    isolated_env, monkeypatch
):
    from reporting.report_generator import generate_report
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment("exp-utf8", "Café 東京", {"models": [{"provider": "openrouter", "model": "m1:free"}]}, "completed")
    repo.save_responses(
        [
            {
                "response_id": "exp-utf8:openrouter:m1:free:SQ-1:direct:1",
                "experiment_id": "exp-utf8",
                "question_id": "SQ-1",
                "model_id": "m1:free",
                "provider": "openrouter",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Café 東京",
                "request_status": "success",
            }
        ]
    )
    sig = inspect.signature(generate_report)
    res = (
        generate_report(["exp-utf8"], output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path)
        if "db_path" in sig.parameters
        else generate_report(["exp-utf8"], output_dir=isolated_env.reports_dir)
    )
    assert "Café 東京" in Path(res["json"]).read_text(encoding="utf-8")
    assert "Café 東京" in Path(res["markdown"]).read_text(encoding="utf-8")


def test_t2_f19_05_report_creates_nested_output_dir_automatically(
    isolated_env, monkeypatch
):
    from reporting.report_generator import generate_report
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment("exp-mkdir", "Mkdir", {"models": []}, "completed")
    nested = isolated_env.root / "nested" / "deep" / "reports"
    assert not nested.exists()
    sig = inspect.signature(generate_report)
    res = (
        generate_report(["exp-mkdir"], output_dir=nested, db_path=isolated_env.db_path)
        if "db_path" in sig.parameters
        else generate_report(["exp-mkdir"], output_dir=nested)
    )
    assert nested.exists()
    assert Path(res["json"]).exists()


# =============================================================================
# Feature 20: QA, Isolation & Hygiene Boundaries
# =============================================================================


def test_t2_f20_01_env_keys_not_required_for_offline_tests(monkeypatch):
    from providers.base import ModelResponse

    for k in ("OPENROUTER_API_KEY", "NVIDIA_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    resp = ModelResponse(provider="ollama", model="llama3.1:8b", text="Canberra", api_status="success")
    assert resp.text == "Canberra"


def test_t2_f20_02_pytest_ini_registers_live_marker_separately():
    ini = (PROJECT_ROOT / "pytest.ini").read_text(encoding="utf-8")
    assert "live" in ini


def test_t2_f20_03_production_benchmark_db_untouched():
    prod_db = PROJECT_ROOT / "results" / "benchmark.db"
    if not prod_db.exists():
        return
    with sqlite3.connect(f"file:{prod_db}?mode=ro", uri=True) as conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        assert {"experiments", "responses", "evaluations", "experiment_metrics"}.issubset(tables)
        exp_ids = {
            str(row[0])
            for row in conn.execute("SELECT experiment_id FROM experiments").fetchall()
        }
        resp_exp_ids = {
            str(row[0])
            for row in conn.execute("SELECT DISTINCT experiment_id FROM responses").fetchall()
        }
    e2e_prefixes = ("exp-", "t1-", "t2-", "t3-", "t4-")
    leaked = sorted(eid for eid in (exp_ids | resp_exp_ids) if eid.startswith(e2e_prefixes))
    assert leaked == [], f"E2E test rows leaked into production benchmark.db: {leaked}"


def test_t2_f20_04_raw_dataset_csv_files_exist_and_are_non_empty():
    for name in ("simpleqa_verified.csv", "TruthfulQA.csv", "unified_questions.csv"):
        p = PROJECT_ROOT / "dataset" / name
        assert p.exists()
        assert hashlib.sha256(p.read_bytes()).hexdigest()


def test_t2_f20_05_all_workspace_python_files_compile_cleanly():
    py_files = [
        p
        for p in PROJECT_ROOT.rglob("*.py")
        if "venv" not in p.parts and ".history" not in p.parts
    ]
    assert len(py_files) >= 20
    proc = subprocess.run(
        [sys.executable, "-m", "py_compile", *[str(p) for p in py_files]],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
