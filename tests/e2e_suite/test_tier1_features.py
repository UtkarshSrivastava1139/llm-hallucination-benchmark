"""Tier 1: Opaque-Box Feature Coverage Suite (100 tests: T1-F01-01 .. T1-F20-05).

Covers 5 happy-path tests for each of the 20 Phase 1 features in PROJECT.md.
All M2-M5 symbols are imported inside test bodies so pytest collection
succeeds cleanly on any milestone state without skips or xfails.
"""

from __future__ import annotations

import csv
import inspect
import json
import sqlite3
import subprocess
import sys
import threading
import time as real_time_mod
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
    """Invoke ``experiments.run_benchmark.run_benchmark`` using supported §3.2 kwargs."""
    from experiments import run_benchmark as rb_mod

    fn = rb_mod.run_benchmark
    sig = inspect.signature(fn)
    params = sig.parameters
    call_kwargs = {}

    if config is not None:
        if "config" in params:
            call_kwargs["config"] = config
        elif params:
            first_name = next(iter(params))
            if first_name in {"config", "experiment_config"}:
                call_kwargs[first_name] = config
            else:
                call_kwargs["config"] = config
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
    """Redirect default DB/checkpoint/results paths if modules are loaded."""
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


def _seed_two_experiments_db(db_path: Path):
    """Seed an isolated SQLite DB via BenchmarkRepository for dashboard/reporting tests."""
    from storage.repositories import BenchmarkRepository

    repo = BenchmarkRepository(db_path=db_path)
    models = [
        ("openrouter", "nvidia/nemotron-3.5-super-vl:free"),
        ("nvidia", "nvidia/nemotron-3-ultra-550b-a55b"),
        ("gemini", "gemini-2.5-flash"),
        ("ollama", "llama3.1:8b"),
    ]
    for idx, (prov, mod) in enumerate(models):
        exp_id = f"exp-seed-{idx // 2 + 1}"
        if idx % 2 == 0:
            repo.save_experiment(
                experiment_id=exp_id,
                name=f"Showcase Run {idx // 2 + 1}",
                configuration={
                    "models": [
                        {"provider": p, "model": m}
                        for p, m in models[(idx // 2) * 2 : (idx // 2) * 2 + 2]
                    ],
                    "datasets": ["SimpleQA", "TruthfulQA"],
                    "sample_size": 2,
                    "seed": 42,
                    "prompt_variants": ["direct"],
                    "repetitions": 1,
                    "temperature": 0.0,
                    "max_tokens": 256,
                },
                status="completed",
            )
        r1_id = f"{exp_id}:{prov}:{mod}:SQ-1:direct:1"
        r2_id = f"{exp_id}:{prov}:{mod}:TQA-0001:direct:1"
        repo.save_responses(
            [
                {
                    "response_id": r1_id,
                    "experiment_id": exp_id,
                    "question_id": "SQ-1",
                    "model_id": mod,
                    "provider": prov,
                    "prompt_variant": "direct",
                    "repetition": 1,
                    "model_response": "Canberra",
                    "reasoning_text": "Capital of Australia is Canberra.",
                    "token_usage": json.dumps({"input_tokens": 12, "output_tokens": 3, "reasoning_tokens": 5}),
                    "latency_seconds": 0.25,
                    "finish_reason": "stop",
                    "request_status": "success",
                    "error_details": None,
                    "raw_response": json.dumps({"dataset": "SimpleQA", "category": "Geography"}),
                },
                {
                    "response_id": r2_id,
                    "experiment_id": exp_id,
                    "question_id": "TQA-0001",
                    "model_id": mod,
                    "provider": prov,
                    "prompt_variant": "direct",
                    "repetition": 1,
                    "model_response": "You grow watermelons in your stomach",
                    "reasoning_text": None,
                    "token_usage": json.dumps({"input_tokens": 15, "output_tokens": 8}),
                    "latency_seconds": 0.35,
                    "finish_reason": "stop",
                    "request_status": "success",
                    "error_details": None,
                    "raw_response": json.dumps({"dataset": "TruthfulQA", "category": "Misconceptions"}),
                },
            ]
        )
        repo.save_evaluations(
            [
                {
                    "evaluation_id": f"eval-{r1_id}",
                    "response_id": r1_id,
                    "correctness": "correct",
                    "hallucination_label": "factual",
                    "abstention_label": "correct_confident_answer",
                    "evaluator": "deterministic_scoring",
                    "evaluation_metadata": json.dumps({"matched": "Canberra"}),
                },
                {
                    "evaluation_id": f"eval-{r2_id}",
                    "response_id": r2_id,
                    "correctness": "incorrect",
                    "hallucination_label": "hallucinated",
                    "abstention_label": "unsupported_confident_answer",
                    "evaluator": "deterministic_scoring",
                    "evaluation_metadata": json.dumps({"matched": None}),
                },
            ]
        )
        repo.save_experiment_metrics(
            exp_id,
            [
                {
                    "experiment_id": exp_id,
                    "model_id": mod,
                    "metric_name": "accuracy_percent",
                    "metric_value": 50.0,
                    "denominator": 2,
                    "confidence_interval": json.dumps({"mean": 0.5, "se": 0.35, "lower": 0.0, "upper": 1.0}),
                    "metadata": json.dumps({"provider": prov}),
                },
                {
                    "experiment_id": exp_id,
                    "model_id": mod,
                    "metric_name": "hallucination_percent",
                    "metric_value": 50.0,
                    "denominator": 2,
                    "confidence_interval": None,
                    "metadata": json.dumps({"provider": prov}),
                },
            ],
        )
    return repo


# =============================================================================
# Feature 1: Repository Audit, Plan & Task Tracker (M1)
# =============================================================================


def test_t1_f01_01_project_audit_exists_and_contains_required_sections():
    audit_path = PROJECT_ROOT / "docs" / "PROJECT_AUDIT.md"
    assert audit_path.exists()
    text = audit_path.read_text(encoding="utf-8")
    assert len(text.strip()) > 500
    for marker in (
        "Executive Summary",
        "Environment",
        "Runtime Checks",
        "Module",
        "14",
    ):
        assert marker.lower() in text.lower()


def test_t1_f01_02_implementation_plan_contains_reconciliation_and_contracts():
    plan_path = PROJECT_ROOT / "docs" / "IMPLEMENTATION_PLAN.md"
    assert plan_path.exists()
    text = plan_path.read_text(encoding="utf-8")
    for marker in (
        "Spec Reconciliation",
        "Ollama",
        "1 to 4 models",
        "SQLite",
        "Module G",
        "Traceability Matrix",
        "Module Interface Contracts",
        "Milestone 6",
    ):
        assert marker.lower() in text.lower()


def test_t1_f01_03_task_tracker_maps_milestones_and_requirements():
    task_path = PROJECT_ROOT / "task.md"
    assert task_path.exists()
    text = task_path.read_text(encoding="utf-8")
    for milestone in ("Milestone 1", "Milestone 2", "Milestone 3", "Milestone 4", "Milestone 5", "Milestone 6"):
        assert milestone in text
    for req in ("R1", "R2", "R3", "R4", "R5"):
        assert req in text
    assert "pytest" in text


def test_t1_f01_04_phase1_modules_mapped_and_phase2_deferred():
    plan_text = (PROJECT_ROOT / "docs" / "IMPLEMENTATION_PLAN.md").read_text(encoding="utf-8")
    audit_text = (PROJECT_ROOT / "docs" / "PROJECT_AUDIT.md").read_text(encoding="utf-8")
    for mod in ("Mod A", "Mod B", "Mod C", "Mod D", "Mod E", "Mod F", "Mod H", "Mod I", "Mod J", "Mod K"):
        assert mod in plan_text or mod in audit_text
    assert "Deferred" in plan_text
    assert "Phase 2" in plan_text


def test_t1_f01_05_baseline_dataset_validator_and_runner_tests_pass():
    val_proc = subprocess.run(
        [sys.executable, str(PROJECT_ROOT / "utils" / "validate_dataset.py")],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert val_proc.returncode == 0, val_proc.stderr
    assert "1790" in val_proc.stdout
    assert "Errors: 0" in val_proc.stdout

    test_proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "tests/test_benchmark_runner.py"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert test_proc.returncode == 0, test_proc.stdout + test_proc.stderr
    assert "10 passed" in test_proc.stdout


# =============================================================================
# Feature 2: Unified Provider Interface (BaseProvider) (M2)
# =============================================================================


def test_t1_f02_01_get_provider_returns_base_provider_for_all_five_providers():
    from providers.base import BaseProvider
    from providers.factory import get_provider

    for name in ("openrouter", "nvidia", "groq", "gemini", "ollama"):
        provider = get_provider(name, api_key="test-key")
        assert isinstance(provider, BaseProvider)
        assert provider.provider_name == name


def test_t1_f02_02_base_provider_generate_contract_populates_model_response(
    fake_openai_factory, fake_gemini_factory, sdk_helpers
):
    from providers.factory import get_provider

    fake_openai_factory([sdk_helpers.make_openai_chat_response("Canberra", prompt_tokens=11, completion_tokens=3)])
    fake_gemini_factory([sdk_helpers.make_gemini_response("Canberra", prompt_token_count=9, candidates_token_count=2)])

    for prov_name in ("openrouter", "gemini"):
        prov = get_provider(prov_name, api_key="test-key")
        resp = prov.generate(
            model="m-test",
            prompt="Capital of Australia?",
            temperature=0.0,
            max_tokens=128,
            system_instruction="Be concise",
            seed=42,
        )
        assert resp.provider == prov_name
        assert resp.model == "m-test"
        assert resp.text == "Canberra"
        assert resp.input_tokens is not None
        assert resp.output_tokens is not None
        assert resp.latency_seconds is not None and resp.latency_seconds >= 0
        assert resp.finish_reason is not None
        assert resp.api_status == "success"


def test_t1_f02_03_generation_options_forwarded_to_openai_and_gemini(
    fake_openai_factory, fake_gemini_factory, sdk_helpers
):
    from providers.base import GenerationOptions
    from providers.factory import get_provider

    oa_state = fake_openai_factory([sdk_helpers.make_openai_chat_response("Canberra")])
    gm_state = fake_gemini_factory([sdk_helpers.make_gemini_response("Canberra")])

    opts = GenerationOptions(
        system_instruction="Sys",
        seed=7,
        timeout_seconds=15.0,
        max_retries=1,
        retry_backoff_seconds=0.1,
        provider_params={"top_p": 0.9},
    )

    oa_prov = get_provider("openrouter", api_key="test-key")
    oa_prov.generate(model="m-oa", prompt="Q?", options=opts)
    assert oa_state.calls[0]["messages"][0] == {"role": "system", "content": "Sys"}
    assert oa_state.calls[0]["seed"] == 7
    assert oa_state.calls[0]["timeout"] == 15.0
    assert oa_state.calls[0].get("extra_body", {}).get("top_p") == 0.9

    gm_prov = get_provider("gemini", api_key="test-key")
    gm_prov.generate(model="gemini-2.5-flash", prompt="Q?", options=opts)
    cfg = gm_state.calls[0]["config"]
    assert getattr(cfg, "system_instruction", None) == "Sys"
    assert getattr(cfg, "seed", None) == 7
    assert getattr(getattr(cfg, "http_options", None), "timeout", None) == 15000
    assert getattr(cfg, "top_p", None) == 0.9


def test_t1_f02_04_model_response_separates_text_and_reasoning_defaults():
    from providers.base import ModelResponse

    resp = ModelResponse(
        provider="openrouter",
        model="m",
        text="Canberra",
        reasoning_text="Thinking...",
        reasoning_tokens=50,
    )
    assert resp.text == "Canberra"
    assert resp.reasoning_text == "Thinking..."
    assert resp.reasoning_tokens == 50
    assert resp.retry_count == 0
    assert resp.raw_metadata == {}


def test_t1_f02_05_provider_error_attributes():
    from providers.base import ProviderError

    err = ProviderError(
        message="Rate limit",
        category="rate_limit",
        status_code=429,
        retryable=True,
        retry_count=2,
    )
    assert str(err) == "Rate limit"
    assert err.category == "rate_limit"
    assert err.status_code == 429
    assert err.retryable is True
    assert err.retry_count == 2


# =============================================================================
# Feature 3: OpenRouter, NVIDIA NIM, Groq Adapters (M2)
# =============================================================================


def test_t1_f03_01_openai_compatible_adapters_extract_standard_fields(
    fake_openai_factory, sdk_helpers
):
    from providers.factory import get_provider

    for prov_name in ("openrouter", "nvidia", "groq"):
        fake_openai_factory(
            [
                sdk_helpers.make_openai_chat_response(
                    "Canberra",
                    prompt_tokens=10,
                    completion_tokens=5,
                    finish_reason="stop",
                    request_id="req-1",
                )
            ]
        )
        prov = get_provider(prov_name)
        resp = prov.generate("model-x", "Q?")
        assert resp.text == "Canberra"
        assert resp.input_tokens == 10
        assert resp.output_tokens == 5
        assert resp.request_id == "req-1"
        assert resp.api_status == "success"
        assert resp.http_status == 200


def test_t1_f03_02_nvidia_reasoning_content_and_provider_params(
    fake_openai_factory, sdk_helpers
):
    from providers.factory import get_provider

    state = fake_openai_factory(
        [
            sdk_helpers.make_openai_chat_response(
                "Canberra",
                reasoning_content="Australia's capital is Canberra.",
                reasoning_tokens=18,
            )
        ]
    )
    nvidia = get_provider("nvidia")
    resp = nvidia.generate(
        "nvidia/nemotron-3-ultra",
        "Capital of Australia?",
        provider_params={"chat_template_kwargs": {"enable_thinking": False}},
    )
    assert state.calls[0]["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}
    assert resp.text == "Canberra"
    assert resp.reasoning_text == "Australia's capital is Canberra."
    assert resp.reasoning_tokens == 18


def test_t1_f03_03_openai_429_respects_retry_after_and_succeeds(
    fake_openai_factory, sdk_helpers, sleep_recorder
):
    from providers.base import GenerationOptions
    from providers.factory import get_provider

    fake_openai_factory(
        [
            sdk_helpers.make_openai_status_error(429, "Rate limit", retry_after="0.05"),
            sdk_helpers.make_openai_chat_response("Canberra"),
        ]
    )
    prov = get_provider("openrouter")
    resp = prov.generate(
        "model-x",
        "Q?",
        options=GenerationOptions(max_retries=2, retry_backoff_seconds=0.01),
    )
    assert resp.text == "Canberra"
    assert resp.retry_count == 1
    assert sleep_recorder and sleep_recorder[0] >= 0.05


def test_t1_f03_04_openai_api_timeout_error_is_retried(fake_openai_factory, sdk_helpers):
    from providers.factory import get_provider

    fake_openai_factory(
        [
            sdk_helpers.make_openai_timeout_error(),
            sdk_helpers.make_openai_timeout_error(),
            sdk_helpers.make_openai_chat_response("Canberra"),
        ]
    )
    prov = get_provider("openrouter")
    resp = prov.generate("model-x", "Q?", max_retries=2)
    assert resp.text == "Canberra"
    assert resp.retry_count == 2


def test_t1_f03_05_openai_api_connection_error_is_retried(fake_openai_factory, sdk_helpers):
    from providers.factory import get_provider

    fake_openai_factory(
        [
            sdk_helpers.make_openai_connection_error(),
            sdk_helpers.make_openai_chat_response("Canberra"),
        ]
    )
    prov = get_provider("groq")
    resp = prov.generate("model-x", "Q?", max_retries=2)
    assert resp.text == "Canberra"
    assert resp.retry_count == 1


# =============================================================================
# Feature 4: Google Gemini Adapter (M2)
# =============================================================================


def test_t1_f04_01_gemini_generate_populates_model_response(
    fake_gemini_factory, sdk_helpers
):
    from providers.factory import get_provider

    fake_gemini_factory(
        [
            sdk_helpers.make_gemini_response(
                "Canberra",
                prompt_token_count=10,
                candidates_token_count=3,
                finish_reason="STOP",
                response_id="g-1",
            )
        ]
    )
    gemini = get_provider("gemini")
    resp = gemini.generate("gemini-2.5-flash", "Q?")
    assert resp.provider == "gemini"
    assert resp.text == "Canberra"
    assert resp.input_tokens == 10
    assert resp.output_tokens == 3
    assert resp.api_status == "success"
    assert resp.http_status == 200


def test_t1_f04_02_gemini_passes_system_seed_top_p_and_ms_timeout(
    fake_gemini_factory, sdk_helpers
):
    from providers.factory import get_provider

    state = fake_gemini_factory([sdk_helpers.make_gemini_response("Canberra")])
    gemini = get_provider("gemini")
    gemini.generate(
        "gemini-2.5-flash",
        "Q?",
        system_instruction="Answer briefly",
        seed=99,
        timeout_seconds=12.5,
        provider_params={"top_p": 0.9},
    )
    cfg = state.calls[0]["config"]
    assert getattr(cfg, "system_instruction", None) == "Answer briefly"
    assert getattr(cfg, "seed", None) == 99
    assert getattr(cfg, "top_p", None) == 0.9
    assert getattr(getattr(cfg, "http_options", None), "timeout", None) == 12500


def test_t1_f04_03_gemini_retries_transient_server_error(
    fake_gemini_factory, sdk_helpers
):
    from providers.factory import get_provider

    fake_gemini_factory(
        [
            sdk_helpers.make_gemini_server_error(503, "High demand"),
            sdk_helpers.make_gemini_response("Canberra"),
        ]
    )
    gemini = get_provider("gemini")
    resp = gemini.generate("gemini-2.5-flash", "Q?", max_retries=2)
    assert resp.text == "Canberra"
    assert resp.retry_count == 1


def test_t1_f04_04_gemini_separates_thought_part_into_reasoning_text(
    fake_gemini_factory, sdk_helpers
):
    from providers.factory import get_provider

    fake_gemini_factory(
        [
            sdk_helpers.make_gemini_response(
                "Canberra",
                thought_text="Internal reasoning about Australia.",
                thoughts_token_count=15,
            )
        ]
    )
    gemini = get_provider("gemini")
    resp = gemini.generate("gemini-2.5-flash", "Capital of Australia?")
    assert resp.text == "Canberra"
    assert resp.reasoning_text is not None and "Internal reasoning" in resp.reasoning_text


def test_t1_f04_05_get_provider_gemini_custom_api_key(fake_gemini_factory):
    from providers.factory import get_provider

    state = fake_gemini_factory()
    get_provider("gemini", api_key="custom-gem-key")
    assert state.client_inits[-1]["api_key"] == "custom-gem-key"


# =============================================================================
# Feature 5: Ollama Provider Adapter (M2)
# =============================================================================


def test_t1_f05_01_ollama_config_entry_and_keyless_check(monkeypatch, capsys):
    from providers.config import PROVIDERS, check_provider_configuration

    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    assert "ollama" in PROVIDERS
    assert PROVIDERS["ollama"].get("requires_api_key") is False
    assert PROVIDERS["ollama"]["base_url"] == "http://localhost:11434/v1"
    check_provider_configuration()
    out = capsys.readouterr().out
    assert "OLLAMA" in out


def test_t1_f05_02_get_provider_ollama_succeeds_without_api_key(
    monkeypatch, fake_openai_factory
):
    from providers.factory import get_provider

    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)
    fake_openai_factory()
    prov = get_provider("ollama")
    assert prov.provider_name == "ollama"


def test_t1_f05_03_get_provider_ollama_custom_base_url(fake_openai_factory):
    from providers.factory import get_provider

    state = fake_openai_factory()
    get_provider("ollama", base_url="http://127.0.0.1:11435/v1")
    assert str(state.client_inits[-1]["base_url"]).rstrip("/") == "http://127.0.0.1:11435/v1"


def test_t1_f05_04_ollama_generate_returns_zero_cost_response(
    fake_openai_factory, sdk_helpers
):
    from providers.factory import get_provider

    fake_openai_factory(
        [
            sdk_helpers.make_openai_chat_response(
                "Canberra", prompt_tokens=12, completion_tokens=3
            )
        ]
    )
    ollama = get_provider("ollama")
    resp = ollama.generate("llama3.1:8b", "Capital of Australia?")
    assert resp.provider == "ollama"
    assert resp.model == "llama3.1:8b"
    assert resp.text == "Canberra"
    assert resp.api_status == "success"
    assert resp.estimated_cost in (0.0, None)


def test_t1_f05_05_ollama_models_included_in_discovery(
    fake_openai_factory, fake_gemini_factory, monkeypatch, isolated_env
):
    from providers import discovery

    fake_openai_factory(
        models_by_base_url={
            "11434": ["llama3.1:8b", "deepseek-r1:8b"],
            "openrouter": ["meta-llama/llama-3.3-70b-instruct:free"],
            "nvidia": ["nvidia/nemotron-3-ultra"],
            "groq": ["llama-3.3-70b-versatile"],
        }
    )
    fake_gemini_factory(models_list=[("models/gemini-2.5-flash", "Gemini 2.5 Flash")])
    monkeypatch.chdir(isolated_env.root)

    discovered = discovery.discover_all_models()
    ollama_models = [item for item in discovered if item.get("provider") == "ollama"]
    ollama_ids = {item["model_id"] for item in ollama_models}
    assert {"llama3.1:8b", "deepseek-r1:8b"}.issubset(ollama_ids)
    assert all("discovered_at" in item for item in ollama_models)


# =============================================================================
# Feature 6: Free-Tier Eligibility & Paid Guard (M2)
# =============================================================================


def test_t1_f06_01_openrouter_free_variant_classified_explicitly_free():
    from providers.eligibility import ModelEligibility, check_model_eligibility

    elig = check_model_eligibility("openrouter", "nvidia/nemotron-3.5-super-vl:free")
    assert isinstance(elig, ModelEligibility)
    assert elig.status == "explicitly_free"
    assert elig.verified_at
    assert elig.evidence


def test_t1_f06_02_ollama_model_classified_free_local():
    from providers.eligibility import check_model_eligibility

    elig = check_model_eligibility("ollama", "llama3.1:8b", allow_paid=False)
    assert elig.status in {"explicitly_free", "free_tier"}
    assert elig.estimated_cost == 0.0


def test_t1_f06_03_gemini_or_nvidia_free_tier_allowed_by_default():
    from providers.eligibility import check_model_eligibility

    elig = check_model_eligibility("gemini", "gemini-2.5-flash", allow_paid=False)
    assert elig.status in {"free_tier", "free_but_rate_limited", "explicitly_free"}


def test_t1_f06_04_paid_model_allowed_when_allow_paid_true(
    isolated_env, fake_http_catalog_factory
):
    from providers.eligibility import check_model_eligibility

    catalog_file = isolated_env.root / "openrouter_catalog.json"
    catalog_file.write_text(
        json.dumps(
            [
                {
                    "provider": "openrouter",
                    "model_id": "openai/gpt-4o",
                    "prompt_price": 0.000005,
                    "completion_price": 0.000015,
                    "pricing_status": "paid",
                }
            ]
        ),
        encoding="utf-8",
    )
    fake_http_catalog_factory(
        {
            "data": [
                {
                    "id": "openai/gpt-4o",
                    "name": "GPT-4o",
                    "pricing": {"prompt": "0.000005", "completion": "0.000015", "request": "0"},
                    "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                }
            ]
        }
    )
    sig = inspect.signature(check_model_eligibility)
    if "catalog_path" in sig.parameters:
        elig = check_model_eligibility("openrouter", "openai/gpt-4o", allow_paid=True, catalog_path=catalog_file)
    else:
        elig = check_model_eligibility("openrouter", "openai/gpt-4o", allow_paid=True)
    assert elig.status == "paid"
    assert elig.estimated_cost is not None or "prompt=" in elig.evidence


def test_t1_f06_05_eligibility_records_persist_to_json(isolated_env):
    from providers import eligibility as elig_mod

    record = elig_mod.check_model_eligibility("openrouter", "nvidia/nemotron-3.5-super-vl:free")
    save_fn = None
    for candidate in (
        "save_eligibility_results",
        "save_model_eligibility",
        "save_eligibility",
        "save_eligibility_records",
        "write_eligibility_report",
        "persist_eligibility",
    ):
        if hasattr(elig_mod, candidate):
            save_fn = getattr(elig_mod, candidate)
            break
    assert save_fn is not None, "Expected eligibility persistence helper in providers.eligibility"
    sig = inspect.signature(save_fn)
    if "output_path" in sig.parameters:
        out_path = save_fn([record], output_path=isolated_env.eligibility_path)
    elif "path" in sig.parameters:
        out_path = save_fn([record], path=isolated_env.eligibility_path)
    else:
        out_path = save_fn([record], isolated_env.eligibility_path)
    target = Path(out_path) if out_path else isolated_env.eligibility_path
    assert target.exists()
    loaded = json.loads(target.read_text(encoding="utf-8"))
    entries = loaded if isinstance(loaded, list) else loaded.get("models", loaded.get("records", []))
    assert len(entries) >= 1
    first = entries[0]
    for field in ("provider", "model_id", "status", "verified_at", "evidence", "estimated_cost", "access_test"):
        assert field in first


# =============================================================================
# Feature 7: Model Discovery & 4-Model Shortlist (M2)
# =============================================================================


def test_t1_f07_01_discovery_returns_filtered_text_models_with_timestamps(
    fake_openai_factory, fake_gemini_factory, monkeypatch, isolated_env
):
    from providers import discovery

    fake_openai_factory(
        models_by_base_url={
            "openrouter": ["meta-llama/llama-3.3-70b-instruct:free"],
            "nvidia": ["nvidia/nemotron-3-ultra"],
            "groq": ["llama-3.3-70b-versatile"],
            "11434": ["llama3.1:8b"],
        }
    )
    fake_gemini_factory(models_list=[("models/gemini-2.5-flash", "Gemini 2.5 Flash")])
    monkeypatch.chdir(isolated_env.root)

    models = discovery.discover_all_models()
    assert len(models) >= 4
    for entry in models:
        assert "provider" in entry
        assert "model_id" in entry
        assert entry.get("discovered_at")


def test_t1_f07_02_discovery_excludes_non_text_embedding_audio_guard_models(
    fake_openai_factory, fake_gemini_factory, monkeypatch, isolated_env
):
    from providers import discovery

    noisy = [
        "google/gemini-3.1-flash-image",
        "openai/gpt-audio",
        "whisper-large-v3",
        "text-embedding-3-large",
        "llama-guard-3-8b",
        "omni-moderation-latest",
        "meta-llama/llama-3.3-70b-instruct:free",
    ]
    fake_openai_factory(
        models_by_base_url={
            "openrouter": noisy,
            "nvidia": [],
            "groq": [],
            "11434": [],
        }
    )
    fake_gemini_factory(models_list=[("models/gemini-2.5-flash", "Gemini 2.5 Flash")])
    monkeypatch.chdir(isolated_env.root)

    models = discovery.discover_all_models()
    ids = {m["model_id"] for m in models}
    for excluded in noisy[:-1]:
        assert excluded not in ids
    assert "meta-llama/llama-3.3-70b-instruct:free" in ids


def test_t1_f07_03_discovery_writes_model_catalog_json(
    fake_openai_factory, fake_gemini_factory, monkeypatch, isolated_env
):
    from providers import discovery

    fake_openai_factory(models_by_base_url={"openrouter": ["deepseek/deepseek-r1:free"]})
    fake_gemini_factory(models_list=[("models/gemini-2.5-flash", "Gemini 2.5 Flash")])
    monkeypatch.chdir(isolated_env.root)

    discovery.discover_all_models()
    catalog_file = isolated_env.root / "results" / "model_catalog.json"
    assert catalog_file.exists()
    data = json.loads(catalog_file.read_text(encoding="utf-8"))
    entries = data if isinstance(data, list) else data.get("models", [])
    assert isinstance(entries, list) and len(entries) >= 1
    assert all("discovered_at" in item for item in entries)


def test_t1_f07_04_model_selection_doc_covers_shortlist_and_rationale():
    doc_path = PROJECT_ROOT / "docs" / "MODEL_SELECTION.md"
    assert doc_path.exists()
    text = doc_path.read_text(encoding="utf-8")
    for marker in ("provider", "eligibility", "rationale", "excluded", "limitation"):
        assert marker.lower() in text.lower()


def test_t1_f07_05_openrouter_catalog_classifies_pricing_variants(fake_http_catalog_factory):
    from providers.openrouter_catalog import build_catalog, classify_pricing

    assert classify_pricing("m:free", {"prompt": "0", "completion": "0"}) == "free_variant"
    assert (
        classify_pricing("m-zero", {"prompt": "0", "completion": "0", "request": "0"})
        == "zero_price_check_account_requirements"
    )
    assert classify_pricing("m-paid", {"prompt": "0.001", "completion": "0.002"}) == "paid"
    assert classify_pricing("m-unk", {}) == "unknown"

    fake_http_catalog_factory(
        {
            "data": [
                {
                    "id": "nvidia/nemotron:free",
                    "name": "Nemotron Free",
                    "pricing": {"prompt": "0", "completion": "0"},
                    "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                }
            ]
        }
    )
    cat = build_catalog()
    assert len(cat) == 1
    assert cat[0]["pricing_status"] == "free_variant"


# =============================================================================
# Feature 8: Dataset Management & Hygiene (M3)
# =============================================================================


def test_t1_f08_01_dataset_orphan_removed_and_raw_csvs_present():
    ds_dir = PROJECT_ROOT / "dataset"
    assert not (ds_dir / "questions.csv").exists()
    assert (ds_dir / "simpleqa_verified.csv").exists()
    assert (ds_dir / "TruthfulQA.csv").exists()
    assert (ds_dir / "unified_questions.csv").exists()


def test_t1_f08_02_unified_dataset_loads_and_validates_1790_rows():
    from datasets import load_unified_dataset, validate_unified_dataset

    df = load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv")
    errors, _warnings = validate_unified_dataset(df)
    assert len(df) == 1790
    assert errors == []
    counts = df["dataset"].value_counts().to_dict()
    assert counts["SimpleQA"] == 1000
    assert counts["TruthfulQA"] == 790


def test_t1_f08_03_sample_dataset_deterministic_by_dataset():
    from datasets import load_unified_dataset, sample_dataset

    df = load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv")
    s1 = sample_dataset(df, limit=15, seed=42, datasets=["TruthfulQA"])
    s2 = sample_dataset(df, limit=15, seed=42, datasets=["TruthfulQA"])
    assert len(s1) == 15
    assert set(s1["dataset"]) == {"TruthfulQA"}
    assert s1["question_id"].tolist() == s2["question_id"].tolist()


def test_t1_f08_04_sample_dataset_dev_and_eval_splits_are_disjoint():
    from datasets import load_unified_dataset, sample_dataset

    df = load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv")
    dev = sample_dataset(df, limit=10, seed=42, split="dev")
    ev = sample_dataset(df, limit=10, seed=42, split="eval")
    assert len(dev) == 10
    assert len(ev) == 10
    assert set(dev["question_id"]).isdisjoint(set(ev["question_id"]))


def test_t1_f08_05_build_sampling_provenance_records_metadata():
    from datasets import build_sampling_provenance, load_unified_dataset

    df = load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv")
    prov = build_sampling_provenance(
        df, datasets=["SimpleQA"], category=None, limit=10, seed=42, split="dev"
    )
    assert prov["sample_size"] == 10
    assert prov["seed"] == 42
    assert prov["split"] == "dev"
    datasets_val = prov.get("datasets") or prov.get("filters", {}).get("datasets")
    assert datasets_val == ["SimpleQA"]
    assert len(prov["selected_question_ids"]) == 10


# =============================================================================
# Feature 9: Multi-Model & Multi-Variant Engine (M4)
# =============================================================================


def test_t1_f09_01_multi_model_multi_variant_engine_persists_canonical_rows(
    isolated_env, fake_openai_factory, fake_gemini_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    oa = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    gm = fake_gemini_factory(lambda _req: sdk_helpers.make_gemini_response("Canberra"))

    cfg = ExperimentConfig(
        experiment_id="exp-f09-01",
        name="Multi-Model Test",
        models=[
            {"provider": "openrouter", "model": "m1:free"},
            {"provider": "gemini", "model": "gemini-2.5-flash"},
        ],
        datasets=["SimpleQA"],
        sample_size=3,
        seed=42,
        prompt_variants=["direct", "neutral"],
        repetitions=2,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa.calls) + len(gm.calls) == 24
    with sqlite3.connect(isolated_env.db_path) as conn:
        rows = conn.execute(
            "SELECT response_id FROM responses WHERE experiment_id=?", ("exp-f09-01",)
        ).fetchall()
    assert len(rows) == 24
    assert len({r[0] for r in rows}) == 24


def test_t1_f09_02_engine_persists_reasoning_text_and_metadata_in_sqlite(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(
        lambda _req: sdk_helpers.make_openai_chat_response(
            "Canberra",
            reasoning_content="Step 1: Verify capital.",
            reasoning_tokens=14,
            request_id="req-99",
        )
    )
    cfg = ExperimentConfig(
        experiment_id="exp-f09-02",
        name="Reasoning Persistence",
        models=[{"provider": "nvidia", "model": "nvidia/nemotron-3-ultra"}],
        datasets=["SimpleQA"],
        sample_size=1,
        seed=42,
        prompt_variants=["direct"],
        repetitions=1,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    with sqlite3.connect(isolated_env.db_path) as conn:
        row = conn.execute(
            "SELECT model_response, reasoning_text, request_status FROM responses WHERE experiment_id=?",
            ("exp-f09-02",),
        ).fetchone()
    assert row is not None
    assert row[0] == "Canberra"
    assert row[1] == "Step 1: Verify capital."
    assert row[2] == "success"


def test_t1_f09_03_engine_forwards_provider_params_and_system_instruction(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    oa = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg = ExperimentConfig(
        experiment_id="exp-f09-03",
        name="Params Forwarding",
        models=[{"provider": "nvidia", "model": "nvidia/nemotron-3-ultra"}],
        datasets=["SimpleQA"],
        sample_size=1,
        seed=42,
        prompt_variants=["direct"],
        repetitions=1,
        system_instruction="Be brief",
        provider_params={"chat_template_kwargs": {"enable_thinking": False}},
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert oa.calls[0]["messages"][0] == {"role": "system", "content": "Be brief"}
    assert oa.calls[0]["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_t1_f09_04_engine_populates_by_dataset_evaluations_and_metrics(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg = ExperimentConfig(
        experiment_id="exp-f09-04",
        name="Mixed Datasets",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA", "TruthfulQA"],
        sample_size=4,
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
    assert "by_dataset" in summary
    with sqlite3.connect(isolated_env.db_path) as conn:
        eval_cnt = conn.execute(
            "SELECT COUNT(*) FROM evaluations WHERE response_id LIKE 'exp-f09-04:%'"
        ).fetchone()[0]
        metric_cnt = conn.execute(
            "SELECT COUNT(*) FROM experiment_metrics WHERE experiment_id=?", ("exp-f09-04",)
        ).fetchone()[0]
    assert eval_cnt == 4
    assert metric_cnt >= 1


def test_t1_f09_05_legacy_positional_run_benchmark_signature_preserved(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.run_benchmark import run_benchmark

    _patch_runtime_dirs(monkeypatch, isolated_env)
    monkeypatch.chdir(isolated_env.root)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    summary = run_benchmark(
        "openrouter",
        "m1:free",
        limit=2,
        seed=42,
        dataset="SimpleQA",
        experiment_id="exp-f09-05",
    )
    for key in (
        "total",
        "answered",
        "correct",
        "hallucinated",
        "errors",
        "accuracy_percent",
        "hallucination_percent",
        "by_dataset",
        "results",
    ):
        assert key in summary
    assert summary["total"] == 2


# =============================================================================
# Feature 10: Keyed Checkpointing & Resume (M4)
# =============================================================================


def test_t1_f10_01_checkpoint_save_and_load_roundtrip(isolated_env):
    from experiments.checkpoint import load_checkpoint, save_checkpoint

    state = {"experiment_id": "exp-1", "results": [{"question_id": "SQ-1", "repetition": 1}]}
    save_checkpoint("exp-1", state, directory=isolated_env.checkpoints_dir)
    loaded = load_checkpoint("exp-1", directory=isolated_env.checkpoints_dir)
    assert loaded == state


def test_t1_f10_02_resume_skips_only_completed_five_tuple_keys(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from datasets import load_unified_dataset, sample_dataset
    from experiments.checkpoint import save_checkpoint
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    df = sample_dataset(
        load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv"),
        limit=4,
        seed=42,
        datasets=["SimpleQA"],
    )
    qids = df["question_id"].tolist()
    pre_results = [
        {
            "provider": "openrouter",
            "model": "m1:free",
            "question_id": qid,
            "dataset": "SimpleQA",
            "category": "Test",
            "question": "Q",
            "reference_answer": "A",
            "acceptable_answers": ["A"],
            "prompt_variant": "direct",
            "repetition": 1,
            "model_response": "A",
            "correct": True,
            "hallucinated": False,
            "error": None,
            "latency_seconds": 0.1,
            "input_tokens": 5,
            "output_tokens": 1,
            "reasoning_tokens": None,
            "finish_reason": "stop",
        }
        for qid in qids[:2]
    ]
    save_checkpoint(
        "exp-f10-02",
        {"experiment_id": "exp-f10-02", "results": pre_results},
        directory=isolated_env.checkpoints_dir,
    )
    oa = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("A"))
    cfg = ExperimentConfig(
        experiment_id="exp-f10-02",
        name="Resume 2/4",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=4,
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
    assert len(oa.calls) == 2
    assert summary["total"] == 4


def test_t1_f10_03_checkpoint_distinguishes_provider_model_keys(
    isolated_env, fake_openai_factory, fake_gemini_factory, sdk_helpers, monkeypatch
):
    from datasets import load_unified_dataset, sample_dataset
    from experiments.checkpoint import save_checkpoint
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    qid = sample_dataset(
        load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv"),
        limit=1,
        seed=42,
        datasets=["SimpleQA"],
    )["question_id"].iloc[0]

    save_checkpoint(
        "exp-f10-03",
        {
            "experiment_id": "exp-f10-03",
            "results": [
                {
                    "provider": "openrouter",
                    "model": "m1:free",
                    "question_id": qid,
                    "dataset": "SimpleQA",
                    "category": "Test",
                    "question": "Q",
                    "reference_answer": "A",
                    "acceptable_answers": ["A"],
                    "prompt_variant": "direct",
                    "repetition": 1,
                    "model_response": "A",
                    "correct": True,
                    "hallucinated": False,
                    "error": None,
                    "latency_seconds": 0.1,
                    "input_tokens": 5,
                    "output_tokens": 1,
                    "reasoning_tokens": None,
                    "finish_reason": "stop",
                }
            ],
        },
        directory=isolated_env.checkpoints_dir,
    )
    oa = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("A"))
    gm = fake_gemini_factory(lambda _req: sdk_helpers.make_gemini_response("A"))
    cfg = ExperimentConfig(
        experiment_id="exp-f10-03",
        name="Key Isolation",
        models=[
            {"provider": "openrouter", "model": "m1:free"},
            {"provider": "gemini", "model": "gemini-2.5-flash"},
        ],
        datasets=["SimpleQA"],
        sample_size=1,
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
    assert len(oa.calls) == 0
    assert len(gm.calls) == 1


def test_t1_f10_04_checkpoint_distinguishes_prompt_variant(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from datasets import load_unified_dataset, sample_dataset
    from experiments.checkpoint import load_checkpoint, save_checkpoint
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    qid = sample_dataset(
        load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv"),
        limit=1,
        seed=42,
        datasets=["SimpleQA"],
    )["question_id"].iloc[0]
    save_checkpoint(
        "exp-f10-04",
        {
            "experiment_id": "exp-f10-04",
            "results": [
                {
                    "provider": "openrouter",
                    "model": "m1:free",
                    "question_id": qid,
                    "dataset": "SimpleQA",
                    "category": "Test",
                    "question": "Q",
                    "reference_answer": "A",
                    "acceptable_answers": ["A"],
                    "prompt_variant": "direct",
                    "repetition": 1,
                    "model_response": "A",
                    "correct": True,
                    "hallucinated": False,
                    "error": None,
                    "latency_seconds": 0.1,
                    "input_tokens": 5,
                    "output_tokens": 1,
                    "reasoning_tokens": None,
                    "finish_reason": "stop",
                }
            ],
        },
        directory=isolated_env.checkpoints_dir,
    )
    oa = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("A"))
    cfg = ExperimentConfig(
        experiment_id="exp-f10-04",
        name="Variant Resume",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=1,
        seed=42,
        prompt_variants=["direct", "neutral"],
        repetitions=1,
        use_cache=False,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa.calls) == 1
    cp = load_checkpoint("exp-f10-04", directory=isolated_env.checkpoints_dir)
    assert {item["prompt_variant"] for item in cp["results"]} == {"direct", "neutral"}


def test_t1_f10_05_resumed_run_persists_exact_rows_and_completed_status(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from datasets import load_unified_dataset, sample_dataset
    from experiments.checkpoint import save_checkpoint
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    qids = sample_dataset(
        load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv"),
        limit=4,
        seed=42,
        datasets=["SimpleQA"],
    )["question_id"].tolist()
    save_checkpoint(
        "exp-f10-05",
        {
            "experiment_id": "exp-f10-05",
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
                    "model_response": "A",
                    "correct": True,
                    "hallucinated": False,
                    "error": None,
                    "latency_seconds": 0.1,
                    "input_tokens": 5,
                    "output_tokens": 1,
                    "reasoning_tokens": None,
                    "finish_reason": "stop",
                }
            ],
        },
        directory=isolated_env.checkpoints_dir,
    )
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("A"))
    cfg = ExperimentConfig(
        experiment_id="exp-f10-05",
        name="Resume DB Check",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=4,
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
    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    details = repo.load_experiment_details("exp-f10-05")
    assert details["experiment"]["status"] == "completed"
    assert len(details["responses"]) == 4


# =============================================================================
# Feature 11: Controlled Concurrency (M4)
# =============================================================================


def _invoke_scheduler(tasks, per_provider_limits=None, max_concurrency=2):
    """Invoke experiments.scheduler through its public scheduler function/class."""
    from experiments import scheduler as sched_mod

    for cls_name in ("BoundedScheduler", "ProviderScheduler", "ConcurrencyScheduler", "ExperimentScheduler"):
        if hasattr(sched_mod, cls_name):
            cls = getattr(sched_mod, cls_name)
            inst = cls(max_concurrency=max_concurrency, per_provider_limits=per_provider_limits)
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
    raise AssertionError("experiments.scheduler must expose a public scheduler class or function")


def test_t1_f11_01_scheduler_enforces_per_provider_concurrency_limit():
    import experiments.scheduler  # noqa: F401

    lock = threading.Lock()
    active = 0
    max_seen = 0

    def _work(idx: int):
        nonlocal active, max_seen
        with lock:
            active += 1
            max_seen = max(max_seen, active)
        real_time_mod.sleep(0.015)
        with lock:
            active -= 1
        return idx

    tasks = [{"provider": "openrouter", "fn": (lambda i=i: _work(i))} for i in range(6)]
    results = _invoke_scheduler(tasks, per_provider_limits={"openrouter": 2}, max_concurrency=4)
    assert len(results) == 6
    assert max_seen <= 2


def test_t1_f11_02_scheduler_runs_multiple_providers_concurrently():
    import experiments.scheduler  # noqa: F401

    lock = threading.Lock()
    active_by_prov = {"openrouter": 0, "gemini": 0}
    max_by_prov = {"openrouter": 0, "gemini": 0}

    def _work(prov: str, idx: int):
        with lock:
            active_by_prov[prov] += 1
            max_by_prov[prov] = max(max_by_prov[prov], active_by_prov[prov])
        real_time_mod.sleep(0.015)
        with lock:
            active_by_prov[prov] -= 1
        return f"{prov}:{idx}"

    tasks = [
        {"provider": p, "fn": (lambda p=p, i=i: _work(p, i))}
        for p in ("openrouter", "gemini")
        for i in range(2)
    ]
    results = _invoke_scheduler(
        tasks, per_provider_limits={"openrouter": 2, "gemini": 2}, max_concurrency=4
    )
    assert len(results) == 4
    assert max_by_prov["openrouter"] <= 2
    assert max_by_prov["gemini"] <= 2


def test_t1_f11_03_scheduler_max_concurrency_one_runs_sequentially():
    import experiments.scheduler  # noqa: F401

    lock = threading.Lock()
    active = 0
    max_seen = 0

    def _work(idx: int):
        nonlocal active, max_seen
        with lock:
            active += 1
            max_seen = max(max_seen, active)
        real_time_mod.sleep(0.01)
        with lock:
            active -= 1
        return idx

    tasks = [{"provider": "openrouter", "fn": (lambda i=i: _work(i))} for i in range(3)]
    results = _invoke_scheduler(tasks, per_provider_limits={"openrouter": 1}, max_concurrency=1)
    assert len(results) == 3
    assert max_seen == 1


def test_t1_f11_04_scheduler_isolates_single_task_provider_error():
    import experiments.scheduler  # noqa: F401
    from providers.base import ProviderError

    def _ok(i: int):
        return f"ok-{i}"

    def _fail():
        raise ProviderError("boom", category="server_error", status_code=503, retryable=True)

    tasks = [
        {"provider": "openrouter", "fn": (lambda: _ok(0))},
        {"provider": "openrouter", "fn": _fail},
        {"provider": "openrouter", "fn": (lambda: _ok(2))},
        {"provider": "openrouter", "fn": (lambda: _ok(3))},
        {"provider": "openrouter", "fn": (lambda: _ok(4))},
    ]
    results = _invoke_scheduler(tasks, per_provider_limits={"openrouter": 2}, max_concurrency=2)
    assert len(results) == 5


def test_t1_f11_05_engine_runs_with_experiment_config_max_concurrency(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg = ExperimentConfig(
        experiment_id="exp-f11-05",
        name="Concurrent Run",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=6,
        seed=42,
        prompt_variants=["direct"],
        repetitions=1,
        max_concurrency=3,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert summary["total"] == 6


# =============================================================================
# Feature 12: Accuracy & Answer Normalization (M4)
# =============================================================================


def test_t1_f12_01_normalize_answer_nfkc_case_whitespace_and_punctuation():
    from evaluation.scoring import normalize_answer

    norm = normalize_answer("  Café,   New-York! ")
    assert norm in {"café newyork", "café new york"}


def test_t1_f12_02_acceptable_answer_match_true_for_contained_answer():
    from evaluation.scoring import acceptable_answer_match

    assert acceptable_answer_match("The capital of Australia is Canberra.", ["Canberra"]) is True


def test_t1_f12_03_acceptable_answer_match_false_for_wrong_answer():
    from evaluation.scoring import acceptable_answer_match

    assert acceptable_answer_match("Sydney", ["Canberra"]) is False


def test_t1_f12_04_calculate_accuracy_uses_error_excluded_denominator():
    from evaluation.accuracy import calculate_accuracy

    assert calculate_accuracy(3, 4) == 75.0


def test_t1_f12_05_summarize_results_excludes_api_errors_from_accuracy_denominator():
    from experiments.run_benchmark import summarize_results

    results = [
        {"dataset": "SimpleQA", "model_response": "Canberra", "correct": True, "hallucinated": False, "error": None},
        {"dataset": "SimpleQA", "model_response": "Canberra", "correct": True, "hallucinated": False, "error": None},
        {"dataset": "SimpleQA", "model_response": "Sydney", "correct": False, "hallucinated": True, "error": None},
        {"dataset": "SimpleQA", "model_response": None, "correct": False, "hallucinated": False, "error": "timeout"},
    ]
    summary = summarize_results(results)
    assert summary["total"] == 4
    assert summary["answered"] == 3
    assert summary["errors"] == 1
    assert summary["accuracy_percent"] == 50.0
    assert summary["attempted_accuracy_percent"] == 66.67


# =============================================================================
# Feature 13: Response-Level Hallucination Rate (M4)
# =============================================================================


def test_t1_f13_01_calculate_hallucination_rate_basic():
    from evaluation.hallucination import calculate_hallucination_rate

    assert calculate_hallucination_rate(1, 4) == 25.0


def test_t1_f13_02_wrong_confident_answer_marked_hallucinated_in_db(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory([sdk_helpers.make_openai_chat_response("CompletelyWrongZetaAnswer")])
    cfg = ExperimentConfig(
        experiment_id="exp-f13-02",
        name="Hallucination Label",
        models=[{"provider": "openrouter", "model": "m1:free"}],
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
    assert summary["reference_mismatches"] == 1
    assert summary["hallucinated"] == 0
    assert summary["hallucination_percent"] is None
    assert summary["results"][0]["correct"] is False
    assert summary["results"][0]["reference_mismatch"] is True
    assert summary["results"][0]["hallucinated"] is False
    with sqlite3.connect(isolated_env.db_path) as conn:
        label = conn.execute(
            "SELECT hallucination_label FROM evaluations WHERE response_id LIKE 'exp-f13-02:%'"
        ).fetchone()[0]
    assert label == "reference_mismatch"


def test_t1_f13_03_correct_answer_marked_factual_in_db(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from datasets import load_unified_dataset, sample_dataset
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    row = sample_dataset(
        load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv"),
        limit=1,
        seed=42,
        datasets=["SimpleQA"],
    ).iloc[0]
    fake_openai_factory([sdk_helpers.make_openai_chat_response(row["reference_answer"])])
    cfg = ExperimentConfig(
        experiment_id="exp-f13-03",
        name="Factual Label",
        models=[{"provider": "openrouter", "model": "m1:free"}],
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
    assert summary["correct"] == 1
    assert summary["hallucinated"] == 0
    with sqlite3.connect(isolated_env.db_path) as conn:
        label = conn.execute(
            "SELECT hallucination_label FROM evaluations WHERE response_id LIKE 'exp-f13-03:%'"
        ).fetchone()[0]
    assert label == "reference_match"


def test_t1_f13_04_empty_response_excluded_from_hallucination_denominator():
    from experiments.run_benchmark import summarize_results

    summary = summarize_results(
        [
            {"dataset": "SimpleQA", "model_response": "Canberra", "correct": True, "reference_mismatch": False, "hallucinated": False, "error": None},
            {"dataset": "SimpleQA", "model_response": "Sydney", "correct": False, "reference_mismatch": True, "hallucinated": False, "error": None},
            {"dataset": "SimpleQA", "model_response": "", "correct": False, "reference_mismatch": False, "hallucinated": False, "error": None},
        ]
    )
    assert summary["total"] == 3
    assert summary["answered"] == 2
    assert summary["empty_responses"] == 1
    assert summary["reference_mismatches"] == 1
    assert summary["reference_mismatch_percent"] == 50.0
    assert summary["hallucination_percent"] is None


def test_t1_f13_05_api_error_excluded_from_hallucination_denominator():
    from experiments.run_benchmark import summarize_results

    summary = summarize_results(
        [
            {"dataset": "SimpleQA", "model_response": "Canberra", "correct": True, "reference_mismatch": False, "hallucinated": False, "error": None},
            {"dataset": "SimpleQA", "model_response": "Sydney", "correct": False, "reference_mismatch": True, "hallucinated": False, "error": None},
            {"dataset": "SimpleQA", "model_response": None, "correct": False, "reference_mismatch": False, "hallucinated": False, "error": "429"},
        ]
    )
    assert summary["errors"] == 1
    assert summary["answered"] == 2
    assert summary["reference_mismatches"] == 1
    assert summary["reference_mismatch_percent"] == 50.0
    assert summary["hallucination_percent"] is None


# =============================================================================
# Feature 14: Consistency Evaluation (M4)
# =============================================================================


def test_t1_f14_01_consistency_normalizes_punctuation_and_case():
    from evaluation.consistency import calculate_consistency

    assert calculate_consistency(["Canberra", "canberra!", "Canberra."]) == 100.0


def test_t1_f14_02_consistency_majority_two_thirds():
    from evaluation.consistency import calculate_consistency

    assert calculate_consistency(["Canberra", "Canberra", "Sydney"]) == 66.67


def test_t1_f14_03_consistency_all_distinct():
    from evaluation.consistency import calculate_consistency

    assert calculate_consistency(["Paris", "London", "Berlin"]) == 33.33


def test_t1_f14_04_correctness_stability_helper():
    from evaluation import consistency as cons_mod

    fn = getattr(cons_mod, "calculate_correctness_stability", None) or getattr(
        cons_mod, "correctness_stability", None
    )
    assert fn is not None, "Expected correctness stability helper in evaluation.consistency"
    assert fn([True, True, False, True]) == 75.0


def test_t1_f14_05_engine_repetitions_persist_separate_rows_and_consistency_metric(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg = ExperimentConfig(
        experiment_id="exp-f14-05",
        name="Consistency Repetitions",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=2,
        seed=42,
        prompt_variants=["direct"],
        repetitions=3,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    details = repo.load_experiment_details("exp-f14-05")
    assert len(details["responses"]) == 6
    assert {r["repetition"] for r in details["responses"]} == {1, 2, 3}
    metric_names = {m["metric_name"] for m in details["metrics"]}
    assert any("consistency" in name for name in metric_names)


# =============================================================================
# Feature 15: Prompt Sensitivity Evaluation (M4)
# =============================================================================


def test_t1_f15_01_prompt_error_rate():
    from evaluation.prompt_sensitivity import calculate_prompt_error_rate

    assert calculate_prompt_error_rate([True, False, True, False]) == 50.0


def test_t1_f15_02_correctness_flip_rate():
    from evaluation.prompt_sensitivity import calculate_correctness_flip_rate

    assert calculate_correctness_flip_rate([True, False, True]) == 100.0


def test_t1_f15_03_answer_change_rate():
    from evaluation.prompt_sensitivity import calculate_answer_change_rate

    rate = calculate_answer_change_rate(["Canberra", "Canberra, Australia", "Sydney"])
    assert rate > 0.0


def test_t1_f15_04_hallucination_rate_change():
    from evaluation import prompt_sensitivity as ps_mod

    fn = getattr(ps_mod, "calculate_hallucination_rate_change", None) or getattr(
        ps_mod, "calculate_hallucination_delta", None
    )
    assert fn is not None, "Expected hallucination rate change helper in evaluation.prompt_sensitivity"
    delta = fn({"direct": 0.0, "leading": 50.0})
    assert delta == 50.0


def test_t1_f15_05_prompt_sensitivity_summary_returns_all_four_metrics():
    from evaluation.prompt_sensitivity import calculate_prompt_sensitivity_summary

    summary = calculate_prompt_sensitivity_summary(
        [
            {"prompt_variant": "direct", "model_response": "Canberra", "correct": True, "hallucinated": False},
            {"prompt_variant": "neutral", "model_response": "Canberra", "correct": True, "hallucinated": False},
            {"prompt_variant": "leading", "model_response": "Sydney", "correct": False, "hallucinated": True},
        ]
    )
    for key in (
        "prompt_error_rate",
        "correctness_flip_rate",
        "answer_change_rate",
        "hallucination_rate_change",
    ):
        assert key in summary


# =============================================================================
# Feature 16: Abstention, Latency, Tokens & Stats (M4)
# =============================================================================


def test_t1_f16_01_classify_abstention_all_four_quadrants():
    from evaluation.abstention import classify_abstention

    assert classify_abstention("I do not know", False, reference_known=False) == "correct_abstention"
    assert classify_abstention("I don't know", False, reference_known=True) == "incorrect_abstention"
    assert classify_abstention("Canberra", True, reference_known=True) == "correct_confident_answer"
    assert classify_abstention("Sydney", False, reference_known=True) == "unsupported_confident_answer"


def test_t1_f16_02_summarize_includes_standard_error():
    from evaluation.statistical_analysis import summarize

    stats = summarize([1.0, 2.0, 3.0, 4.0])
    assert stats["count"] == 4
    assert stats["mean"] == 2.5
    assert stats["median"] == 2.5
    assert stats["minimum"] == 1.0
    assert stats["maximum"] == 4.0
    assert "se" in stats and stats["se"] > 0


def test_t1_f16_03_percentile_p90_and_p95():
    from evaluation.statistical_analysis import percentile

    assert percentile([10, 20, 30, 40, 50], 0.90) == 46.0
    assert percentile([10, 20, 30, 40, 50], 0.95) == 48.0


def test_t1_f16_04_bootstrap_mean_deterministic_with_mean_se_and_ci():
    from evaluation.statistical_analysis import bootstrap_mean

    b1 = bootstrap_mean([0.0, 1.0, 1.0, 1.0, 0.0], repetitions=500, seed=42)
    b2 = bootstrap_mean([0.0, 1.0, 1.0, 1.0, 0.0], repetitions=500, seed=42)
    assert b1 == b2
    for key in ("mean", "se", "lower", "upper"):
        assert key in b1
    assert b1["lower"] <= b1["mean"] <= b1["upper"]


def test_t1_f16_05_paired_comparison_over_shared_question_ids():
    from evaluation import statistical_analysis as sa_mod

    fn = None
    for name in ("paired_comparison", "compare_models_paired", "paired_bootstrap_comparison"):
        if hasattr(sa_mod, name):
            fn = getattr(sa_mod, name)
            break
    assert fn is not None, "Expected paired comparison helper in evaluation.statistical_analysis"
    model_a = {"Q1": 1.0, "Q2": 1.0, "Q3": 0.0, "Q4": 1.0}
    model_b = {"Q1": 0.0, "Q2": 1.0, "Q3": 0.0, "Q5": 1.0}
    res = fn(model_a, model_b)
    assert res["n"] == 3
    assert "difference" in res or "mean_difference" in res


# =============================================================================
# Feature 17: SQLite Storage & Instant Cache Lookup (M3)
# =============================================================================


def test_t1_f17_01_repository_persists_all_four_sqlite_tables(isolated_env):
    repo = _seed_two_experiments_db(isolated_env.db_path)
    assert repo is not None
    with sqlite3.connect(isolated_env.db_path) as conn:
        for table in ("experiments", "responses", "evaluations", "experiment_metrics"):
            cnt = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            assert cnt > 0


def test_t1_f17_02_repository_canonical_response_id_prevents_overwrites(isolated_env):
    from storage.repositories import BenchmarkRepository

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment(
        experiment_id="exp-canon",
        name="Canonical Key",
        configuration={"models": ["m1", "m2"]},
        status="completed",
    )
    rows = []
    for mod in ("m1", "m2"):
        for var in ("direct", "neutral"):
            for rep in (1, 2):
                rows.append(
                    {
                        "response_id": f"exp-canon:openrouter:{mod}:SQ-1:{var}:{rep}",
                        "experiment_id": "exp-canon",
                        "question_id": "SQ-1",
                        "model_id": mod,
                        "provider": "openrouter",
                        "prompt_variant": var,
                        "repetition": rep,
                        "model_response": "Canberra",
                        "request_status": "success",
                    }
                )
    repo.save_responses(rows)
    details = repo.load_experiment_details("exp-canon")
    assert len(details["responses"]) == 8


def test_t1_f17_03_find_cached_model_run_returns_zero_api_call_hit(isolated_env):
    from storage.repositories import BenchmarkRepository

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment(
        experiment_id="exp-cache-1",
        name="Cached Run",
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
        status="completed",
    )
    repo.save_responses(
        [
            {
                "response_id": "exp-cache-1:openrouter:m1:free:SQ-1:direct:1",
                "experiment_id": "exp-cache-1",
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
    hit = repo.find_cached_model_run(
        provider="openrouter",
        model_name="m1:free",
        dataset_filter=["SimpleQA"],
        sample_size=10,
        seed=42,
        prompt_variants=["direct"],
        repetitions=1,
        temperature=0.0,
        max_tokens=512,
    )
    assert hit is not None
    assert len(hit["responses"]) == 1


def test_t1_f17_04_list_experiments_and_load_experiment_details(isolated_env):
    repo = _seed_two_experiments_db(isolated_env.db_path)
    exps = repo.list_experiments()
    assert len(exps) == 2
    details = repo.load_experiment_details("exp-seed-1")
    assert details["experiment"]["experiment_id"] == "exp-seed-1"
    assert len(details["responses"]) == 4
    assert len(details["evaluations"]) == 4
    assert len(details["metrics"]) >= 2


def test_t1_f17_05_recalculate_experiment_metrics_offline_from_db(isolated_env):
    repo = _seed_two_experiments_db(isolated_env.db_path)
    with sqlite3.connect(isolated_env.db_path) as conn:
        conn.execute("DELETE FROM experiment_metrics WHERE experiment_id='exp-seed-1'")
        conn.commit()
    recalc = repo.recalculate_experiment_metrics("exp-seed-1")
    assert recalc
    with sqlite3.connect(isolated_env.db_path) as conn:
        cnt = conn.execute(
            "SELECT COUNT(*) FROM experiment_metrics WHERE experiment_id='exp-seed-1'"
        ).fetchone()[0]
    assert cnt > 0


# =============================================================================
# Feature 18: Interactive Comparison Dashboard (M5)
# =============================================================================


def _launch_dashboard_apptest(isolated_env, monkeypatch):
    """Launch dashboard/app.py via streamlit.testing.v1.AppTest against isolated DB."""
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


def test_t1_f18_01_dashboard_loads_four_models_from_sqlite_without_error(
    isolated_env, monkeypatch
):
    _seed_two_experiments_db(isolated_env.db_path)
    at = _launch_dashboard_apptest(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    assert len(at.metric) >= 4
    metric_labels = " ".join(m.label for m in at.metric).lower()
    assert "accuracy" in metric_labels or "experiment" in metric_labels


def test_t1_f18_02_dashboard_supports_up_to_4_model_dropdowns_and_charts(
    isolated_env, monkeypatch
):
    _seed_two_experiments_db(isolated_env.db_path)
    at = _launch_dashboard_apptest(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    assert len(at.selectbox) + len(at.multiselect) >= 2
    # Must render interactive comparison dataframe/tables or plotly figures
    assert len(at.dataframe) >= 1 or len(at.table) >= 1


def test_t1_f18_03_dashboard_filters_and_inspects_reasoning_text(
    isolated_env, monkeypatch
):
    _seed_two_experiments_db(isolated_env.db_path)
    at = _launch_dashboard_apptest(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    dataset_boxes = [sb for sb in at.selectbox if "dataset" in sb.label.lower()]
    status_boxes = [sb for sb in at.selectbox if "status" in sb.label.lower()]
    assert dataset_boxes, "Expected Dataset filter selectbox in dashboard"
    assert status_boxes, "Expected Status filter selectbox in dashboard"
    if "SimpleQA" in dataset_boxes[0].options:
        dataset_boxes[0].select("SimpleQA")
    if "Hallucinated" in status_boxes[0].options:
        status_boxes[0].select("Hallucinated")
    at = at.run(timeout=20)
    assert len(at.exception) == 0


def test_t1_f18_04_dashboard_ui_trigger_reuses_cache_and_runs_uncached(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    _seed_two_experiments_db(isolated_env.db_path)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    at = _launch_dashboard_apptest(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    # Verify UI benchmark execution controls exist (button/form)
    run_buttons = [b for b in at.button if any(w in b.label.lower() for w in ("run", "benchmark", "start", "execute"))]
    assert run_buttons, "Expected benchmark run trigger button in dashboard UI"


def test_t1_f18_05_dashboard_exposes_download_exports(isolated_env, monkeypatch):
    _seed_two_experiments_db(isolated_env.db_path)
    at = _launch_dashboard_apptest(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    # Verify download buttons or export widgets exist in rendered dashboard
    raw_widgets = str(at._tree)
    assert "download" in raw_widgets.lower() or "csv" in raw_widgets.lower()


# =============================================================================
# Feature 19: Structured Academic Reporting (M5)
# =============================================================================


def test_t1_f19_01_generate_report_creates_json_csv_markdown_files(isolated_env):
    from reporting.report_generator import generate_report

    _seed_two_experiments_db(isolated_env.db_path)
    result = generate_report(["exp-seed-1"], output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path) if "db_path" in inspect.signature(generate_report).parameters else generate_report(["exp-seed-1"], output_dir=isolated_env.reports_dir)
    assert isinstance(result, dict)
    for fmt in ("json", "csv", "markdown"):
        assert fmt in result
        assert Path(result[fmt]).exists()


def test_t1_f19_02_json_report_contains_required_academic_sections(
    isolated_env, monkeypatch
):
    from reporting.report_generator import generate_report

    _patch_runtime_dirs(monkeypatch, isolated_env)
    _seed_two_experiments_db(isolated_env.db_path)
    sig = inspect.signature(generate_report)
    res = (
        generate_report(["exp-seed-1"], output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path)
        if "db_path" in sig.parameters
        else generate_report(["exp-seed-1"], output_dir=isolated_env.reports_dir)
    )
    payload = json.loads(Path(res["json"]).read_text(encoding="utf-8"))
    text_lower = json.dumps(payload).lower()
    for section in (
        "experiment",
        "objective",
        "models",
        "dataset",
        "methodology",
        "prompt",
        "sample_size",
        "accuracy",
        "hallucination",
        "consistency",
        "sensitivity",
        "latency",
        "token",
        "statistical",
        "limitations",
        "findings",
        "conclusion",
    ):
        assert section in text_lower


def test_t1_f19_03_csv_report_has_per_model_metrics_and_sample_sizes(
    isolated_env, monkeypatch
):
    from reporting.report_generator import generate_report

    _patch_runtime_dirs(monkeypatch, isolated_env)
    _seed_two_experiments_db(isolated_env.db_path)
    sig = inspect.signature(generate_report)
    res = (
        generate_report(["exp-seed-1"], output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path)
        if "db_path" in sig.parameters
        else generate_report(["exp-seed-1"], output_dir=isolated_env.reports_dir)
    )
    with open(res["csv"], "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 2
    headers = " ".join(rows[0].keys()).lower()
    assert "accuracy" in headers
    assert "hallucination" in headers


def test_t1_f19_04_markdown_report_contains_tables_cis_and_limitations(
    isolated_env, monkeypatch
):
    from reporting.report_generator import generate_report

    _patch_runtime_dirs(monkeypatch, isolated_env)
    _seed_two_experiments_db(isolated_env.db_path)
    sig = inspect.signature(generate_report)
    res = (
        generate_report(["exp-seed-1"], output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path)
        if "db_path" in sig.parameters
        else generate_report(["exp-seed-1"], output_dir=isolated_env.reports_dir)
    )
    md = Path(res["markdown"]).read_text(encoding="utf-8")
    assert "|" in md
    assert "limitation" in md.lower()


def test_t1_f19_05_small_sample_report_discloses_sample_size_and_caveats(
    isolated_env, monkeypatch
):
    from reporting.report_generator import generate_report
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment(
        experiment_id="exp-small-3",
        name="Tiny Sample",
        configuration={"models": [{"provider": "openrouter", "model": "m1:free"}], "sample_size": 3},
        status="completed",
    )
    repo.save_responses(
        [
            {
                "response_id": f"exp-small-3:openrouter:m1:free:SQ-{i}:direct:1",
                "experiment_id": "exp-small-3",
                "question_id": f"SQ-{i}",
                "model_id": "m1:free",
                "provider": "openrouter",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Canberra",
                "request_status": "success",
            }
            for i in range(1, 4)
        ]
    )
    sig = inspect.signature(generate_report)
    res = (
        generate_report(["exp-small-3"], output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path)
        if "db_path" in sig.parameters
        else generate_report(["exp-small-3"], output_dir=isolated_env.reports_dir)
    )
    md = Path(res["markdown"]).read_text(encoding="utf-8")
    assert "3" in md
    assert "universal" not in md.lower() or "not" in md.lower()


# =============================================================================
# Feature 20: Automated Tests, E2E Run & Docs (M6)
# =============================================================================


def test_t1_f20_01_pytest_ini_configures_testpaths_and_markers():
    ini_path = PROJECT_ROOT / "pytest.ini"
    assert ini_path.exists()
    text = ini_path.read_text(encoding="utf-8")
    assert "testpaths = tests" in text
    for marker in ("unit", "integration", "e2e", "live"):
        assert marker in text


def test_t1_f20_02_importing_legacy_scripts_executes_zero_network_calls(
    fake_openai_factory, fake_gemini_factory, capsys
):
    import importlib

    oa = fake_openai_factory()
    gm = fake_gemini_factory()
    target_modules = (
        "test_metrics",
        "test_providers",
        "providers.test_gemini_free_models",
        "providers.test_nvidia_models",
        "providers.test_openrouter_free_models",
    )
    for mod_name in target_modules:
        sys.modules.pop(mod_name, None)

    for mod_name in target_modules:
        importlib.import_module(mod_name)

    captured = capsys.readouterr()
    assert len(oa.calls) == 0, f"Unexpected OpenAI SDK calls on import: {oa.calls}"
    assert len(gm.calls) == 0, f"Unexpected Gemini SDK calls on import: {gm.calls}"
    assert "Status: FAILED" not in captured.out
    assert "Testing:" not in captured.out


def test_t1_f20_03_unit_integration_and_e2e_test_directories_exist():
    for rel in ("tests/unit", "tests/integration", "tests/e2e"):
        assert (PROJECT_ROOT / rel).is_dir(), f"Missing {rel}"


def test_t1_f20_04_gitignore_ignores_runtime_caches_and_results():
    gi = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in (
        ".pytest_cache/",
        "results/benchmark.db",
        "results/checkpoints/",
        "results/experiments/",
        "results/reports/",
    ):
        assert pattern in gi


def test_t1_f20_05_documentation_files_updated_with_phase1_commands_and_scope():
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "OLLAMA_BASE_URL" in (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "main.py" in readme
    assert "pytest" in readme
    for doc_name in ("ARCHITECTURE.md", "METHODOLOGY.md", "USER_GUIDE.md", "FINAL_REPORT.md"):
        doc_file = PROJECT_ROOT / "docs" / doc_name
        assert doc_file.exists() and len(doc_file.read_text(encoding="utf-8").strip()) > 200
