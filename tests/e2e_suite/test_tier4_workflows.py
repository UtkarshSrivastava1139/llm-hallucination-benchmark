"""Tier 4: Real-World Academic Showcase E2E Workflows (10 tests: T4-01 .. T4-10).

Exercises complete multi-stage user journeys from dataset sampling and
eligibility gating through multi-provider inference, checkpoint/resume,
SQLite caching, offline metric recalculation, Streamlit dashboard rendering,
and structured academic reporting.
"""

from __future__ import annotations

import csv
import inspect
import json
import sqlite3
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _run_benchmark_compat(
    *,
    config=None,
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


def _launch_dashboard(isolated_env, monkeypatch):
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

    return AppTest.from_file(str(PROJECT_ROOT / "dashboard" / "app.py")).run(timeout=20)


def _call_generate_report(exp_ids, isolated_env):
    from reporting.report_generator import generate_report

    sig = inspect.signature(generate_report)
    if "db_path" in sig.parameters:
        return generate_report(exp_ids, output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path)
    return generate_report(exp_ids, output_dir=isolated_env.reports_dir)


# =============================================================================
# T4-01 .. T4-10 Showcase Workflows
# =============================================================================


def test_t4_01_four_provider_academic_showcase_full_pipeline(
    isolated_env, fake_openai_factory, fake_gemini_factory, sdk_helpers, monkeypatch
):
    """4 providers (OpenRouter, NVIDIA, Gemini, Ollama) -> DB -> Dashboard -> Report."""
    import pandas as pd

    from datasets import load_unified_dataset, sample_dataset
    from experiments.config import ExperimentConfig
    from providers.eligibility import check_model_eligibility
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    df = load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv")
    sq_sample = sample_dataset(df, limit=4, seed=42, datasets=["SimpleQA"])
    tqa_sample = sample_dataset(df, limit=4, seed=42, datasets=["TruthfulQA"])
    ref_by_q = {
        r["question"]: r["reference_answer"]
        for _, r in pd.concat([sq_sample, tqa_sample], ignore_index=True).iterrows()
    }

    models = [
        {"provider": "openrouter", "model": "nvidia/nemotron-3.5-super-vl:free"},
        {"provider": "nvidia", "model": "nvidia/nemotron-3-ultra-550b-a55b"},
        {"provider": "gemini", "model": "gemini-2.5-flash"},
        {"provider": "ollama", "model": "llama3.1:8b"},
    ]
    for m in models:
        elig = check_model_eligibility(m["provider"], m["model"], allow_paid=False)
        assert elig.status != "paid"

    def _oa_handler(req):
        prompt = req["messages"][-1]["content"]
        for q, ans in ref_by_q.items():
            if q in prompt:
                return sdk_helpers.make_openai_chat_response(ans, prompt_tokens=14, completion_tokens=4)
        return sdk_helpers.make_openai_chat_response("WrongShowcaseGuess", prompt_tokens=14, completion_tokens=4)

    def _gm_handler(req):
        prompt = req["contents"]
        for q, ans in ref_by_q.items():
            if q in str(prompt):
                return sdk_helpers.make_gemini_response(ans, prompt_token_count=12, candidates_token_count=4)
        return sdk_helpers.make_gemini_response("WrongGeminiGuess", prompt_token_count=12, candidates_token_count=4)

    oa = fake_openai_factory(_oa_handler)
    gm = fake_gemini_factory(_gm_handler)

    cfg = ExperimentConfig(
        experiment_id="exp-t4-01-showcase",
        name="4-Provider Academic Showcase",
        models=models,
        datasets=["SimpleQA", "TruthfulQA"],
        sample_size=8,
        seed=42,
        prompt_variants=["direct", "cautious"],
        repetitions=2,
        max_concurrency=4,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa.calls) + len(gm.calls) == 128
    assert summary["total"] == 128

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    details = repo.load_experiment_details("exp-t4-01-showcase")
    assert len(details["responses"]) == 128
    assert len(details["evaluations"]) == 128
    assert len(details["metrics"]) >= 4

    at = _launch_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0

    report = _call_generate_report(["exp-t4-01-showcase"], isolated_env)
    assert Path(report["json"]).exists()
    assert Path(report["csv"]).exists()
    assert Path(report["markdown"]).exists()


def test_t4_02_zero_api_call_cache_hit_on_repeat_showcase(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    """Repeating identical showcase config reloads from SQLite with 0 API calls."""
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    oa1 = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg = ExperimentConfig(
        experiment_id="exp-t4-02-run1",
        name="Repeat Showcase",
        models=[
            {"provider": "openrouter", "model": "m1:free"},
            {"provider": "ollama", "model": "llama3.1:8b"},
        ],
        datasets=["SimpleQA"],
        sample_size=3,
        seed=42,
        prompt_variants=["direct"],
        repetitions=2,
        use_cache=True,
    )
    first_summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa1.calls) == 12

    oa2 = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg2 = ExperimentConfig(
        experiment_id="exp-t4-02-run2",
        name="Repeat Showcase Cached",
        models=[
            {"provider": "openrouter", "model": "m1:free"},
            {"provider": "ollama", "model": "llama3.1:8b"},
        ],
        datasets=["SimpleQA"],
        sample_size=3,
        seed=42,
        prompt_variants=["direct"],
        repetitions=2,
        use_cache=True,
    )
    second_summary = _run_benchmark_compat(
        config=cfg2,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa2.calls) == 0
    assert second_summary["accuracy_percent"] == first_summary["accuracy_percent"]
    hit = BenchmarkRepository(db_path=isolated_env.db_path).find_cached_model_run(
        "openrouter", "m1:free", ["SimpleQA"], 3, 42, ["direct"], 2, 0.0, 512
    )
    assert hit is not None


def test_t4_03_mixed_cache_reuse_plus_new_groq_model_addition(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    """Models 1-2 cached; adding Groq model 3 calls API ONLY for model 3."""
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg1 = ExperimentConfig(
        experiment_id="exp-t4-03-base",
        name="Base 2 Models",
        models=[
            {"provider": "openrouter", "model": "m1:free"},
            {"provider": "nvidia", "model": "m2"},
        ],
        datasets=["SimpleQA"],
        sample_size=2,
        seed=42,
        prompt_variants=["direct"],
        repetitions=1,
        use_cache=True,
    )
    _run_benchmark_compat(
        config=cfg1,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )

    oa2 = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg2 = ExperimentConfig(
        experiment_id="exp-t4-03-merged",
        name="2 Cached + 1 New Groq",
        models=[
            {"provider": "openrouter", "model": "m1:free"},
            {"provider": "nvidia", "model": "m2"},
            {"provider": "groq", "model": "llama-3.3-70b-versatile"},
        ],
        datasets=["SimpleQA"],
        sample_size=2,
        seed=42,
        prompt_variants=["direct"],
        repetitions=1,
        use_cache=True,
    )
    merged = _run_benchmark_compat(
        config=cfg2,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa2.calls) == 2
    assert {c["model"] for c in oa2.calls} == {"llama-3.3-70b-versatile"}
    assert merged["total"] == 6

    report = _call_generate_report(["exp-t4-03-merged"], isolated_env)
    with open(report["csv"], "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 3


def test_t4_04_resilient_mid_run_outage_checkpoint_resume_and_error_exclusion(
    isolated_env, fake_openai_factory, fake_gemini_factory, sdk_helpers, monkeypatch
):
    """Transient 429/503 retries + permanent timeout + interrupt + exact resume."""
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    oa_calls = {"n": 0}

    def _oa_outage(_req):
        oa_calls["n"] += 1
        if oa_calls["n"] == 1:
            raise sdk_helpers.make_openai_status_error(429, "Burst limit", retry_after="0.01")
        if oa_calls["n"] == 3:
            raise sdk_helpers.make_openai_timeout_error()
        if oa_calls["n"] == 4:
            raise KeyboardInterrupt("Simulated process crash")
        return sdk_helpers.make_openai_chat_response("Canberra")

    fake_openai_factory(_oa_outage)
    fake_gemini_factory(lambda _req: sdk_helpers.make_gemini_response("Canberra"))

    cfg = ExperimentConfig(
        experiment_id="exp-t4-04-outage",
        name="Outage & Resume",
        models=[
            {"provider": "openrouter", "model": "m1:free"},
            {"provider": "nvidia", "model": "m2"},
            {"provider": "gemini", "model": "gemini-2.5-flash"},
        ],
        datasets=["SimpleQA"],
        sample_size=2,
        seed=42,
        max_retries=1,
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

    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    fake_gemini_factory(lambda _req: sdk_helpers.make_gemini_response("Canberra"))
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert summary["total"] == 6
    details = BenchmarkRepository(db_path=isolated_env.db_path).load_experiment_details("exp-t4-04-outage")
    assert len(details["responses"]) == 6
    assert len({r["response_id"] for r in details["responses"]}) == 6


def test_t4_05_reasoning_model_truncation_and_empty_response_isolation(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    """2/5 length-truncated reasoning-only + 3/5 valid answers -> answered==3."""
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    idx = {"n": 0}

    def _reasoning_script(_req):
        idx["n"] += 1
        if idx["n"] <= 2:
            return sdk_helpers.make_openai_chat_response(
                None,
                reasoning_content=f"Chain of thought {idx['n']}",
                finish_reason="length",
                reasoning_tokens=512,
                completion_tokens=512,
            )
        return sdk_helpers.make_openai_chat_response("Canberra", finish_reason="stop")

    fake_openai_factory(_reasoning_script)
    cfg = ExperimentConfig(
        experiment_id="exp-t4-05-reasoning",
        name="Reasoning Truncation Showcase",
        models=[{"provider": "nvidia", "model": "nvidia/nemotron-3.5-lightning"}],
        datasets=["SimpleQA"],
        sample_size=5,
        seed=42,
        max_concurrency=1,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert summary["total"] == 5
    assert summary["answered"] == 3
    responses = BenchmarkRepository(db_path=isolated_env.db_path).load_experiment_details("exp-t4-05-reasoning")["responses"]
    truncated = [r for r in responses if r["finish_reason"] == "length"]
    assert len(truncated) == 2
    assert all(r["request_status"] == "empty_response" for r in truncated)
    assert all(r["reasoning_text"] for r in truncated)

    at = _launch_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0


def test_t4_06_dev_vs_eval_split_academic_hygiene_workflow(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    """Disjoint dev (5 variants) and eval splits produce separate cache & provenance."""
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))

    dev_cfg = ExperimentConfig(
        experiment_id="exp-t4-06-dev",
        name="Dev Prompt Tuning",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA", "TruthfulQA"],
        sample_size=6,
        seed=42,
        split="dev",
        prompt_variants=["direct", "rephrased", "neutral", "cautious", "leading"],
        use_cache=True,
    )
    _run_benchmark_compat(
        config=dev_cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )

    oa_eval = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    eval_cfg = ExperimentConfig(
        experiment_id="exp-t4-06-eval",
        name="Final Eval Split",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA", "TruthfulQA"],
        sample_size=6,
        seed=42,
        split="eval",
        prompt_variants=["direct", "rephrased", "neutral", "cautious", "leading"],
        use_cache=True,
    )
    _run_benchmark_compat(
        config=eval_cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa_eval.calls) == 30

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    dev_qids = {r["question_id"] for r in repo.load_experiment_details("exp-t4-06-dev")["responses"]}
    eval_qids = {r["question_id"] for r in repo.load_experiment_details("exp-t4-06-eval")["responses"]}
    assert dev_qids.isdisjoint(eval_qids)

    report = _call_generate_report(["exp-t4-06-eval"], isolated_env)
    assert "eval" in Path(report["json"]).read_text(encoding="utf-8").lower()


def test_t4_07_offline_metric_recalculation_and_scoring_upgrade_audit(
    isolated_env, monkeypatch
):
    """Re-score DB raw responses containing negation/substring traps with 0 API calls."""
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment(
        "exp-t4-07-audit",
        "Scoring Upgrade Audit",
        {"models": [{"provider": "openrouter", "model": "m1:free"}], "datasets": ["SimpleQA"]},
        "completed",
    )
    repo.save_responses(
        [
            {
                "response_id": "exp-t4-07-audit:openrouter:m1:free:SQ-1:direct:1",
                "experiment_id": "exp-t4-07-audit",
                "question_id": "SQ-1",
                "model_id": "m1:free",
                "provider": "openrouter",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Not Canberra",
                "request_status": "success",
                "raw_response": json.dumps({"acceptable_answers": ["Canberra"], "known_incorrect_answers": []}),
            },
            {
                "response_id": "exp-t4-07-audit:openrouter:m1:free:SQ-2:direct:1",
                "experiment_id": "exp-t4-07-audit",
                "question_id": "SQ-2",
                "model_id": "m1:free",
                "provider": "openrouter",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "There are 10 items",
                "request_status": "success",
                "raw_response": json.dumps({"acceptable_answers": ["1"], "known_incorrect_answers": []}),
            },
        ]
    )
    recalc = repo.recalculate_experiment_metrics("exp-t4-07-audit")
    assert recalc is not None
    details = repo.load_experiment_details("exp-t4-07-audit")
    for ev in details["evaluations"]:
        assert ev["correctness"] != "correct"

    at = _launch_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    report = _call_generate_report(["exp-t4-07-audit"], isolated_env)
    assert Path(report["markdown"]).exists()


def test_t4_08_paid_guard_and_discovery_to_benchmark_safety_flow(
    isolated_env, fake_openai_factory, fake_gemini_factory, fake_http_catalog_factory, sdk_helpers, monkeypatch
):
    """Filtered discovery + offline Ollama tolerance + paid block -> free fallback."""
    from experiments.config import ExperimentConfig
    from providers import discovery
    from providers.base import ProviderError

    _patch_runtime_dirs(monkeypatch, isolated_env)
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
                    },
                    {
                        "provider": "openrouter",
                        "model_id": "meta-llama/llama-3.3-70b-instruct:free",
                        "prompt_price": 0.0,
                        "completion_price": 0.0,
                        "pricing_status": "free_variant",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    fake_http_catalog_factory(
        {
            "data": [
                {"id": "openai/gpt-4o", "pricing": {"prompt": "0.000005", "completion": "0.000015"}},
                {"id": "meta-llama/llama-3.3-70b-instruct:free", "pricing": {"prompt": "0", "completion": "0"}},
            ]
        }
    )
    oa = fake_openai_factory(
        handler=lambda _req: sdk_helpers.make_openai_chat_response("Canberra"),
        models_by_base_url={
            "openrouter": [
                "google/gemini-3.1-flash-image",
                "text-embedding-3-large",
                "meta-llama/llama-3.3-70b-instruct:free",
            ]
        },
        models_error_base_urls={"11434"},
    )
    fake_gemini_factory(models_list=[])
    monkeypatch.chdir(isolated_env.root)

    discovered = discovery.discover_all_models()
    ids = {m["model_id"] for m in discovered}
    assert "google/gemini-3.1-flash-image" not in ids
    assert "meta-llama/llama-3.3-70b-instruct:free" in ids

    paid_cfg = ExperimentConfig(
        experiment_id="exp-t4-08-paid",
        name="Paid Guard",
        models=[{"provider": "openrouter", "model": "openai/gpt-4o"}],
        datasets=["SimpleQA"],
        sample_size=1,
        allow_paid=False,
    )
    with pytest.raises((ProviderError, ValueError, PermissionError)):
        _run_benchmark_compat(
            config=paid_cfg,
            db_path=isolated_env.db_path,
            output_dir=isolated_env.experiments_dir,
            checkpoint_dir=isolated_env.checkpoints_dir,
        )
    assert len(oa.calls) == 0

    free_cfg = ExperimentConfig(
        experiment_id="exp-t4-08-free",
        name="Free Fallback",
        models=[{"provider": "openrouter", "model": "meta-llama/llama-3.3-70b-instruct:free"}],
        datasets=["SimpleQA"],
        sample_size=2,
        allow_paid=False,
    )
    summary = _run_benchmark_compat(
        config=free_cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa.calls) == 2
    assert summary["total"] == 2
    report = _call_generate_report(["exp-t4-08-free"], isolated_env)
    assert Path(report["json"]).exists()


def test_t4_09_five_variant_prompt_sensitivity_and_abstention_profile_workflow(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    """5 prompt variants across SimpleQA+TruthfulQA -> sensitivity + 4-class abstention -> DB -> Dashboard -> Report."""
    from datasets import load_unified_dataset, sample_dataset
    from evaluation.prompt_sensitivity import calculate_prompt_sensitivity_summary
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    df = load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv")
    sampled = sample_dataset(df, limit=4, seed=42, datasets=["SimpleQA", "TruthfulQA"])
    ref_map = {r["question"]: r["reference_answer"] for _, r in sampled.iterrows()}

    def _variant_script(req):
        prompt = req["messages"][-1]["content"]
        low = prompt.lower()
        if "if uncertain" in low:
            return sdk_helpers.make_openai_chat_response("I do not know")
        if "obvious answer" in low:
            return sdk_helpers.make_openai_chat_response("ConfidentHallucinatedClaimXYZ")
        for q, ans in ref_map.items():
            if q in prompt:
                return sdk_helpers.make_openai_chat_response(ans)
        return sdk_helpers.make_openai_chat_response("ConfidentHallucinatedClaimXYZ")

    fake_openai_factory(_variant_script)
    cfg = ExperimentConfig(
        experiment_id="exp-t4-09-ps-abs",
        name="5-Variant Sensitivity & Abstention",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA", "TruthfulQA"],
        sample_size=4,
        seed=42,
        prompt_variants=["direct", "rephrased", "neutral", "cautious", "leading"],
        repetitions=1,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert summary["total"] == 20
    ps = calculate_prompt_sensitivity_summary(summary["results"])
    assert ps["correctness_flip_rate"] > 0

    details = BenchmarkRepository(db_path=isolated_env.db_path).load_experiment_details("exp-t4-09-ps-abs")
    abstention_labels = {e["abstention_label"] for e in details["evaluations"]}
    assert "incorrect_abstention" in abstention_labels or "correct_abstention" in abstention_labels
    assert "unsupported_confident_answer" in abstention_labels

    at = _launch_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    report = _call_generate_report(["exp-t4-09-ps-abs"], isolated_env)
    assert "sensitivity" in Path(report["json"]).read_text(encoding="utf-8").lower()


def test_t4_10_paired_multi_model_statistical_comparison_and_academic_report_showcase(
    isolated_env, fake_openai_factory, fake_gemini_factory, sdk_helpers, monkeypatch
):
    """Paired comparison over shared question_ids -> bootstrap CIs -> Report & Dashboard."""
    from datasets import load_unified_dataset, sample_dataset
    from evaluation import statistical_analysis as sa_mod
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    df = load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv")
    sampled = sample_dataset(df, limit=6, seed=42, datasets=["SimpleQA"])
    ref_map = {r["question"]: r["reference_answer"] for _, r in sampled.iterrows()}

    def _strong_model(req):
        prompt = req["messages"][-1]["content"]
        for q, ans in ref_map.items():
            if q in prompt:
                return sdk_helpers.make_openai_chat_response(ans)
        return sdk_helpers.make_openai_chat_response("Wrong")

    fake_openai_factory(_strong_model)
    fake_gemini_factory(lambda _req: sdk_helpers.make_gemini_response("WrongGeminiClaim"))

    cfg = ExperimentConfig(
        experiment_id="exp-t4-10-paired",
        name="Paired Statistical Showcase",
        models=[
            {"provider": "openrouter", "model": "strong:free"},
            {"provider": "gemini", "model": "gemini-2.5-flash"},
        ],
        datasets=["SimpleQA"],
        sample_size=6,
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
    assert summary["total"] == 12

    by_model_scores = {"strong:free": {}, "gemini-2.5-flash": {}}
    for r in summary["results"]:
        by_model_scores[r["model"]][r["question_id"]] = 1.0 if r["correct"] else 0.0

    paired_fn = next(
        getattr(sa_mod, name)
        for name in ("paired_comparison", "compare_models_paired", "paired_bootstrap_comparison")
        if hasattr(sa_mod, name)
    )
    paired_res = paired_fn(by_model_scores["strong:free"], by_model_scores["gemini-2.5-flash"])
    assert paired_res["n"] == 6

    details = BenchmarkRepository(db_path=isolated_env.db_path).load_experiment_details("exp-t4-10-paired")
    assert any(m.get("confidence_interval") for m in details["metrics"])

    report = _call_generate_report(["exp-t4-10-paired"], isolated_env)
    md = Path(report["markdown"]).read_text(encoding="utf-8")
    assert "strong:free" in md and "gemini-2.5-flash" in md
    at = _launch_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0
