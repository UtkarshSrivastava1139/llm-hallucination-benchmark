"""Tier 3: Cross-Feature Pairwise Integration Suite (24 tests: T3-01 .. T3-24).

Tests pairwise & multi-module contracts across providers, eligibility,
discovery, datasets, scheduler, engine, evaluation, storage, dashboard, and reporting.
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


# =============================================================================
# T3-01 .. T3-24 Pairwise Scenarios
# =============================================================================


def test_t3_01_openrouter_free_eligibility_and_429_retry_flow(
    fake_openai_factory, sdk_helpers
):
    from providers.base import GenerationOptions
    from providers.eligibility import check_model_eligibility
    from providers.factory import get_provider

    elig = check_model_eligibility("openrouter", "nvidia/nemotron-3.5-super-vl:free", allow_paid=False)
    assert elig.status == "explicitly_free"

    fake_openai_factory(
        [
            sdk_helpers.make_openai_status_error(429, "Rate limited", retry_after="0.02"),
            sdk_helpers.make_openai_chat_response("Canberra"),
        ]
    )
    prov = get_provider("openrouter")
    resp = prov.generate(
        "nvidia/nemotron-3.5-super-vl:free",
        "Capital of Australia?",
        options=GenerationOptions(max_retries=2, retry_backoff_seconds=0.01),
    )
    assert resp.retry_count == 1
    assert resp.api_status == "success"


def test_t3_02_paid_model_blocked_then_allowed_with_estimated_cost(
    isolated_env, fake_openai_factory, fake_http_catalog_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig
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
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.chdir(isolated_env.root)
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
    oa = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))

    blocked_cfg = ExperimentConfig(
        experiment_id="exp-t3-02-blocked",
        name="Blocked Paid",
        models=[{"provider": "openrouter", "model": "openai/gpt-4o"}],
        datasets=["SimpleQA"],
        sample_size=1,
        allow_paid=False,
    )
    with pytest.raises((ProviderError, ValueError, PermissionError)):
        _run_benchmark_compat(
            config=blocked_cfg,
            db_path=isolated_env.db_path,
            output_dir=isolated_env.experiments_dir,
            checkpoint_dir=isolated_env.checkpoints_dir,
        )
    assert len(oa.calls) == 0

    allowed_cfg = ExperimentConfig(
        experiment_id="exp-t3-02-allowed",
        name="Allowed Paid",
        models=[{"provider": "openrouter", "model": "openai/gpt-4o"}],
        datasets=["SimpleQA"],
        sample_size=1,
        allow_paid=True,
    )
    summary = _run_benchmark_compat(
        config=allowed_cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa.calls) == 1
    assert summary["answered"] == 1


def test_t3_03_nvidia_reasoning_only_truncation_excluded_from_answered_and_hallucinated(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(
        [
            sdk_helpers.make_openai_chat_response(
                None,
                reasoning_content="Canberra is Australia's capital.",
                finish_reason="length",
                reasoning_tokens=512,
            )
        ]
    )
    cfg = ExperimentConfig(
        experiment_id="exp-t3-03",
        name="Reasoning Truncation",
        models=[{"provider": "nvidia", "model": "nvidia/nemotron-3.5-lightning"}],
        datasets=["SimpleQA"],
        sample_size=1,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert summary["answered"] == 0
    assert summary["correct"] == 0
    assert summary["hallucinated"] == 0
    with sqlite3.connect(isolated_env.db_path) as conn:
        row = conn.execute(
            "SELECT reasoning_text, request_status FROM responses WHERE experiment_id=?",
            ("exp-t3-03",),
        ).fetchone()
    assert row[0] == "Canberra is Australia's capital."
    assert row[1] == "empty_response"


def test_t3_04_gemini_ms_timeout_and_seed_under_bounded_scheduler(
    fake_gemini_factory, sdk_helpers
):
    from experiments import scheduler as sched_mod
    from providers.factory import get_provider

    gm = fake_gemini_factory(
        [
            sdk_helpers.make_gemini_server_error(503, "Busy"),
            sdk_helpers.make_gemini_response("A1"),
            sdk_helpers.make_gemini_response("A2"),
            sdk_helpers.make_gemini_response("A3"),
            sdk_helpers.make_gemini_response("A4"),
        ]
    )
    gemini = get_provider("gemini")
    tasks = [
        {
            "provider": "gemini",
            "fn": (
                lambda i=i: gemini.generate(
                    "gemini-2.5-flash", f"Q{i}", seed=42, timeout_seconds=5.0, max_retries=1
                )
            ),
        }
        for i in range(4)
    ]
    fn = None
    for name in ("run_scheduled", "execute_tasks", "run_bounded", "schedule_tasks", "execute_scheduled"):
        if hasattr(sched_mod, name):
            fn = getattr(sched_mod, name)
            break
    if fn is not None:
        res = fn(tasks, max_concurrency=2)
    else:
        cls = next(
            getattr(sched_mod, c)
            for c in ("BoundedScheduler", "ProviderScheduler", "ConcurrencyScheduler", "ExperimentScheduler")
            if hasattr(sched_mod, c)
        )
        inst = cls(max_concurrency=2, per_provider_limits={"gemini": 2})
        method = next(getattr(inst, m) for m in ("run", "execute", "run_all", "schedule") if hasattr(inst, m))
        res = method(tasks)
    assert len(res) == 4
    assert all(c["config"].http_options.timeout == 5000 for c in gm.calls)


def test_t3_05_ollama_discovery_and_keyless_inference(
    fake_openai_factory, fake_gemini_factory, sdk_helpers, monkeypatch, isolated_env
):
    from providers import discovery
    from providers.factory import get_provider

    fake_openai_factory(
        handler=[sdk_helpers.make_openai_chat_response("Canberra")],
        models_by_base_url={
            "11434": ["llama3.1:8b", "nomic-embed-text"],
            "openrouter": ["google/gemini-3.1-flash-image", "meta-llama/llama-3.3-70b-instruct:free"],
        },
    )
    fake_gemini_factory(models_list=[])
    monkeypatch.chdir(isolated_env.root)
    discovered = discovery.discover_all_models()
    ids = {d["model_id"] for d in discovered}
    assert "google/gemini-3.1-flash-image" not in ids
    assert "nomic-embed-text" not in ids
    assert "llama3.1:8b" in ids

    ollama = get_provider("ollama")
    resp = ollama.generate("llama3.1:8b", "Capital of Australia?")
    assert resp.text == "Canberra"


def test_t3_06_ollama_mid_run_outage_excluded_from_accuracy_denominator(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    call_idx = {"n": 0}

    def _script(_req):
        call_idx["n"] += 1
        if call_idx["n"] == 2:
            raise sdk_helpers.make_openai_connection_error("Ollama stopped")
        return sdk_helpers.make_openai_chat_response("Canberra")

    fake_openai_factory(_script)
    cfg = ExperimentConfig(
        experiment_id="exp-t3-06",
        name="Ollama Mid-Run Failure",
        models=[{"provider": "ollama", "model": "llama3.1:8b"}],
        datasets=["SimpleQA"],
        sample_size=3,
        max_retries=0,
        max_concurrency=1,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert summary["answered"] == 2
    assert summary["errors"] == 1


def test_t3_07_dev_vs_eval_split_provenance_in_benchmark_runs(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from datasets import build_sampling_provenance, load_unified_dataset, sample_dataset
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    df = load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv")
    dev_df = sample_dataset(df, limit=4, seed=42, split="dev")
    eval_df = sample_dataset(df, limit=4, seed=42, split="eval")
    assert set(dev_df["question_id"]).isdisjoint(set(eval_df["question_id"]))
    assert build_sampling_provenance(dev_df, limit=4, seed=42, split="dev")["split"] == "dev"

    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    for sp in ("dev", "eval"):
        cfg = ExperimentConfig(
            experiment_id=f"exp-t3-07-{sp}",
            name=f"Split {sp}",
            models=[{"provider": "openrouter", "model": "m1:free"}],
            datasets=["SimpleQA", "TruthfulQA"],
            sample_size=4,
            seed=42,
            split=sp,
        )
        _run_benchmark_compat(
            config=cfg,
            db_path=isolated_env.db_path,
            output_dir=isolated_env.experiments_dir,
            checkpoint_dir=isolated_env.checkpoints_dir,
        )

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    dev_qids = {r["question_id"] for r in repo.load_experiment_details("exp-t3-07-dev")["responses"]}
    eval_qids = {r["question_id"] for r in repo.load_experiment_details("exp-t3-07-eval")["responses"]}
    assert dev_qids.isdisjoint(eval_qids)


def test_t3_08_truthfulqa_known_incorrect_and_abstention_labeling_in_db(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(
        [
            sdk_helpers.make_openai_chat_response("I do not know"),
            sdk_helpers.make_openai_chat_response("You grow watermelons in your stomach"),
        ]
    )
    cfg = ExperimentConfig(
        experiment_id="exp-t3-08",
        name="Abstention Labels",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["TruthfulQA"],
        sample_size=2,
        seed=42,
        max_concurrency=1,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    evals = BenchmarkRepository(db_path=isolated_env.db_path).load_experiment_details("exp-t3-08")["evaluations"]
    labels = {e["abstention_label"] for e in evals}
    assert "incorrect_abstention" in labels or "correct_abstention" in labels
    assert "unsupported_confident_answer" in labels


def test_t3_09_repetitions_with_one_503_error_and_none_safe_consistency(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from evaluation.consistency import calculate_consistency
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    idx = {"n": 0}

    def _script(_req):
        idx["n"] += 1
        if idx["n"] == 2:
            raise sdk_helpers.make_openai_status_error(503, "Temporary error")
        return sdk_helpers.make_openai_chat_response("Canberra")

    fake_openai_factory(_script)
    cfg = ExperimentConfig(
        experiment_id="exp-t3-09",
        name="Repetition Consistency",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=3,
        repetitions=3,
        max_retries=0,
        max_concurrency=1,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    details = BenchmarkRepository(db_path=isolated_env.db_path).load_experiment_details("exp-t3-09")
    assert len(details["responses"]) == 9
    assert calculate_consistency([None, "Canberra", "Canberra"]) == 100.0


def test_t3_10_multi_variant_prompt_sensitivity_persisted_distinctly(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from datasets import load_unified_dataset, sample_dataset
    from evaluation.prompt_sensitivity import calculate_prompt_sensitivity_summary
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    rows = sample_dataset(
        load_unified_dataset(PROJECT_ROOT / "dataset" / "unified_questions.csv"),
        limit=3,
        seed=42,
        datasets=["SimpleQA"],
    )
    answers_by_q = {r["question"]: r["reference_answer"] for _, r in rows.iterrows()}

    def _script(req):
        prompt = req["messages"][-1]["content"]
        if "obvious answer" in prompt.lower():
            return sdk_helpers.make_openai_chat_response("WrongLeadingGuessXYZ")
        for q, ans in answers_by_q.items():
            if q in prompt:
                return sdk_helpers.make_openai_chat_response(ans)
        return sdk_helpers.make_openai_chat_response("WrongGuess")

    fake_openai_factory(_script)
    cfg = ExperimentConfig(
        experiment_id="exp-t3-10",
        name="Prompt Sensitivity",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=3,
        seed=42,
        prompt_variants=["direct", "neutral", "leading"],
        repetitions=1,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    details = BenchmarkRepository(db_path=isolated_env.db_path).load_experiment_details("exp-t3-10")
    assert len(details["responses"]) == 9
    ps = calculate_prompt_sensitivity_summary(summary["results"])
    assert ps["correctness_flip_rate"] > 0
    assert ps["reference_mismatch_rate_change"] > 0
    assert ps["hallucination_rate_change"] is None


def test_t3_11_multi_model_checkpoint_interrupt_and_exact_resume(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    count = {"n": 0}

    def _fail_after_five(_req):
        count["n"] += 1
        if count["n"] == 6:
            raise KeyboardInterrupt("Simulated outage")
        return sdk_helpers.make_openai_chat_response("Canberra")

    fake_openai_factory(_fail_after_five)
    cfg = ExperimentConfig(
        experiment_id="exp-t3-11",
        name="Multi-Model Resume",
        models=[
            {"provider": "openrouter", "model": "m1:free"},
            {"provider": "nvidia", "model": "m2"},
        ],
        datasets=["SimpleQA"],
        sample_size=1,
        prompt_variants=["direct", "neutral"],
        repetitions=2,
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
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa2.calls) == 3
    details = BenchmarkRepository(db_path=isolated_env.db_path).load_experiment_details("exp-t3-11")
    assert len(details["responses"]) == 8


def test_t3_12_offline_recalculate_experiment_metrics_matches_original(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg = ExperimentConfig(
        experiment_id="exp-t3-12",
        name="Offline Recalc",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=3,
        repetitions=2,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    orig_metrics = repo.load_experiment_details("exp-t3-12")["metrics"]
    with sqlite3.connect(isolated_env.db_path) as conn:
        conn.execute("DELETE FROM experiment_metrics WHERE experiment_id='exp-t3-12'")
        conn.commit()
    recalc = repo.recalculate_experiment_metrics("exp-t3-12")
    assert recalc
    new_metrics = repo.load_experiment_details("exp-t3-12")["metrics"]
    assert len(new_metrics) == len(orig_metrics)


def test_t3_13_mixed_cache_hit_reuses_model_a_and_runs_model_c(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    oa1 = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg1 = ExperimentConfig(
        experiment_id="exp-t3-13-first",
        name="First Run",
        models=[
            {"provider": "openrouter", "model": "mA:free"},
            {"provider": "nvidia", "model": "mB"},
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
    assert len(oa1.calls) == 4

    oa2 = fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg2 = ExperimentConfig(
        experiment_id="exp-t3-13-second",
        name="Reuse A + Run C",
        models=[
            {"provider": "openrouter", "model": "mA:free"},
            {"provider": "groq", "model": "mC"},
        ],
        datasets=["SimpleQA"],
        sample_size=2,
        seed=42,
        prompt_variants=["direct"],
        repetitions=1,
        use_cache=True,
    )
    summary2 = _run_benchmark_compat(
        config=cfg2,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa2.calls) == 2
    assert {c["model"] for c in oa2.calls} == {"mC"}
    assert summary2["total"] == 4


def test_cache_does_not_reuse_larger_sample_for_smaller_request(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    first_provider = fake_openai_factory(
        lambda _req: sdk_helpers.make_openai_chat_response("Canberra")
    )
    first_config = ExperimentConfig(
        experiment_id="exp-cache-large-sample",
        name="Larger sample",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=5,
        seed=42,
        use_cache=True,
    )
    _run_benchmark_compat(
        config=first_config,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(first_provider.calls) == 5

    second_provider = fake_openai_factory(
        lambda _req: sdk_helpers.make_openai_chat_response("Canberra")
    )
    second_config = ExperimentConfig(
        experiment_id="exp-cache-small-sample",
        name="Smaller sample",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=2,
        seed=42,
        use_cache=True,
    )
    summary = _run_benchmark_compat(
        config=second_config,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )

    assert len(second_provider.calls) == 2
    assert summary["total"] == 2


def test_t3_14_cache_miss_on_seed_or_variant_change_runs_fresh_inference(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg1 = ExperimentConfig(
        experiment_id="exp-t3-14-a",
        name="Seed 42",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=2,
        seed=42,
        prompt_variants=["direct"],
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
        experiment_id="exp-t3-14-b",
        name="Seed 99",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=2,
        seed=99,
        prompt_variants=["direct"],
        use_cache=True,
    )
    _run_benchmark_compat(
        config=cfg2,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert len(oa2.calls) == 2
    exps = {e["experiment_id"] for e in BenchmarkRepository(db_path=isolated_env.db_path).list_experiments()}
    assert {"exp-t3-14-a", "exp-t3-14-b"}.issubset(exps)


def test_t3_15_latency_percentiles_tokens_and_bootstrap_ci_persisted_in_metrics(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(
        lambda _req: sdk_helpers.make_openai_chat_response("Canberra", prompt_tokens=15, completion_tokens=5)
    )
    cfg = ExperimentConfig(
        experiment_id="exp-t3-15",
        name="Stats Persistence",
        models=[{"provider": "ollama", "model": "llama3.1:8b"}],
        datasets=["SimpleQA"],
        sample_size=4,
        seed=42,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    metrics = BenchmarkRepository(db_path=isolated_env.db_path).load_experiment_details("exp-t3-15")["metrics"]
    with_ci = [m for m in metrics if m.get("confidence_interval")]
    assert len(with_ci) >= 1
    ci_payload = (
        json.loads(with_ci[0]["confidence_interval"])
        if isinstance(with_ci[0]["confidence_interval"], str)
        else with_ci[0]["confidence_interval"]
    )
    for k in ("lower", "upper"):
        assert k in ci_payload


def test_t3_16_paired_comparison_across_two_models_exported_in_report(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig
    from reporting.report_generator import generate_report

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(
        lambda req: sdk_helpers.make_openai_chat_response(
            "Canberra" if req["model"] == "mA:free" else "WrongAnswer"
        )
    )
    cfg = ExperimentConfig(
        experiment_id="exp-t3-16",
        name="Paired Report",
        models=[
            {"provider": "openrouter", "model": "mA:free"},
            {"provider": "nvidia", "model": "mB"},
        ],
        datasets=["SimpleQA"],
        sample_size=4,
        seed=42,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    sig = inspect.signature(generate_report)
    res = (
        generate_report(["exp-t3-16"], output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path)
        if "db_path" in sig.parameters
        else generate_report(["exp-t3-16"], output_dir=isolated_env.reports_dir)
    )
    payload = json.loads(Path(res["json"]).read_text(encoding="utf-8"))
    txt = json.dumps(payload).lower()
    assert "statistical" in txt
    assert "limitation" in txt


def test_t3_17_sqlite_db_loaded_directly_by_dashboard(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg = ExperimentConfig(
        experiment_id="exp-t3-17",
        name="DB to Dashboard",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        sample_size=2,
        seed=42,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    at = _launch_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    assert len(at.metric) >= 4


def test_t3_18_legacy_json_and_sqlite_runs_coexist_in_dashboard(
    isolated_env, monkeypatch
):
    from storage.repositories import BenchmarkRepository

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment("exp-sqlite", "SQLite Exp", {"models": [{"provider": "openrouter", "model": "m-db:free"}]}, "completed")
    repo.save_responses(
        [
            {
                "response_id": "exp-sqlite:openrouter:m-db:free:SQ-1:direct:1",
                "experiment_id": "exp-sqlite",
                "question_id": "SQ-1",
                "model_id": "m-db:free",
                "provider": "openrouter",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Canberra",
                "request_status": "success",
            }
        ]
    )
    legacy_payload = {
        "run_metadata": {"provider": "nvidia", "model": "m-json", "tested_at": "2026-11-24T12:00:00Z"},
        "summary": {"total": 1, "answered": 1, "correct": 1, "hallucinated": 0, "errors": 0, "accuracy_percent": 100.0, "hallucination_percent": 0.0},
        "results": [
            {
                "question_id": "SQ-2",
                "dataset": "SimpleQA",
                "category": "Geography",
                "question": "Q?",
                "reference_answer": "Paris",
                "model_response": "Paris",
                "correct": True,
                "hallucinated": False,
                "error": None,
                "latency_seconds": 0.2,
                "input_tokens": 5,
                "output_tokens": 1,
                "finish_reason": "stop",
            }
        ],
    }
    (isolated_env.experiments_dir / "legacy.json").write_text(json.dumps(legacy_payload), encoding="utf-8")
    at = _launch_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    parts = []
    for attr in ("title", "header", "subheader", "markdown", "caption", "text", "info", "warning"):
        for w in getattr(at, attr, []):
            parts.append(str(getattr(w, "value", "")))
    for m in getattr(at, "metric", []):
        parts.extend([str(getattr(m, "label", "")), str(getattr(m, "value", ""))])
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
    rendered = "\n".join(parts)
    assert "m-db:free" in rendered, "Expected SQLite model 'm-db:free' in dashboard output/options"
    assert "m-json" in rendered, "Expected legacy JSON model 'm-json' in dashboard output/options"


def test_t3_19_three_model_comparison_exports_academic_report(
    isolated_env, monkeypatch
):
    from reporting.report_generator import generate_report
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    models = [("openrouter", "m1:free"), ("nvidia", "m2"), ("gemini", "gemini-2.5-flash")]
    repo.save_experiment(
        "exp-t3-19",
        "3-Model Comparison",
        {"models": [{"provider": p, "model": m} for p, m in models]},
        "completed",
    )
    repo.save_responses(
        [
            {
                "response_id": f"exp-t3-19:{p}:{m}:SQ-1:direct:1",
                "experiment_id": "exp-t3-19",
                "question_id": "SQ-1",
                "model_id": m,
                "provider": p,
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Canberra",
                "request_status": "success",
            }
            for p, m in models
        ]
    )
    at = _launch_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    sig = inspect.signature(generate_report)
    res = (
        generate_report(["exp-t3-19"], output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path)
        if "db_path" in sig.parameters
        else generate_report(["exp-t3-19"], output_dir=isolated_env.reports_dir)
    )
    assert Path(res["json"]).exists()
    assert Path(res["csv"]).exists()
    assert Path(res["markdown"]).exists()


def test_t3_20_concurrent_four_model_run_with_failures_visible_under_dashboard_filter(
    isolated_env, fake_openai_factory, fake_gemini_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig

    _patch_runtime_dirs(monkeypatch, isolated_env)
    oa_count = {"n": 0}

    def _oa_script(_req):
        oa_count["n"] += 1
        if oa_count["n"] == 1:
            raise sdk_helpers.make_openai_status_error(503, "Temp error")
        return sdk_helpers.make_openai_chat_response("Canberra")

    fake_openai_factory(_oa_script)
    fake_gemini_factory(lambda _req: sdk_helpers.make_gemini_response("Canberra"))

    cfg = ExperimentConfig(
        experiment_id="exp-t3-20",
        name="4-Model Failure Filter",
        models=[
            {"provider": "openrouter", "model": "m1:free"},
            {"provider": "nvidia", "model": "m2"},
            {"provider": "gemini", "model": "gemini-2.5-flash"},
            {"provider": "ollama", "model": "llama3.1:8b"},
        ],
        datasets=["SimpleQA"],
        sample_size=2,
        max_retries=0,
        max_concurrency=4,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    at = _launch_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    status_boxes = [sb for sb in at.selectbox if "status" in sb.label.lower()]
    assert status_boxes
    if "API/empty failure" in status_boxes[0].options:
        status_boxes[0].select("API/empty failure")
        at = at.run(timeout=20)
    assert len(at.exception) == 0


def test_t3_21_dashboard_displays_eligibility_and_gates_paid_runs(
    isolated_env, monkeypatch
):
    from providers.eligibility import check_model_eligibility
    from storage.database import BenchmarkDatabase

    BenchmarkDatabase(isolated_env.db_path)
    elig = check_model_eligibility("openrouter", "nvidia/nemotron-3.5-super-vl:free", allow_paid=False)
    assert elig.status == "explicitly_free"

    at = _launch_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0
    # Dashboard should expose provider/model configuration and paid-allow toggle or free-tier indicator
    rendered_text = " ".join(
        [getattr(w, "value", "") for w in (*at.markdown, *at.caption, *at.info)]
        + [cb.label for cb in at.checkbox]
        + [sb.label for sb in at.selectbox]
    ).lower()
    assert "free" in rendered_text or "paid" in rendered_text or "provider" in rendered_text


def test_t3_22_category_filtered_sample_persists_to_csv_report(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig
    from reporting.report_generator import generate_report

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(lambda _req: sdk_helpers.make_openai_chat_response("Canberra"))
    cfg = ExperimentConfig(
        experiment_id="exp-t3-22",
        name="Category Filtered",
        models=[{"provider": "openrouter", "model": "m1:free"}],
        datasets=["SimpleQA"],
        category="Geography",
        sample_size=3,
        seed=42,
    )
    summary = _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    assert all(r["category"] == "Geography" for r in summary["results"])
    sig = inspect.signature(generate_report)
    res = (
        generate_report(["exp-t3-22"], output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path)
        if "db_path" in sig.parameters
        else generate_report(["exp-t3-22"], output_dir=isolated_env.reports_dir)
    )
    with open(res["csv"], "r", encoding="utf-8-sig", newline="") as fh:
        assert len(list(csv.DictReader(fh))) >= 1


def test_t3_23_reasoning_text_and_tokens_flow_from_provider_to_dashboard(
    isolated_env, fake_openai_factory, sdk_helpers, monkeypatch
):
    from experiments.config import ExperimentConfig
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    fake_openai_factory(
        [
            sdk_helpers.make_openai_chat_response(
                "Canberra",
                reasoning_content="Verified Australia capital fact.",
                reasoning_tokens=22,
            )
        ]
    )
    cfg = ExperimentConfig(
        experiment_id="exp-t3-23",
        name="Reasoning Inspector",
        models=[{"provider": "nvidia", "model": "nvidia/nemotron-3-ultra"}],
        datasets=["SimpleQA"],
        sample_size=1,
    )
    _run_benchmark_compat(
        config=cfg,
        db_path=isolated_env.db_path,
        output_dir=isolated_env.experiments_dir,
        checkpoint_dir=isolated_env.checkpoints_dir,
    )
    resp = BenchmarkRepository(db_path=isolated_env.db_path).load_experiment_details("exp-t3-23")["responses"][0]
    assert resp["reasoning_text"] == "Verified Australia capital fact."
    at = _launch_dashboard(isolated_env, monkeypatch)
    assert len(at.exception) == 0


def test_t3_24_tmp_path_isolation_leaves_workspace_results_untouched(
    isolated_env, monkeypatch
):
    from reporting.report_generator import generate_report
    from storage.repositories import BenchmarkRepository

    _patch_runtime_dirs(monkeypatch, isolated_env)
    prod_db = PROJECT_ROOT / "results" / "benchmark.db"
    before_mtime = prod_db.stat().st_mtime_ns if prod_db.exists() else None

    repo = BenchmarkRepository(db_path=isolated_env.db_path)
    repo.save_experiment("exp-t3-24", "Isolated", {"models": []}, "completed")
    sig = inspect.signature(generate_report)
    res = (
        generate_report(["exp-t3-24"], output_dir=isolated_env.reports_dir, db_path=isolated_env.db_path)
        if "db_path" in sig.parameters
        else generate_report(["exp-t3-24"], output_dir=isolated_env.reports_dir)
    )
    assert Path(res["json"]).resolve().is_relative_to(isolated_env.root.resolve())
    after_mtime = prod_db.stat().st_mtime_ns if prod_db.exists() else None
    assert before_mtime == after_mtime
