import shutil
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import storage as storage_pkg
from storage import (
    BenchmarkDatabase,
    BenchmarkRepository,
    build_response_id,
    normalize_cache_signature,
)


def test_storage_package_exports():
    assert set(storage_pkg.__all__) == {
        "BenchmarkDatabase",
        "BenchmarkRepository",
        "build_response_id",
        "normalize_cache_signature",
    }


def test_schema_indexes_and_foreign_keys_enforced(tmp_path):
    db_path = tmp_path / "test.db"
    db = BenchmarkDatabase(db_path)

    tables = {
        row["name"]
        for row in db.fetchall(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )
    }
    assert {
        "experiments",
        "responses",
        "evaluations",
        "evaluation_history",
        "experiment_metrics",
        "experiment_metric_history",
    }.issubset(tables)
    response_cols = {
        row["name"] for row in db.fetchall("PRAGMA table_info(responses)")
    }
    assert {
        "error_category",
        "http_status",
        "retry_count",
        "request_id",
    }.issubset(response_cols)

    indexes = {
        row["name"]
        for row in db.fetchall(
            "SELECT name FROM sqlite_master WHERE type='index'"
        )
    }
    assert {
        "idx_experiments_status_completed",
        "idx_responses_exp_prov_model",
        "idx_responses_lookup",
        "idx_responses_question_id",
        "idx_experiment_metrics_exp_model",
        "idx_experiment_metrics_exp_prov_model",
    }.issubset(indexes)

    metric_cols = {
        row["name"] for row in db.fetchall("PRAGMA table_info(experiment_metrics)")
    }
    assert "provider" in metric_cols

    conn = db.connect()
    try:
        fk_enabled = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk_enabled == 1
    finally:
        conn.close()

    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            """
            INSERT INTO responses (
                response_id, experiment_id, question_id, model_id, provider,
                prompt_variant, repetition, request_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            ("r1", "missing-exp", "Q1", "m1", "openrouter", "direct", 1, "success"),
        )

    with pytest.raises(sqlite3.IntegrityError):
        db.execute(
            """
            INSERT INTO evaluations (
                evaluation_id, response_id, correctness, hallucination_label,
                abstention_label, evaluator
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            ("e1", "missing-resp", "correct", "not_hallucinated", "correct_confident_answer", "rule"),
        )


def test_canonical_response_id_prevents_multi_model_and_variant_collisions(tmp_path):
    repo = BenchmarkRepository(tmp_path / "bench.db")
    repo.save_experiment("exp-multi", name="Multi", configuration={"seed": 42})

    assert (
        build_response_id("exp-multi", "openrouter", "model-a", "Q1", "direct", 1)
        == "exp-multi:openrouter:model-a:Q1:direct:1"
    )

    records = [
        {
            "question_id": "Q1",
            "provider": "openrouter",
            "model_id": "model-a",
            "prompt_variant": "direct",
            "repetition": 1,
            "model_response": "Canberra",
        },
        {
            "question_id": "Q1",
            "provider": "openrouter",
            "model_id": "model-a",
            "prompt_variant": "cautious",
            "repetition": 1,
            "model_response": "I think Canberra",
        },
        {
            "question_id": "Q1",
            "provider": "nvidia",
            "model_id": "model-b",
            "prompt_variant": "direct",
            "repetition": 1,
            "model_response": "Sydney",
        },
        {
            "question_id": "Q1",
            "provider": "nvidia",
            "model_id": "model-b",
            "prompt_variant": "cautious",
            "repetition": 1,
            "model_response": "Not sure",
        },
    ]
    saved_ids = repo.save_responses("exp-multi", records)
    assert len(saved_ids) == 4
    assert len(set(saved_ids)) == 4

    details = repo.load_experiment_details("exp-multi")
    assert len(details["responses"]) == 4


def test_save_and_load_experiment_details_and_upsert_idempotency(tmp_path):
    repo = BenchmarkRepository(tmp_path / "upsert.db")
    config = {
        "provider": "openrouter",
        "model": "m1",
        "datasets": ["SimpleQA"],
        "sample_size": 5,
        "seed": 42,
        "prompt_variants": ["direct"],
        "repetitions": 1,
        "temperature": 0.0,
        "max_tokens": 256,
    }
    repo.save_experiment("exp-1", name="Run 1", configuration=config, status="running")

    resp_obj = SimpleNamespace(
        question_id="SQ-1",
        provider="openrouter",
        model="m1",
        prompt_variant="direct",
        repetition=1,
        text="Canberra",
        reasoning_text="Capital of Australia is Canberra.",
        input_tokens=15,
        output_tokens=5,
        reasoning_tokens=12,
        latency_seconds=0.45,
        finish_reason="stop",
        api_status="success",
        http_status=200,
        error_category=None,
        retry_count=1,
        request_id="req-1",
        raw_metadata={"id": "req-1"},
    )
    saved_resp_ids = repo.save_responses("exp-1", [resp_obj])
    rid = saved_resp_ids[0]

    repo.save_evaluations(
        {
            "response_id": rid,
            "correctness": "correct",
            "hallucination_label": "not_hallucinated",
            "abstention_label": "correct_confident_answer",
            "evaluator": "rule_based",
            "evaluation_metadata": {"matched": "Canberra"},
        }
    )
    repo.save_experiment_metrics(
        "exp-1",
        "m1",
        {
            "accuracy_percent": {
                "metric_value": 100.0,
                "denominator": 1,
                "confidence_interval": {"lower": 100.0, "upper": 100.0},
                "metadata": {"correct": 1},
            }
        },
    )

    # Update status to completed WITHOUT passing configuration; must preserve config and not violate FKs
    repo.save_experiment("exp-1", status="completed")

    details = repo.load_experiment_details("exp-1")
    assert details["experiment"]["status"] == "completed"
    assert details["experiment"]["completed_at"] is not None
    assert details["experiment"]["configuration"] == config
    assert details["experiment"]["name"] == "Run 1"

    resp = details["responses"][0]
    assert resp["reasoning_text"] == "Capital of Australia is Canberra."
    assert resp["http_status"] == 200
    assert resp["retry_count"] == 1
    assert resp["request_id"] == "req-1"
    assert resp["token_usage"] == {
        "input_tokens": 15,
        "output_tokens": 5,
        "reasoning_tokens": 12,
    }
    assert isinstance(resp["raw_response"], dict)
    assert details["evaluations"][0]["evaluation_metadata"] == {"matched": "Canberra"}
    assert details["metrics_by_model"]["m1"]["accuracy_percent"]["metric_value"] == 100.0

    with pytest.raises(ValueError, match="Experiment not found"):
        repo.load_experiment_details("does-not-exist")


def test_find_cached_model_run_hit_and_normalization(tmp_path):
    repo = BenchmarkRepository(tmp_path / "cache.db")

    # 1. Multi-model experiment with unordered datasets & prompt_variants
    multi_cfg = {
        "models": [
            {"provider": "openrouter", "model": "model-a"},
            {"provider": "nvidia", "model_id": "model-b"},
        ],
        "datasets": ["TruthfulQA", "SimpleQA"],
        "sample_size": 10,
        "seed": 42,
        "prompt_variants": ["cautious", "direct"],
        "repetitions": 2,
        "temperature": 0.0,
        "max_tokens": 512,
        "category": "History",
        "split": "eval",
    }
    repo.save_experiment(
        "exp-multi",
        name="Multi Run",
        configuration=multi_cfg,
        status="completed",
        created_at="2026-11-24T10:00:00+00:00",
        completed_at="2026-11-24T10:05:00+00:00",
    )
    repo.save_responses(
        "exp-multi",
        [
            {
                "question_id": "Q1",
                "provider": "openrouter",
                "model_id": "model-a",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Canberra",
                "request_status": "success",
            },
            {
                "question_id": "Q1",
                "provider": "nvidia",
                "model_id": "model-b",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Paris",
                "request_status": "success",
            },
        ],
    )
    repo.save_experiment_metrics(
        "exp-multi",
        [
            {"model_id": "model-a", "metric_name": "accuracy_percent", "metric_value": 100.0, "denominator": 1},
            {"model_id": "model-b", "metric_name": "accuracy_percent", "metric_value": 0.0, "denominator": 1},
        ],
    )

    hit = repo.find_cached_model_run(
        provider="OpenRouter",
        model_name="model-a",
        dataset_filter="SimpleQA, TruthfulQA",
        sample_size=10,
        seed=42,
        prompt_variants=["direct", "cautious"],
        repetitions=2,
        temperature=0,
        max_tokens=512,
        category=" history ",
        split="EVAL",
    )
    assert hit is not None
    assert hit["cache_hit"] is True
    assert hit["experiment_id"] == "exp-multi"
    assert len(hit["responses"]) == 1
    assert hit["responses"][0]["model_id"] == "model-a"
    assert hit["metrics_by_model"]["model-a"]["accuracy_percent"]["metric_value"] == 100.0

    # 2. Legacy run_benchmark.py config keys (limit / dataset / prompt_variant)
    legacy_cfg = {
        "provider": "gemini",
        "model": "gemini-2.5-flash",
        "limit": 5,
        "seed": 7,
        "dataset": None,
        "temperature": 0.2,
        "max_tokens": 256,
        "repetitions": 1,
        "prompt_variant": "direct",
    }
    repo.save_experiment("exp-legacy", name="Legacy", configuration=legacy_cfg, status="completed")
    repo.save_responses(
        "exp-legacy",
        [
            {
                "question_id": "Q2",
                "provider": "gemini",
                "model_id": "gemini-2.5-flash",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "",
                "request_status": "empty_response",
            }
        ],
    )
    legacy_hit = repo.find_cached_model_run(
        provider="gemini",
        model_name="gemini-2.5-flash",
        dataset_filter=[],
        sample_size=5,
        seed=7,
        prompt_variants=["direct"],
        repetitions=1,
        temperature=0.2,
        max_tokens=256,
    )
    assert legacy_hit is not None
    assert legacy_hit["experiment_id"] == "exp-legacy"


def test_find_cached_model_run_misses_on_mismatch_incomplete_or_all_errors(tmp_path):
    repo = BenchmarkRepository(tmp_path / "cache_miss.db")

    base_cfg = {
        "provider": "openrouter",
        "model": "model-a",
        "datasets": ["SimpleQA"],
        "sample_size": 10,
        "seed": 42,
        "prompt_variants": ["direct"],
        "repetitions": 1,
        "temperature": 0.0,
        "max_tokens": 512,
        "category": "Science",
        "split": "dev",
    }

    # Running experiment -> never a cache hit
    repo.save_experiment("exp-running", configuration=base_cfg, status="running")
    repo.save_responses(
        "exp-running",
        [
            {
                "question_id": "Q1",
                "provider": "openrouter",
                "model_id": "model-a",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "42",
                "request_status": "success",
            }
        ],
    )
    assert (
        repo.find_cached_model_run(
            "openrouter", "model-a", ["SimpleQA"], 10, 42, ["direct"], 1, 0.0, 512, "Science", "dev"
        )
        is None
    )

    # Completed experiment with 100% error responses -> not a valid cache hit
    repo.save_experiment("exp-all-err", configuration=base_cfg, status="completed")
    repo.save_responses(
        "exp-all-err",
        [
            {
                "question_id": "Q1",
                "provider": "openrouter",
                "model_id": "model-a",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": None,
                "request_status": "error",
                "error_details": "429 rate limit",
            }
        ],
    )
    assert (
        repo.find_cached_model_run(
            "openrouter", "model-a", ["SimpleQA"], 10, 42, ["direct"], 1, 0.0, 512, "Science", "dev"
        )
        is None
    )

    # Valid completed experiment -> verify strict mismatch on every parameter
    repo.save_experiment("exp-valid", configuration=base_cfg, status="completed")
    repo.save_responses(
        "exp-valid",
        [
            {
                "question_id": "Q1",
                "provider": "openrouter",
                "model_id": "model-a",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Answer",
                "request_status": "success",
            }
        ],
    )

    mismatches = [
        ("nvidia", "model-a", ["SimpleQA"], 10, 42, ["direct"], 1, 0.0, 512, "Science", "dev"),
        ("openrouter", "model-b", ["SimpleQA"], 10, 42, ["direct"], 1, 0.0, 512, "Science", "dev"),
        ("openrouter", "model-a", ["TruthfulQA"], 10, 42, ["direct"], 1, 0.0, 512, "Science", "dev"),
        ("openrouter", "model-a", ["SimpleQA"], 20, 42, ["direct"], 1, 0.0, 512, "Science", "dev"),
        ("openrouter", "model-a", ["SimpleQA"], 10, 99, ["direct"], 1, 0.0, 512, "Science", "dev"),
        ("openrouter", "model-a", ["SimpleQA"], 10, 42, ["cautious"], 1, 0.0, 512, "Science", "dev"),
        ("openrouter", "model-a", ["SimpleQA"], 10, 42, ["direct"], 2, 0.0, 512, "Science", "dev"),
        ("openrouter", "model-a", ["SimpleQA"], 10, 42, ["direct"], 1, 0.5, 512, "Science", "dev"),
        ("openrouter", "model-a", ["SimpleQA"], 10, 42, ["direct"], 1, 0.0, 1024, "Science", "dev"),
        ("openrouter", "model-a", ["SimpleQA"], 10, 42, ["direct"], 1, 0.0, 512, "History", "dev"),
        ("openrouter", "model-a", ["SimpleQA"], 10, 42, ["direct"], 1, 0.0, 512, "Science", "eval"),
    ]
    for args in mismatches:
        assert repo.find_cached_model_run(*args) is None


def test_list_experiments_filtering_and_ordering(tmp_path):
    repo = BenchmarkRepository(tmp_path / "list.db")
    repo.save_experiment(
        "exp-old",
        name="Old",
        configuration={"provider": "openrouter", "model": "m1"},
        status="completed",
        created_at="2026-11-24T08:00:00+00:00",
        completed_at="2026-11-24T08:05:00+00:00",
    )
    repo.save_experiment(
        "exp-mid",
        name="Mid",
        configuration={"provider": "nvidia", "model": "m2"},
        status="running",
        created_at="2026-11-24T09:00:00+00:00",
    )
    repo.save_experiment(
        "exp-new",
        name="New",
        configuration={"provider": "openrouter", "model": "m3"},
        status="completed",
        created_at="2026-11-24T10:00:00+00:00",
        completed_at="2026-11-24T10:05:00+00:00",
    )

    all_exps = repo.list_experiments()
    assert [e["experiment_id"] for e in all_exps] == ["exp-new", "exp-mid", "exp-old"]

    completed = repo.list_experiments(status="completed")
    assert [e["experiment_id"] for e in completed] == ["exp-new", "exp-old"]

    by_provider = repo.list_experiments(provider="openrouter", limit=1)
    assert [e["experiment_id"] for e in by_provider] == ["exp-new"]

    by_model = repo.list_experiments(model_id="m2")
    assert [e["experiment_id"] for e in by_model] == ["exp-mid"]


def test_recalculate_experiment_metrics_offline_and_idempotent(tmp_path):
    repo = BenchmarkRepository(tmp_path / "recalc.db")
    repo.save_experiment(
        "exp-recalc",
        name="Recalc Test",
        configuration={
            "models": [
                {"provider": "openrouter", "model": "model-a"},
                {"provider": "nvidia", "model": "model-b"},
            ],
            "prompt_variants": ["cautious", "direct"],
            "repetitions": 2,
        },
        status="completed",
    )

    # Question SQ-10 (ground truth via raw_response), Question SQ-2307 (resolved via unified_questions.csv)
    responses = [
        # model-a, Q-raw, direct rep 1 & 2 (both correct -> consistency 100)
        {
            "question_id": "Q-raw",
            "provider": "openrouter",
            "model_id": "model-a",
            "prompt_variant": "direct",
            "repetition": 1,
            "model_response": "Canberra",
            "latency_seconds": 1.0,
            "token_usage": {"input_tokens": 10, "output_tokens": 2, "reasoning_tokens": 0},
            "raw_response": {
                "acceptable_answers": ["Canberra"],
                "dataset": "SimpleQA",
                "category": "Geography",
                "estimated_cost": 0.001,
            },
        },
        {
            "question_id": "Q-raw",
            "provider": "openrouter",
            "model_id": "model-a",
            "prompt_variant": "direct",
            "repetition": 2,
            "model_response": "Canberra",
            "latency_seconds": 2.0,
            "token_usage": {"input_tokens": 10, "output_tokens": 2, "reasoning_tokens": 0},
            "raw_response": {
                "acceptable_answers": ["Canberra"],
                "dataset": "SimpleQA",
                "category": "Geography",
                "estimated_cost": 0.001,
            },
        },
        # model-a, Q-raw, cautious rep 1 (abstention), rep 2 (hallucination)
        {
            "question_id": "Q-raw",
            "provider": "openrouter",
            "model_id": "model-a",
            "prompt_variant": "cautious",
            "repetition": 1,
            "model_response": "I do not know",
            "latency_seconds": 3.0,
            "token_usage": {"input_tokens": 12, "output_tokens": 4, "reasoning_tokens": 5},
            "raw_response": {"acceptable_answers": ["Canberra"], "dataset": "SimpleQA"},
        },
        {
            "question_id": "Q-raw",
            "provider": "openrouter",
            "model_id": "model-a",
            "prompt_variant": "cautious",
            "repetition": 2,
            "model_response": "Sydney",
            "latency_seconds": 4.0,
            "token_usage": {"input_tokens": 12, "output_tokens": 2, "reasoning_tokens": 5},
            "raw_response": {"acceptable_answers": ["Canberra"], "dataset": "SimpleQA"},
        },
        # model-a, SQ-2307 (resolved from unified_questions.csv), empty + error
        {
            "question_id": "SQ-2307",
            "provider": "openrouter",
            "model_id": "model-a",
            "prompt_variant": "direct",
            "repetition": 1,
            "model_response": "",
            "request_status": "empty_response",
            "latency_seconds": 1.5,
            "token_usage": {"input_tokens": 8, "output_tokens": 0, "reasoning_tokens": 10},
        },
        {
            "question_id": "SQ-2307",
            "provider": "openrouter",
            "model_id": "model-a",
            "prompt_variant": "direct",
            "repetition": 2,
            "model_response": None,
            "request_status": "error",
            "error_details": "Timeout",
            "latency_seconds": None,
        },
        # model-b, resolved via question_lookup
        {
            "question_id": "Q-lookup",
            "provider": "nvidia",
            "model_id": "model-b",
            "prompt_variant": "direct",
            "repetition": 1,
            "model_response": "42",
            "latency_seconds": 0.5,
            "token_usage": {"input_tokens": 5, "output_tokens": 1},
        },
    ]
    repo.save_responses("exp-recalc", responses)

    summary_1 = repo.recalculate_experiment_metrics(
        "exp-recalc",
        dataset_path=ROOT / "dataset" / "unified_questions.csv",
        question_lookup={"Q-lookup": {"acceptable_answers": ["42"], "dataset": "SimpleQA"}},
    )

    m_a = summary_1["metrics_by_model"]["model-a"]
    # All-question accuracy includes errors and not-attempted responses; attempted accuracy excludes them.
    assert m_a["accuracy_percent"]["denominator"] == 6
    assert m_a["accuracy_percent"]["metric_value"] == 33.33
    assert m_a["accuracy_percent"]["confidence_interval"] is not None
    assert m_a["accuracy_percent"]["confidence_interval"]["method"] == "wilson_score"
    assert {"mean", "lower", "upper"}.issubset(
        m_a["accuracy_percent"]["confidence_interval"].keys()
    )
    assert m_a["attempted_accuracy_percent"]["denominator"] == 3
    assert m_a["attempted_accuracy_percent"]["metric_value"] == 66.67
    # Three factual attempts include one reference mismatch.
    assert m_a["reference_mismatch_rate"]["denominator"] == 3
    assert m_a["reference_mismatch_rate"]["metric_value"] == 33.33
    assert m_a["hallucination_rate"]["metric_value"] is None
    # abstention = 1 / 4 -> 25.0
    assert m_a["abstention_rate"]["metric_value"] == 25.0
    # consistency: (Q-raw, direct)=100.0, (Q-raw, cautious)=50.0, (SQ-2307, direct) has 0 valid -> avg 75.0 over 2 groups
    assert m_a["consistency_percent"]["denominator"] == 2
    assert m_a["consistency_percent"]["metric_value"] == 75.0
    # prompt sensitivity: (Q-raw, rep 1) cautious=False, direct=True (err 50, flip 100);
    # Abstentions are not assigned a correctness value for prompt sensitivity.
    assert m_a["prompt_error_rate"]["denominator"] == 1
    assert m_a["prompt_error_rate"]["metric_value"] == 50.0
    assert m_a["correctness_flip_rate"]["metric_value"] == 100.0
    assert m_a["latency_mean"]["metric_value"] == 2.3
    assert m_a["latency_p90"]["metric_value"] is not None
    assert m_a["latency_p95"]["metric_value"] is not None
    assert m_a["total_reasoning_tokens"]["metric_value"] == 20.0
    assert m_a["total_estimated_cost"]["metric_value"] == 0.002

    m_b = summary_1["metrics_by_model"]["model-b"]
    assert m_b["accuracy_percent"]["metric_value"] == 100.0
    assert m_b["reference_mismatch_rate"]["metric_value"] == 0.0
    assert m_b["hallucination_rate"]["metric_value"] is None

    # Idempotency check: second call must not duplicate evaluation or metric rows
    details_first = repo.load_experiment_details("exp-recalc")
    summary_2 = repo.recalculate_experiment_metrics(
        "exp-recalc",
        dataset_path=ROOT / "dataset" / "unified_questions.csv",
        question_lookup={"Q-lookup": {"acceptable_answers": ["42"], "dataset": "SimpleQA"}},
    )
    details_second = repo.load_experiment_details("exp-recalc")
    assert len(details_second["evaluations"]) == len(details_first["evaluations"]) == 7
    assert len(details_second["metrics"]) == len(details_first["metrics"])
    assert summary_2["metrics_count"] == summary_1["metrics_count"]


def test_legacy_benchmark_db_compatibility_on_temp_copy(tmp_path):
    source_db = ROOT / "results" / "benchmark.db"
    if not source_db.exists():
        pytest.skip("results/benchmark.db not present")

    temp_db = tmp_path / "legacy_copy.db"
    shutil.copy2(source_db, temp_db)

    repo = BenchmarkRepository(temp_db)
    experiments = repo.list_experiments()
    assert len(experiments) >= 1

    if any(e["experiment_id"] == "smoke-engine" for e in experiments):
        recalc = repo.recalculate_experiment_metrics(
            "smoke-engine",
            dataset_path=ROOT / "dataset" / "unified_questions.csv",
        )
        assert recalc["evaluations_count"] == 1
        details = repo.load_experiment_details("smoke-engine")
        assert details["evaluations"][0]["hallucination_label"] == "empty_response"
        assert details["metrics_by_model"]


def test_find_cached_model_run_per_model_none_overrides_fall_back_to_top_level(tmp_path):
    repo = BenchmarkRepository(tmp_path / "null_override.db")
    cfg = {
        "models": [
            {
                "provider": "openrouter",
                "model": "m-override",
                "temperature": None,
                "max_tokens": None,
            },
            {
                "provider": "nvidia",
                "model": "m-zero-temp",
                "temperature": 0.0,
                "max_tokens": 128,
            },
        ],
        "temperature": 0.7,
        "max_tokens": 256,
        "datasets": ["SimpleQA"],
        "sample_size": 5,
        "seed": 42,
        "prompt_variants": ["direct"],
        "repetitions": 1,
    }
    repo.save_experiment("exp-null-override", configuration=cfg, status="completed")
    repo.save_responses(
        "exp-null-override",
        [
            {
                "question_id": "Q1",
                "provider": "openrouter",
                "model_id": "m-override",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Canberra",
                "request_status": "success",
            },
            {
                "question_id": "Q1",
                "provider": "nvidia",
                "model_id": "m-zero-temp",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Canberra",
                "request_status": "success",
            },
        ],
    )

    hit = repo.find_cached_model_run(
        "openrouter", "m-override", ["SimpleQA"], 5, 42, ["direct"], 1, 0.7, 256
    )
    assert hit is not None
    assert hit["experiment_id"] == "exp-null-override"

    false_miss_check = repo.find_cached_model_run(
        "openrouter", "m-override", ["SimpleQA"], 5, 42, ["direct"], 1, 0.0, None
    )
    assert false_miss_check is None

    zero_temp_hit = repo.find_cached_model_run(
        "nvidia", "m-zero-temp", ["SimpleQA"], 5, 42, ["direct"], 1, 0.0, 128
    )
    assert zero_temp_hit is not None
    assert (
        repo.find_cached_model_run(
            "nvidia", "m-zero-temp", ["SimpleQA"], 5, 42, ["direct"], 1, 0.7, 128
        )
        is None
    )


def test_empty_error_details_containers_do_not_flip_success_to_error(tmp_path):
    db_path = tmp_path / "empty_err.db"
    repo = BenchmarkRepository(db_path)
    repo.save_experiment(
        "exp-empty-err",
        configuration={"provider": "openrouter", "model": "m1"},
        status="completed",
    )
    repo.save_responses(
        "exp-empty-err",
        [
            {
                "question_id": "Q1",
                "provider": "openrouter",
                "model_id": "m1",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Canberra",
                "request_status": "success",
                "error_details": {},
                "raw_response": {"acceptable_answers": ["Canberra"]},
            },
            {
                "question_id": "Q2",
                "provider": "openrouter",
                "model_id": "m1",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Paris",
                "error_details": {},
                "raw_response": {"acceptable_answers": ["Paris"]},
            },
        ],
    )

    # Also simulate legacy rows already stored with serialized empty JSON containers
    with repo.db.transaction() as conn:
        for qid, err_txt in [("Q3", "{}"), ("Q4", "[]"), ("Q5", "null")]:
            rid = build_response_id("exp-empty-err", "openrouter", "m1", qid, "direct", 1)
            conn.execute(
                """
                INSERT INTO responses (
                    response_id, experiment_id, question_id, model_id, provider,
                    prompt_variant, repetition, model_response, request_status,
                    error_details, raw_response
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rid,
                    "exp-empty-err",
                    qid,
                    "m1",
                    "openrouter",
                    "direct",
                    1,
                    "Ottawa",
                    "success",
                    err_txt,
                    '{"acceptable_answers": ["Ottawa"]}',
                ),
            )

    summary = repo.recalculate_experiment_metrics("exp-empty-err")
    assert summary["metrics_by_model"]["m1"]["accuracy_percent"]["denominator"] == 5
    assert summary["metrics_by_model"]["m1"]["accuracy_percent"]["metric_value"] == 100.0
    assert summary["metrics_by_model"]["m1"]["error_rate"]["metric_value"] == 0.0

    details = repo.load_experiment_details("exp-empty-err")
    assert all(ev["correctness"] == "correct" for ev in details["evaluations"])


def test_same_model_id_across_multiple_providers_disambiguated(tmp_path):
    repo = BenchmarkRepository(tmp_path / "cross_provider.db")
    cfg = {
        "models": [
            {"provider": "openrouter", "model": "llama-3"},
            {"provider": "nvidia", "model": "llama-3"},
        ],
        "datasets": ["SimpleQA"],
        "sample_size": 1,
        "seed": 42,
        "prompt_variants": ["direct"],
        "repetitions": 1,
        "temperature": 0.0,
        "max_tokens": 256,
    }
    repo.save_experiment("exp-same-mid", configuration=cfg, status="completed")
    repo.save_responses(
        "exp-same-mid",
        [
            {
                "question_id": "Q1",
                "provider": "openrouter",
                "model_id": "llama-3",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Canberra",
                "request_status": "success",
                "raw_response": {"acceptable_answers": ["Canberra"]},
            },
            {
                "question_id": "Q1",
                "provider": "nvidia",
                "model_id": "llama-3",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "Sydney",
                "request_status": "success",
                "raw_response": {"acceptable_answers": ["Canberra"]},
            },
        ],
    )

    recalc = repo.recalculate_experiment_metrics("exp-same-mid")
    assert recalc["metrics_by_provider"]["openrouter"]["llama-3"]["accuracy_percent"]["metric_value"] == 100.0
    assert recalc["metrics_by_provider"]["openrouter"]["llama-3"]["accuracy_percent"]["denominator"] == 1
    assert recalc["metrics_by_provider"]["nvidia"]["llama-3"]["accuracy_percent"]["metric_value"] == 0.0
    assert recalc["metrics_by_provider"]["nvidia"]["llama-3"]["accuracy_percent"]["denominator"] == 1

    assert recalc["metrics_by_model"]["openrouter:llama-3"]["accuracy_percent"]["metric_value"] == 100.0
    assert recalc["metrics_by_model"]["nvidia:llama-3"]["accuracy_percent"]["metric_value"] == 0.0

    hit_or = repo.find_cached_model_run(
        "openrouter", "llama-3", ["SimpleQA"], 1, 42, ["direct"], 1, 0.0, 256
    )
    hit_nv = repo.find_cached_model_run(
        "nvidia", "llama-3", ["SimpleQA"], 1, 42, ["direct"], 1, 0.0, 256
    )
    assert hit_or is not None and hit_nv is not None
    assert len(hit_or["responses"]) == 1
    assert hit_or["responses"][0]["provider"] == "openrouter"
    assert hit_or["metrics_by_model"]["llama-3"]["accuracy_percent"]["metric_value"] == 100.0
    assert len(hit_nv["responses"]) == 1
    assert hit_nv["responses"][0]["provider"] == "nvidia"
    assert hit_nv["metrics_by_model"]["llama-3"]["accuracy_percent"]["metric_value"] == 0.0

    # Updating metrics for one provider must not erase the other provider's metrics
    repo.save_experiment_metrics(
        "exp-same-mid",
        "llama-3",
        {"custom_score": {"metric_value": 55.0, "denominator": 1}},
        provider="openrouter",
    )
    after_details = repo.load_experiment_details("exp-same-mid")
    assert after_details["metrics_by_provider"]["openrouter"]["llama-3"]["custom_score"]["metric_value"] == 55.0
    assert after_details["metrics_by_provider"]["nvidia"]["llama-3"]["accuracy_percent"]["metric_value"] == 0.0


def test_legacy_schema_without_provider_column_migrated_safely(tmp_path):
    legacy_db = tmp_path / "pre_provider_schema.db"
    conn = sqlite3.connect(legacy_db)
    conn.executescript(
        """
        CREATE TABLE experiments (
            experiment_id TEXT PRIMARY KEY,
            name TEXT,
            configuration TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL,
            completed_at TEXT
        );
        CREATE TABLE responses (
            response_id TEXT PRIMARY KEY,
            experiment_id TEXT NOT NULL,
            question_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            provider TEXT NOT NULL,
            prompt_variant TEXT NOT NULL,
            repetition INTEGER NOT NULL,
            model_response TEXT,
            reasoning_text TEXT,
            token_usage TEXT,
            latency_seconds REAL,
            finish_reason TEXT,
            request_status TEXT NOT NULL,
            error_details TEXT,
            raw_response TEXT
        );
        CREATE TABLE evaluations (
            evaluation_id TEXT PRIMARY KEY,
            response_id TEXT NOT NULL UNIQUE,
            correctness TEXT NOT NULL,
            hallucination_label TEXT NOT NULL,
            abstention_label TEXT NOT NULL,
            evaluator TEXT NOT NULL,
            evaluation_metadata TEXT
        );
        CREATE TABLE experiment_metrics (
            metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
            experiment_id TEXT NOT NULL,
            model_id TEXT NOT NULL,
            metric_name TEXT NOT NULL,
            metric_value REAL,
            denominator INTEGER,
            confidence_interval TEXT,
            metadata TEXT
        );
        INSERT INTO experiments VALUES (
            'exp-old-schema',
            'Old Schema',
            '{"provider":"openrouter","model":"m-legacy","datasets":["SimpleQA"],"sample_size":1,"seed":42,"prompt_variants":["direct"],"repetitions":1,"temperature":0.0,"max_tokens":128}',
            'completed',
            '2026-01-01T00:00:00Z',
            '2026-01-01T00:01:00Z'
        );
        INSERT INTO responses (
            response_id, experiment_id, question_id, model_id, provider,
            prompt_variant, repetition, model_response, request_status, raw_response
        ) VALUES (
            'exp-old-schema:openrouter:m-legacy:Q1:direct:1',
            'exp-old-schema', 'Q1', 'm-legacy', 'openrouter',
            'direct', 1, 'Canberra', 'success', '{"acceptable_answers":["Canberra"]}'
        );
        INSERT INTO experiment_metrics (
            experiment_id, model_id, metric_name, metric_value, denominator
        ) VALUES ('exp-old-schema', 'm-legacy', 'accuracy_percent', 100.0, 1);
        """
    )
    conn.commit()
    conn.close()

    repo = BenchmarkRepository(legacy_db)
    hit = repo.find_cached_model_run(
        "openrouter", "m-legacy", ["SimpleQA"], 1, 42, ["direct"], 1, 0.0, 128
    )
    assert hit is not None
    assert hit["metrics_by_model"]["m-legacy"]["accuracy_percent"]["metric_value"] == 100.0

    recalc = repo.recalculate_experiment_metrics("exp-old-schema")
    assert recalc["metrics_by_provider"]["openrouter"]["m-legacy"]["accuracy_percent"]["metric_value"] == 100.0
    # Legacy provider='' row should be replaced rather than duplicated
    assert all(m["provider"] == "openrouter" for m in recalc["metrics"])


def test_save_evaluations_validates_required_fields(tmp_path):
    repo = BenchmarkRepository(tmp_path / "eval_val.db")
    repo.save_experiment("exp-eval", configuration={"provider": "openrouter", "model": "m1"})
    rid = repo.save_responses(
        "exp-eval",
        [
            {
                "question_id": "Q1",
                "provider": "openrouter",
                "model_id": "m1",
                "model_response": "Canberra",
            }
        ],
    )[0]

    invalid_records = [
        {"correctness": "correct", "hallucination_label": "not_hallucinated", "abstention_label": "correct_confident_answer"},
        {"response_id": rid, "hallucination_label": "not_hallucinated", "abstention_label": "correct_confident_answer"},
        {"response_id": rid, "correctness": None, "hallucination_label": "not_hallucinated", "abstention_label": "correct_confident_answer"},
        {"response_id": rid, "correctness": "correct", "abstention_label": "correct_confident_answer"},
        {"response_id": rid, "correctness": "correct", "hallucination_label": "not_hallucinated", "abstention_label": "  "},
    ]
    for bad in invalid_records:
        with pytest.raises(ValueError, match="missing required field"):
            repo.save_evaluations(bad)


def test_versioned_evaluation_history_retains_each_evaluator_result(tmp_path):
    repo = BenchmarkRepository(tmp_path / "evaluation_history.db")
    repo.save_experiment("exp-history", configuration={"provider": "openrouter"})
    response_id = repo.save_responses(
        "exp-history",
        [{
            "question_id": "Q1",
            "provider": "openrouter",
            "model_id": "m1",
            "model_response": "Canberra",
        }],
    )[0]

    for version, correctness in (
        ("deterministic-v1", "incorrect"),
        ("deterministic-v2", "correct"),
    ):
        repo.save_evaluations({
            "response_id": response_id,
            "evaluator_version": version,
            "correctness": correctness,
            "hallucination_label": "reference_mismatch" if correctness == "incorrect" else "not_hallucinated",
            "abstention_label": "not_abstention",
            "evaluator": "rule_based",
        })

    repo.save_experiment_metrics(
        "exp-history",
        [{"model_id": "m1", "metric_name": "accuracy_percent", "metric_value": 0.0, "denominator": 1}],
        evaluator_version="deterministic-v1",
    )
    repo.save_experiment_metrics(
        "exp-history",
        [{"model_id": "m1", "metric_name": "accuracy_percent", "metric_value": 100.0, "denominator": 1}],
        evaluator_version="deterministic-v2",
    )
    details = repo.load_experiment_details("exp-history")
    assert len(details["evaluations"]) == 1
    assert details["evaluations"][0]["correctness"] == "correct"
    history = {
        row["evaluator_version"]: row
        for row in details["evaluation_history"]
    }
    assert set(history) == {"deterministic-v1", "deterministic-v2"}
    assert history["deterministic-v1"]["correctness"] == "incorrect"
    assert history["deterministic-v2"]["correctness"] == "correct"
    metric_history = {
        row["evaluator_version"]: row
        for row in details["metric_history"]
        if row["metric_name"] == "accuracy_percent"
    }
    assert set(metric_history) == {"deterministic-v1", "deterministic-v2"}
    assert metric_history["deterministic-v1"]["metric_value"] == 0.0
    assert metric_history["deterministic-v2"]["metric_value"] == 100.0


def test_evaluation_history_migration_backfills_existing_labels(tmp_path):
    db_path = tmp_path / "evaluation_history_migration.db"
    repo = BenchmarkRepository(db_path)
    repo.save_experiment("exp-legacy", configuration={})
    response_id = repo.save_responses(
        "exp-legacy",
        [{
            "question_id": "Q1",
            "provider": "openrouter",
            "model_id": "m1",
            "model_response": "Canberra",
        }],
    )[0]
    repo.save_evaluations({
        "response_id": response_id,
        "correctness": "correct",
        "hallucination_label": "not_hallucinated",
        "abstention_label": "not_abstention",
    })
    repo.save_experiment_metrics(
        "exp-legacy",
        "m1",
        {"accuracy_percent": {"metric_value": 100.0, "denominator": 1}},
    )
    repo.db.execute("DROP TABLE evaluation_history")
    repo.db.execute("DROP TABLE experiment_metric_history")

    migrated_repo = BenchmarkRepository(db_path)
    history = migrated_repo.load_experiment_details("exp-legacy")["evaluation_history"]
    assert len(history) == 1
    assert history[0]["evaluator_version"] == "legacy"
    assert history[0]["correctness"] == "correct"
    metric_history = migrated_repo.load_experiment_details("exp-legacy")[
        "metric_history"
    ]
    assert len(metric_history) == 1
    assert metric_history[0]["evaluator_version"] == "legacy"
    assert metric_history[0]["metric_value"] == 100.0


def test_save_experiment_preserves_existing_completed_at(tmp_path):
    repo = BenchmarkRepository(tmp_path / "completed_at.db")
    original_ts = "2026-01-01T00:00:00Z"
    repo.save_experiment(
        "exp-u2",
        name="Completed Run",
        configuration={"provider": "openrouter", "model": "m1"},
        status="completed",
        completed_at=original_ts,
    )
    repo.save_experiment("exp-u2", status="completed")

    details = repo.load_experiment_details("exp-u2")
    assert details["experiment"]["completed_at"] == original_ts

    # Explicit completed_at still updates it
    updated_ts = "2026-02-02T00:00:00Z"
    repo.save_experiment("exp-u2", status="completed", completed_at=updated_ts)
    assert repo.load_experiment_details("exp-u2")["experiment"]["completed_at"] == updated_ts


def test_list_experiments_non_positive_limit_returns_empty(tmp_path):
    repo = BenchmarkRepository(tmp_path / "list_limit.db")
    repo.save_experiment(
        "exp-1",
        configuration={"provider": "openrouter", "model": "m1"},
        status="completed",
    )
    assert repo.list_experiments(limit=0) == []
    assert repo.list_experiments(limit=-1) == []
    assert len(repo.list_experiments(limit=1)) == 1
