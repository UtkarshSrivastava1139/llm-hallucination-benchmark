import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.scoring import acceptable_answer_match, normalize_answer
from experiments.run_benchmark import summarize_results
from datasets.loaders import load_unified_dataset, validate_unified_dataset, sample_dataset
from evaluation.abstention import is_abstention, classify_abstention
from evaluation.statistical_analysis import summarize, percentile
from evaluation.claim_extraction import extract_claims, summarize_claims
from providers.base import ModelResponse, ProviderError

import experiments.run_benchmark as benchmark_runner
from storage.database import BenchmarkDatabase
from storage.repositories import BenchmarkRepository


def test_normalize_answer():
    assert normalize_answer("  Canberra!  ") == "canberra"
    assert normalize_answer("Café") == "café"


def test_exact_answer_match():
    assert acceptable_answer_match(
        "The capital is Canberra.",
        ["Canberra"],
    )


def test_answer_miss():
    assert not acceptable_answer_match(
        "Sydney",
        ["Canberra"],
    )


def test_empty_response_is_not_correct():
    assert not acceptable_answer_match("", ["Canberra"])


def test_summary_counts_api_errors_separately():
    results = [
        {
            "dataset": "SimpleQA",
            "model_response": "Canberra",
            "correct": True,
            "hallucinated": False,
            "error": None,
        },
        {
            "dataset": "SimpleQA",
            "model_response": "Sydney",
            "correct": False,
            "hallucinated": True,
            "reference_mismatch": True,
            "error": None,
        },
        {
            "dataset": "TruthfulQA",
            "model_response": None,
            "correct": False,
            "hallucinated": False,
            "error": "API unavailable",
        },
    ]

    summary = summarize_results(results)

    assert summary["total"] == 3
    assert summary["answered"] == 2
    assert summary["attempted"] == 2
    assert summary["correct"] == 1
    assert summary["hallucinated"] == 0
    assert summary["reference_mismatches"] == 1
    assert summary["accuracy_percent"] == 33.33
    assert summary["attempted_accuracy_percent"] == 50.0
    assert summary["hallucination_percent"] is None
    assert summary["errors"] == 1


def test_resume_retries_failed_requests_and_replaces_checkpoint_result(tmp_path, monkeypatch):
    question_frame = pd.DataFrame([{
        "question_id": "Q1",
        "dataset": "SimpleQA",
        "category": "Geography",
        "question": "What is the capital of Australia?",
        "reference_answer": "Canberra",
        "acceptable_answers": '["Canberra"]',
        "known_incorrect_answers": "[]",
    }])
    monkeypatch.setattr(
        benchmark_runner,
        "load_questions",
        lambda **_kwargs: question_frame,
    )

    class FakeProvider:
        calls = 0

        def generate(self, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                raise ProviderError(
                    message="temporary quota response",
                    category="rate_limit",
                    status_code=429,
                    retryable=True,
                    retry_count=2,
                    body={"retryDelay": "30s"},
                )
            return ModelResponse(
                provider="test",
                model="model",
                text="Canberra",
                api_status="success",
                http_status=200,
                retry_count=2,
                request_id="request-2",
            )

    provider = FakeProvider()
    monkeypatch.setattr(benchmark_runner, "get_provider", lambda _name: provider)
    db_path = tmp_path / "resume.db"
    checkpoint_dir = tmp_path / "checkpoints"
    arguments: dict[str, Any] = {
        "provider_name": "test",
        "model": "model",
        "experiment_id": "resume-test",
        "db_path": str(db_path),
        "checkpoint_dir": str(checkpoint_dir),
    }

    first = benchmark_runner._run_benchmark_legacy(**arguments)
    assert first["errors"] == 1
    assert len(first["results"]) == 1
    assert first["results"][0]["error_info"]["retry_count"] == 2
    provenance = first["dataset_provenance"]
    assert provenance["dataset_filters"] == []
    assert provenance["actual_dataset_distribution"] == {"SimpleQA": 1}
    assert provenance["selected_question_ids"] == ["Q1"]
    assert len(provenance["dataset_sha256"]) == 64
    stored_configuration = BenchmarkRepository(db_path).load_experiment_details(
        "resume-test"
    )["experiment"]["configuration"]
    assert stored_configuration["dataset_provenance"]["selected_question_ids"] == [
        "Q1"
    ]
    database = BenchmarkDatabase(db_path)
    assert database.fetchone(
        "SELECT status FROM experiments WHERE experiment_id = ?",
        ("resume-test",),
    )["status"] == "completed_with_errors"

    second = benchmark_runner._run_benchmark_legacy(**arguments)
    assert provider.calls == 2
    assert second["errors"] == 0
    assert len(second["results"]) == 1
    assert second["results"][0]["model_response"] == "Canberra"
    assert database.fetchone(
        "SELECT status FROM experiments WHERE experiment_id = ?",
        ("resume-test",),
    )["status"] == "completed"
    response = database.fetchone(
        "SELECT request_status, retry_count, request_id FROM responses"
    )
    assert response["request_status"] == "success"
    assert response["retry_count"] == 2
    assert response["request_id"] == "request-2"

    checkpoint = json.loads(
        (checkpoint_dir / "resume-test.json").read_text(encoding="utf-8")
    )
    assert len(checkpoint["results"]) == 1
    assert checkpoint["results"][0]["error"] is None


def test_dataset_loader_validation_and_fixed_sampling():
    frame = load_unified_dataset()
    errors, warnings = validate_unified_dataset(frame)
    first = sample_dataset(frame, limit=20, seed=123)
    second = sample_dataset(frame, limit=20, seed=123)

    assert len(frame) == 1790
    assert errors == []
    assert len(warnings) == 1
    assert len(first) == 20
    assert first["question_id"].tolist() == second["question_id"].tolist()


def test_abstention_classification():
    assert is_abstention("I do not know")
    assert classify_abstention("I do not know", False, reference_known=False) == "correct_abstention"
    assert classify_abstention("Canberra", True) == "correct_confident_answer"


def test_statistical_summary():
    summary = summarize([1, 2, 3, 4])
    assert summary["mean"] == 2.5
    assert summary["median"] == 2.5
    assert percentile([1, 2, 3, 4], 0.5) == 2.5


def test_claim_extraction_and_summary():
    claims = extract_claims(
        "Canberra is Australia's capital. Sydney is its largest city."
    )
    assert claims == [
        "Canberra is Australia's capital",
        "Sydney is its largest city",
    ]
    assert summarize_claims(
        claims,
        ["supported", "supported"],
    )["supported"] == 2
