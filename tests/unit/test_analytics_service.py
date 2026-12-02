from web.services.analytics_service import AnalyticsService, summarize_responses
from storage.repositories import BenchmarkRepository


def _response(
    response_id,
    question_id,
    *,
    text="answer",
    status="success",
    correct=None,
    hallucinated=None,
    latency=None,
    token_usage=None,
    dataset="SimpleQA",
):
    return {
        "response_id": response_id,
        "question_id": question_id,
        "provider": "test-provider",
        "model_id": "test-model",
        "prompt_variant": "direct",
        "repetition": 1,
        "model_response": text,
        "request_status": status,
        "latency_seconds": latency,
        "token_usage": token_usage or {},
        "raw_response": {
            "correct": correct,
            "hallucinated": hallucinated,
            "dataset": dataset,
            "question": "What is the answer?",
            "reference_answer": "reference",
        },
    }


def test_summary_uses_persisted_labels_and_excludes_errors_and_empty_responses():
    responses = [
        _response(
            "r1",
            "q1",
            correct=True,
            hallucinated=False,
            latency=0.5,
            token_usage={"input_tokens": 3, "output_tokens": 2},
        ),
        _response(
            "r2",
            "q2",
            correct=False,
            hallucinated=True,
            latency=1.5,
            token_usage={"input_tokens": 4, "output_tokens": 6},
        ),
        _response("r3", "q3", text=None, status="error", correct=False),
        _response("r4", "q4", text="", status="empty_response", correct=False),
        _response("r5", "q5", correct=None, hallucinated=None),
    ]

    summary = summarize_responses(responses)

    assert summary["response_count"] == 5
    assert summary["answered_count"] == 3
    assert summary["error_count"] == 1
    assert summary["empty_response_count"] == 1
    assert summary["unclassified_count"] == 1
    assert summary["accuracy"]["value"] == 20.0
    assert summary["accuracy"]["correct"] == 1
    assert summary["accuracy"]["incorrect"] == 1
    assert summary["accuracy"]["denominator"] == 5
    assert summary["accuracy"]["coverage_percent"] == 40.0
    assert summary["accuracy"]["confidence_interval"]["method"] == "wilson_score"
    assert summary["attempted_accuracy"]["value"] == 50.0
    assert summary["attempted_accuracy"]["denominator"] == 2
    assert summary["reference_mismatch_rate"]["value"] == 50.0
    assert summary["reference_mismatch_rate"]["denominator"] == 2
    assert summary["reference_mismatch_rate"]["unclassified"] == 1
    assert summary["hallucination_rate"]["value"] is None
    assert summary["latency"]["mean"] == 1.0
    assert summary["token_usage"]["total"] == 15
    assert summary["token_usage"]["average_total"] == 7.5


def test_persisted_evaluation_record_overrides_legacy_result_fields():
    response = _response(
        "r1",
        "q1",
        correct=True,
        hallucinated=False,
    )
    evaluation = {
        "response_id": "r1",
        "correctness": "incorrect",
        "hallucination_label": "hallucinated",
    }

    summary = summarize_responses([response], {"r1": evaluation})

    assert summary["accuracy"]["correct"] == 0
    assert summary["accuracy"]["incorrect"] == 1
    assert summary["reference_mismatch_rate"]["reference_mismatches"] == 1
    assert summary["hallucination_rate"]["value"] is None
    assert summary["label_sources"] == {
        "evaluation_record": 1,
        "stored_result": 0,
    }


def test_comparison_returns_only_selected_models_and_shared_question_metadata(tmp_path):
    repository = BenchmarkRepository(tmp_path / "benchmark.db")
    repository.save_experiment(
        "experiment-1",
        name="Comparison fixture",
        configuration={"datasets": ["SimpleQA"]},
        status="completed",
    )
    repository.save_responses(
        "experiment-1",
        [
            {
                **_response(
                    "response-a",
                    "q1",
                    correct=True,
                    hallucinated=False,
                ),
                "provider": "provider-a",
                "model_id": "model-a",
            },
            {
                **_response(
                    "response-b",
                    "q1",
                    correct=False,
                    hallucinated=True,
                ),
                "provider": "provider-b",
                "model_id": "model-b",
            },
        ],
    )

    result = AnalyticsService(repository=repository).get_comparison(
        "experiment-1",
        dataset="SimpleQA",
        providers=["provider-a", "provider-b"],
        models=["model-a", "model-b"],
    )

    assert [item["model_id"] for item in result["models"]] == [
        "model-a",
        "model-b",
    ]
    assert result["models"][0]["metrics"]["accuracy"]["value"] == 100.0
    assert result["models"][1]["metrics"]["reference_mismatch_rate"]["value"] == 100.0
    assert len(result["questions"]) == 1
    assert result["questions"][0]["question"] == "What is the answer?"
    assert len(result["questions"][0]["responses"]) == 2


def test_comparison_across_runs_limits_metrics_to_shared_questions(tmp_path):
    repository = BenchmarkRepository(tmp_path / "benchmark.db")
    for experiment_id, name in (("run-a", "Run A"), ("run-b", "Run B")):
        repository.save_experiment(
            experiment_id,
            name=name,
            configuration={"datasets": ["SimpleQA"]},
            status="completed",
        )
    repository.save_responses(
        "run-a",
        [
            {
                **_response("a1", "shared", correct=True, hallucinated=False),
                "provider": "provider-a",
                "model_id": "model-a",
            },
            {
                **_response("a2", "only-a", correct=False, hallucinated=True),
                "provider": "provider-a",
                "model_id": "model-a",
            },
        ],
    )
    repository.save_responses(
        "run-b",
        [
            {
                **_response("b1", "shared", correct=False, hallucinated=True),
                "provider": "provider-b",
                "model_id": "model-b",
            },
            {
                **_response("b2", "only-b", correct=True, hallucinated=False),
                "provider": "provider-b",
                "model_id": "model-b",
            },
        ],
    )

    result = AnalyticsService(repository=repository).get_comparison(
        dataset="SimpleQA",
        experiment_ids=["run-a", "run-b"],
        model_experiment_ids=["run-a", "run-b"],
        providers=["provider-a", "provider-b"],
        models=["model-a", "model-b"],
    )

    assert len(result["questions"]) == 1
    assert result["questions"][0]["question_id"] == "shared"
    assert result["models"][0]["coverage"] == {
        "available_questions": 2,
        "common_questions": 1,
        "excluded_questions": 1,
    }
    assert result["models"][0]["metrics"]["accuracy"]["denominator"] == 1
    assert result["models"][1]["metrics"]["accuracy"]["denominator"] == 1
