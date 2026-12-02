import json

from fastapi.testclient import TestClient

from web.app import app
from web.routes import experiments, models, reports, responses


client = TestClient(app)


def test_dashboard_api():
    response = client.get("/api/dashboard")

    assert response.status_code == 200
    payload = response.json()
    assert "total_experiments" in payload
    assert "recent_experiments" in payload


def test_experiment_api_returns_list():
    response = client.get("/api/experiments")

    assert response.status_code == 200
    assert isinstance(response.json()["experiments"], list)


def test_missing_experiment_returns_404():
    response = client.get("/api/experiments/not-a-real-experiment")

    assert response.status_code == 404


def test_experiment_rejects_unsupported_variant():
    response = client.post(
        "/api/experiments",
        json={
            "name": "Invalid variant",
            "models": [{"provider": "openrouter", "model": "test/model"}],
            "prompt_variant": "unsupported",
        },
    )

    assert response.status_code == 422


def test_missing_experiment_progress_returns_404():
    response = client.get("/api/experiments/not-real/progress")
    assert response.status_code == 404


def test_experiment_progress_includes_planned_response_count(monkeypatch):
    detail = {
        "experiment": {
            "experiment_id": "active-experiment",
            "name": "Progress test",
            "status": "running",
            "completed_at": None,
            "configuration": {"planned_responses": 42},
        },
        "responses": [{} for _ in range(7)],
        "evaluations": [],
        "metrics": [],
    }
    monkeypatch.setattr(
        experiments.ExperimentService,
        "get",
        lambda _self, _experiment_id: detail,
    )
    monkeypatch.setattr(experiments, "ACTIVE_RUNS", {"active-experiment"})
    monkeypatch.setattr(experiments, "ACTIVE_PROGRESS", {"active-experiment": 42})

    response = client.get("/api/experiments/active-experiment/progress")

    assert response.status_code == 200
    assert response.json()["responses"] == 7
    assert response.json()["planned_responses"] == 42
    assert response.json()["active"] is True


def test_response_api_requires_experiment_id():
    response = client.get("/api/responses")
    assert response.status_code == 422


def test_response_api_missing_experiment_returns_404():
    response = client.get("/api/responses", params={"experiment_id": "not-real"})
    assert response.status_code == 404


def test_response_api_omits_private_reasoning_traces(monkeypatch):
    detail = {
        "experiment": {"experiment_id": "exp-private"},
        "responses": [{
            "response_id": "response-private",
            "experiment_id": "exp-private",
            "question_id": "q1",
            "provider": "test",
            "model_id": "model",
            "model_response": "final answer",
            "reasoning_text": "private trace",
            "token_usage": {"reasoning_tokens": 12},
            "raw_response": {
                "reasoning_content": "nested private trace",
                "reasoning_tokens": 12,
            },
        }],
        "evaluations": [],
        "metrics": [],
    }

    class FakeRepository:
        def load_experiment_details(self, _experiment_id):
            return detail

    monkeypatch.setattr(responses, "BenchmarkRepository", lambda: FakeRepository())

    list_payload = client.get(
        "/api/responses", params={"experiment_id": "exp-private"}
    ).json()
    detail_payload = client.get(
        "/api/responses/exp-private/response-private"
    ).json()

    for payload in (list_payload, detail_payload):
        serialized = json.dumps(payload)
        assert "private trace" not in serialized
        assert "reasoning_text" not in serialized
        assert "reasoning_content" not in serialized
        assert "reasoning_tokens" in serialized


def test_analytics_trends_returns_list():
    response = client.get("/api/analytics/trends")
    assert response.status_code == 200
    assert isinstance(response.json()["trends"], list)


def test_analytics_dataset_returns_list():
    response = client.get("/api/analytics/datasets")
    assert response.status_code == 200
    assert isinstance(response.json()["datasets"], list)


def test_analytics_hallucinations_returns_list():
    response = client.get("/api/analytics/hallucinations")
    assert response.status_code == 200
    assert isinstance(response.json()["findings"], list)


def test_model_catalog_route_returns_safe_payload():
    response = client.get("/api/models/catalog")
    assert response.status_code == 200
    payload = response.json()
    assert "models" in payload
    assert "api_key" not in str(payload)


def test_model_provider_status_never_returns_api_key(monkeypatch):
    monkeypatch.setattr(models, "PROVIDERS", ["test-provider"])
    monkeypatch.setattr(
        models,
        "get_provider_config",
        lambda _name: {"requires_api_key": True, "api_key": "do-not-return"},
    )

    response = client.get("/api/models/providers")

    assert response.status_code == 200
    assert response.json()["providers"] == [
        {
            "name": "test-provider",
            "requires_api_key": True,
            "configured": True,
        }
    ]
    assert "do-not-return" not in response.text


def test_model_catalog_and_eligibility_are_projected_safely(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "RESULTS_DIR", tmp_path)
    (tmp_path / "model_catalog.json").write_text(
        json.dumps(
            {
                "discovered_at": "2025-01-01T00:00:00Z",
                "models": [
                    {
                        "provider": "test",
                        "model_id": "test/model",
                        "eligibility_status": "free_tier",
                        "api_key": "do-not-return",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "model_eligibility.json").write_text(
        json.dumps(
            {
                "generated_at": "2025-01-01T00:00:00Z",
                "models": [
                    {
                        "provider": "test",
                        "model_id": "test/model",
                        "status": "free_tier",
                        "evidence": "Known free tier",
                        "api_key": "do-not-return",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    catalog_response = client.get("/api/models/catalog")
    eligibility_response = client.get("/api/models/eligibility")

    assert catalog_response.status_code == 200
    assert catalog_response.json()["models"] == [
        {
            "provider": "test",
            "model_id": "test/model",
            "eligibility_status": "free_tier",
        }
    ]
    assert eligibility_response.status_code == 200
    assert eligibility_response.json()["verified"] is True
    assert eligibility_response.json()["eligibility"][0]["status"] == "free_tier"
    assert "do-not-return" not in catalog_response.text
    assert "do-not-return" not in eligibility_response.text


def test_model_discovery_returns_completion_status_without_network(monkeypatch, tmp_path):
    monkeypatch.setattr(models, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(
        models,
        "_discovery_state",
        {
            "status": "idle",
            "started_at": None,
            "completed_at": None,
            "model_count": 0,
            "message": None,
        },
    )
    monkeypatch.setattr(
        "providers.discovery.discover_all_models",
        lambda output_dir: [{"provider": "test", "model_id": "test/model"}],
    )

    accepted = client.post("/api/models/discover")
    status = client.get("/api/models/discovery")

    assert accepted.status_code == 202
    assert status.status_code == 200
    assert status.json()["status"] == "completed"
    assert status.json()["model_count"] == 1


def test_model_eligibility_refresh_persists_local_classification(tmp_path, monkeypatch):
    monkeypatch.setattr(models, "RESULTS_DIR", tmp_path)
    (tmp_path / "model_catalog.json").write_text(
        json.dumps(
            {
                "models": [
                    {
                        "provider": "ollama",
                        "model_id": "llama3.1:8b",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    response = client.post("/api/models/eligibility/refresh")

    assert response.status_code == 200
    assert response.json()["verified"] is True
    assert response.json()["eligibility"][0]["status"] == "explicitly_free"
    assert (tmp_path / "model_eligibility.json").exists()


def test_report_json_and_csv_include_response_evaluation_metadata(monkeypatch):
    detail = {
        "experiment": {
            "experiment_id": "safe-id",
            "name": "Report test",
            "status": "completed",
            "created_at": "2025-01-01",
            "completed_at": "2025-01-02",
            "configuration": {"datasets": ["SimpleQA"], "seed": 42},
        },
        "responses": [
            {
                "response_id": "response-1",
                "experiment_id": "safe-id",
                "provider": "test",
                "model_id": "test/model",
                "question_id": "q1",
                "prompt_variant": "direct",
                "repetition": 1,
                "model_response": "answer",
                "reasoning_text": "reasoning",
                "token_usage": {"total_tokens": 2},
                "latency_seconds": 0.5,
                "finish_reason": "stop",
                "request_status": "success",
                "error_details": None,
                "raw_response": {
                    "text": "answer",
                    "reasoning_text": "nested private trace",
                },
            }
        ],
        "evaluations": [
            {
                "response_id": "response-1",
                "correctness": "correct",
                "hallucination_label": "none",
                "abstention_label": "not_abstained",
                "evaluator": "deterministic",
                "evaluation_metadata": {"matched": True},
            }
        ],
        "metrics": [],
        "metrics_by_model": {},
        "metrics_by_provider": {},
    }

    class FakeRepository:
        def __init__(self, _db_path):
            pass

        def load_experiment_details(self, _experiment_id):
            return detail

    monkeypatch.setattr(reports, "BenchmarkRepository", FakeRepository)

    json_response = client.get("/api/reports/safe-id/json")
    csv_response = client.get("/api/reports/safe-id/csv")

    assert json_response.status_code == 200
    assert json_response.json()["metadata"]["response_count"] == 1
    serialized_report = json.dumps(json_response.json())
    assert "reasoning_text" not in serialized_report
    assert "private trace" not in serialized_report
    assert json_response.json()["responses"][0]["raw_response"] == {"text": "answer"}
    assert csv_response.status_code == 200
    assert "raw_response" in csv_response.text
    assert "reasoning_text" not in csv_response.text
    assert "private trace" not in csv_response.text
    assert "correct" in csv_response.text


def test_report_rejects_path_like_experiment_ids():
    response = client.get("/api/reports/%2E%2E%2Fsecret/json")

    assert response.status_code in {404, 422}


def test_stop_experiment_marks_orphaned_running_and_flags_active(monkeypatch, tmp_path):
    from web.routes import experiments as exp_routes
    from storage.repositories import BenchmarkRepository

    repo = BenchmarkRepository(tmp_path / "stop.db")
    repo.save_experiment(
        "exp-orphan",
        name="Orphan Run",
        configuration={"models": [{"provider": "nvidia", "model": "moonshotai/kimi-k3.1-pro"}]},
        status="running",
    )
    repo.save_experiment(
        "exp-active",
        name="Active Run",
        configuration={"models": [{"provider": "gemini", "model": "gemini-3.5-flash-lite"}]},
        status="running",
    )

    monkeypatch.setattr(exp_routes, "ExperimentService", lambda: type("S", (), {"get": lambda self, eid: repo.load_experiment_details(eid)})())
    monkeypatch.setattr("storage.repositories.BenchmarkRepository", lambda *a, **kw: repo)

    # 1. Orphaned running experiment -> immediately stopped
    resp_orphan = client.post("/api/experiments/exp-orphan/stop")
    assert resp_orphan.status_code == 200
    assert resp_orphan.json()["status"] == "stopped"
    assert repo.load_experiment_details("exp-orphan")["experiment"]["status"] == "stopped"

    # 2. Active running experiment -> marked stopping and added to STOP_REQUESTED
    exp_routes.ACTIVE_RUNS.add("exp-active")
    try:
        resp_active = client.post("/api/experiments/exp-active/stop")
        assert resp_active.status_code == 200
        assert resp_active.json()["status"] == "stopping"
        assert "exp-active" in exp_routes.STOP_REQUESTED
    finally:
        exp_routes.ACTIVE_RUNS.discard("exp-active")
        exp_routes.STOP_REQUESTED.discard("exp-active")
