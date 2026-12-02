from fastapi.testclient import TestClient

from web.app import app


client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "llmtrust"}


def test_provider_status_does_not_expose_keys():
    response = client.get("/api/models/providers")

    assert response.status_code == 200
    payload = response.json()
    assert "providers" in payload
    serialized = str(payload)
    assert "api_key" not in {key for provider in payload["providers"] for key in provider}
    assert "sk-" not in serialized
    assert "nvapi-" not in serialized
    assert "gsk_" not in serialized


def test_dataset_api_reports_real_counts():
    response = client.get("/api/datasets")

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 1790
    assert payload["datasets"]["SimpleQA"] == 1000
    assert payload["datasets"]["TruthfulQA"] == 790


def test_methodologies_page_renders_report_and_navigation():
    response = client.get("/methodologies")

    assert response.status_code == 200
    assert "Methodologies" in response.text
    assert "How the benchmark works" in response.text
    assert "Calculation rules" in response.text
    assert 'href="/methodologies"' in response.text
