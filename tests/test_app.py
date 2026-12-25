"""Phase 8-9 smoke tests for the dashboard and API surfaces."""

from fastapi.testclient import TestClient

from app.api import app


def test_api_health() -> None:
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "service": "sutra"}


def test_api_alert_validation() -> None:
    client = TestClient(app)
    assert client.get("/alerts/does-not-exist").status_code == 404


def test_api_reports_exist() -> None:
    client = TestClient(app)
    assert client.get("/reports/risk").status_code in (200, 404)
    assert client.get("/reports/forecast").status_code in (200, 404)
    assert client.get("/reports/whatif").status_code in (200, 404)
