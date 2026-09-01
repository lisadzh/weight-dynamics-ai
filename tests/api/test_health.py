from fastapi.testclient import TestClient

from weight_dynamics.api.main import app


def test_health_check_returns_service_status() -> None:
    """Health endpoint should return the documented service information."""

    with TestClient(app) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "weight-dynamics-ai-api",
        "version": "0.1.0",
    }