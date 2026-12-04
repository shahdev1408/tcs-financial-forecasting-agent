from fastapi.testclient import TestClient


def test_health_check_returns_ok(client: TestClient) -> None:
    """GET /health should return 200 with expected service status payload."""
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "tcs-financial-forecasting-agent",
    }
