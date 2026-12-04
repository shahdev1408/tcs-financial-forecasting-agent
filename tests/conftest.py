import pytest
from fastapi.testclient import TestClient

from app.main import create_app


@pytest.fixture
def client() -> TestClient:
    """Provide a FastAPI TestClient for API tests."""
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client
