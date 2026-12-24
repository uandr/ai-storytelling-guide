"""У каждого теста своя пустая база SQLite во временной папке. Рабочая база не используется."""

import pytest
from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient

from app import seed
from app.main import create_app

USERNAME, PASSWORD = "test-admin", "test-password"


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{tmp_path / 'test.db'}")
    monkeypatch.setenv("JWT_SECRET", "test-secret-test-secret-test-secret")
    monkeypatch.setenv("ADMIN_USERNAME", USERNAME)
    monkeypatch.setenv("ADMIN_PASSWORD", PASSWORD)
    command.upgrade(Config("alembic.ini"), "head")
    seed.main()
    with TestClient(create_app()) as test_client:
        yield test_client


@pytest.fixture
def auth_headers(client):
    response = client.post("/auth/token", data={"username": USERNAME, "password": PASSWORD})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}
