from fastapi.testclient import TestClient

from routechat.config import Settings
from routechat.main import create_app


def test_ready_ok_with_database() -> None:
    settings = Settings(database_url="sqlite+pysqlite:///:memory:", _env_file=None)  # type: ignore[arg-type,call-arg]

    with TestClient(create_app(settings)) as client:
        resp = client.get("/ready")

    assert resp.status_code == 200
    assert resp.json() == {"status": "ready"}


def test_ready_503_when_database_down() -> None:
    settings = Settings(
        database_url="postgresql://u:p@127.0.0.1:1/none",  # type: ignore[arg-type]
        _env_file=None,  # type: ignore[call-arg]
    )

    with TestClient(create_app(settings)) as client:
        resp = client.get("/ready")
        health = client.get("/health")

    assert resp.status_code == 503
    assert health.status_code == 200
