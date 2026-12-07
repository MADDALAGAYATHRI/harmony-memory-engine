from fastapi.testclient import TestClient
from sqlalchemy import text

from app.core.config import Settings
from app.db.session import init_db, make_engine, make_session_factory
from app.main import create_app


def test_app_starts_and_health_is_ok(tmp_path):
    db_file = tmp_path / "test.db"
    app = create_app(Settings(database_url=f"sqlite:///{db_file}"))

    with TestClient(app) as client:  # runs startup and shutdown
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}
    assert db_file.exists()


def test_health_reports_unreachable_database(tmp_path):
    # SQLite can't create a file inside a directory that doesn't exist.
    bad_url = f"sqlite:///{tmp_path / 'missing' / 'test.db'}"
    app = create_app(Settings(database_url=bad_url))

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json() == {"status": "degraded", "database": "unavailable"}


def test_sqlite_session_round_trip_with_foreign_keys(tmp_path):
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    init_db(engine)
    with make_session_factory(engine)() as session:
        assert session.execute(text("SELECT 1")).scalar() == 1
        assert session.execute(text("PRAGMA foreign_keys")).scalar() == 1
    engine.dispose()
