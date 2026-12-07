from collections.abc import Iterator
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy.orm import Session

from app.db.session import init_db, make_engine, make_session_factory

IST = timezone(timedelta(hours=5, minutes=30))

# A fixed "now" for tests: never the real clock.
NOW = datetime(2026, 10, 2, 9, 14, tzinfo=IST)


@pytest.fixture
def session(tmp_path) -> Iterator[Session]:
    engine = make_engine(f"sqlite:///{tmp_path / 'test.db'}")
    init_db(engine)
    with make_session_factory(engine)() as s:
        yield s
    engine.dispose()
