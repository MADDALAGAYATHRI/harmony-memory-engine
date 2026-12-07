"""FastAPI entry point. Run with: uvicorn app.main:app --reload"""

import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from fastapi import FastAPI
from sqlalchemy.exc import SQLAlchemyError

from app.api.conversations import router as conversations_router
from app.api.health import router as health_router
from app.api.memories import router as memories_router
from app.core.config import Settings, get_settings
from app.db.repository import ConversationRepository
from app.db.session import init_db, make_engine, make_session_factory
from app.services.llm import LLMClient, LLMError, get_forget_llm, get_llm

logger = logging.getLogger(__name__)


def _configure_logging() -> None:
    """Show the app's own INFO logs next to uvicorn's (it only configures its own loggers)."""
    app_logger = logging.getLogger("app")
    if not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s:     %(name)s: %(message)s"))
        app_logger.addHandler(handler)
        app_logger.setLevel(logging.INFO)


def _utc_now() -> datetime:
    return datetime.now(UTC)


def create_app(
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    clock: Callable[[], datetime] = _utc_now,
    forget_llm: LLMClient | None = None,
) -> FastAPI:
    """`llm`, `forget_llm` and `clock` can be swapped in tests (FakeLLM, a fixed time).

    An injected `llm` is also used for forgetting unless `forget_llm` is given.
    """
    settings = settings or get_settings()
    _configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # The engine is created at startup, not import, so importing has no side effects.
        engine = make_engine(settings.database_url)
        session_factory = make_session_factory(engine)
        try:
            init_db(engine)
            # Extraction runs inside this process, so nothing can still be
            # processing at startup: release claims left by a stop mid-run.
            with session_factory() as session:
                if released := ConversationRepository(session).release_stale_claims():
                    logger.warning("Reset %d conversation(s) stuck in processing to ended", released)
        except SQLAlchemyError:
            # Start anyway; /health reports the database as unavailable.
            pass
        app.state.engine = engine
        app.state.session_factory = session_factory
        app.state.clock = clock
        app.state.llm, app.state.forget_llm = llm, forget_llm or llm
        if llm is None:
            try:
                app.state.llm = get_llm(settings)
                app.state.forget_llm = forget_llm or get_forget_llm(settings)
            except LLMError as exc:
                # Chat, forget and memory endpoints still work; extraction waits.
                logger.warning("LLM not configured: %s", exc)
        yield
        engine.dispose()

    app = FastAPI(title=settings.app_name, lifespan=lifespan)
    app.include_router(health_router)
    app.include_router(conversations_router)
    app.include_router(memories_router)
    return app


app = create_app()
