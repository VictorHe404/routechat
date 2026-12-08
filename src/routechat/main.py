"""FastAPI application entry point.

Run with:  uvicorn routechat.main:create_app --factory
(No module-level `app`: importing this module must not require environment variables.)
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from routechat import __version__
from routechat.config import Settings, get_settings
from routechat.db.engine import check_db, init_db, make_engine, make_session_factory

log = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app. Tests pass their own Settings; production reads the environment."""
    settings = settings or get_settings()
    engine = make_engine(settings)  # lazy: no connection is opened here

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if check_db(engine):
            init_db(engine)
        else:
            log.error("database unavailable at startup; /ready will report 503")
        yield
        engine.dispose()

    app = FastAPI(title="RouteChat", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = make_session_factory(engine)

    @app.get("/health", tags=["ops"])
    def health() -> dict[str, str]:
        """Liveness probe: the process is up. Does not touch the DB (that is /ready)."""
        return {"status": "ok", "version": __version__, "env": settings.app_env}

    @app.get("/ready", tags=["ops"])
    def ready() -> JSONResponse:
        """Readiness probe: the database answers and the schema exists."""
        if not check_db(engine):
            return JSONResponse({"status": "db_unavailable"}, status_code=503)
        init_db(engine)  # cheap no-op once tables exist; covers a DB that came up after the API
        return JSONResponse({"status": "ready"})

    return app
