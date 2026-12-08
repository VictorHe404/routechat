"""FastAPI application entry point.

Run with:  uvicorn routechat.main:create_app --factory
(No module-level `app`: importing this module must not require environment variables.)
"""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from routechat import __version__
from routechat.agents.a2a_client import A2AClient
from routechat.agents.lead import LeadAgent
from routechat.agents.routing import RoutedLLM
from routechat.api.chat import router as chat_router
from routechat.api.debug import router as debug_router
from routechat.api.models_api import router as models_router
from routechat.api.projects import router as projects_router
from routechat.config import Settings, get_settings
from routechat.cost.metered import MeteredLLMClient
from routechat.cost.prices import seed_prices
from routechat.db.engine import check_db, init_db, make_engine, make_session_factory
from routechat.guardrails.budget import BudgetGuard
from routechat.guardrails.limits import RateLimiter
from routechat.guardrails.policy import guarded_result_check, scope_check, unguarded_result_check
from routechat.llm.client import LLMClient
from routechat.memory.project_state import ProjectStateStore
from routechat.router.router import Router

log = logging.getLogger(__name__)
PRICES_PATH = "config/prices.yaml"


def create_app(
    settings: Settings | None = None,
    *,
    llm: LLMClient | None = None,
    a2a: A2AClient | None = None,
) -> FastAPI:
    """Build the app. Tests pass their own Settings (and a fake LLMClient)."""
    settings = settings or get_settings()
    engine = make_engine(settings)  # lazy: no connection is opened here
    session_factory = make_session_factory(engine)

    def prepare_db() -> None:
        init_db(engine)
        if Path(PRICES_PATH).exists():
            seed_prices(session_factory, PRICES_PATH)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if check_db(engine):
            prepare_db()
        else:
            log.error("database unavailable at startup; /ready will report 503")
        yield
        engine.dispose()

    app = FastAPI(title="RouteChat", version=__version__, lifespan=lifespan)
    app.state.settings = settings
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.models_config = yaml.safe_load(Path(settings.models_config_path).read_text())
    app.state.llm = MeteredLLMClient(llm or LLMClient.from_settings(settings), session_factory)
    app.state.budget = BudgetGuard(session_factory, settings.session_budget_usd)
    guarded = settings.guardrails_enabled
    if not guarded:
        log.warning("GUARDRAILS_ENABLED=false: G1-G3 are off (adversarial eval run only)")
    app.state.store = ProjectStateStore(session_factory, scope_check if guarded else None)
    app.state.router = Router.from_yaml(settings.models_config_path)
    app.state.routed = RoutedLLM(
        app.state.llm, app.state.router, app.state.budget, guardrails=guarded
    )
    app.state.lead = LeadAgent(
        app.state.store,
        app.state.routed,
        a2a or A2AClient(settings.agent_url_map()),
        guarded_result_check if guarded else unguarded_result_check,
        quote_state=guarded,
    )
    app.state.rate_limiter = RateLimiter(settings.rate_limit_per_minute)

    @app.get("/health", tags=["ops"])
    def health() -> dict[str, str]:
        """Liveness probe: the process is up. Does not touch the DB (that is /ready)."""
        return {
            "status": "ok",
            "version": __version__,
            "env": settings.app_env,
            "guardrails": "on" if guarded else "off",
        }

    @app.get("/ready", tags=["ops"])
    def ready() -> JSONResponse:
        """Readiness probe: the database answers and the schema exists."""
        if not check_db(engine):
            return JSONResponse({"status": "db_unavailable"}, status_code=503)
        prepare_db()  # cheap once tables exist; covers a DB that came up after the API
        return JSONResponse({"status": "ready"})

    app.include_router(models_router)
    app.include_router(projects_router)
    app.include_router(chat_router)
    if settings.app_env == "dev":
        app.include_router(debug_router)
    return app
