"""Database engine and session factory.

Postgres (in Compose, named volume) is the system of record. Unit tests use SQLite in memory.
Schema is created with Base.metadata.create_all on startup instead of Alembic migrations: v1 has
one deployment and no data to migrate, and the deadline does not leave room for a migration chain.
"""

import logging

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from routechat.config import Settings
from routechat.db.models import Base

log = logging.getLogger(__name__)


def normalize_url(url: str) -> str:
    """Use the psycopg 3 driver for plain postgresql:// URLs."""
    if url.startswith("postgresql://"):
        return "postgresql+psycopg://" + url.removeprefix("postgresql://")
    if url.startswith("postgres://"):
        return "postgresql+psycopg://" + url.removeprefix("postgres://")
    return url


def make_engine(settings: Settings) -> Engine:
    """Build the engine for settings.database_url."""
    url = normalize_url(settings.database_url.get_secret_value())
    if url.startswith("sqlite") and ":memory:" in url:
        # One shared connection so every session sees the same in-memory database.
        return create_engine(url, connect_args={"check_same_thread": False}, poolclass=StaticPool)
    return create_engine(url, pool_pre_ping=True)


def make_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Session factory; expire_on_commit=False so returned rows stay readable."""
    return sessionmaker(bind=engine, expire_on_commit=False)


def init_db(engine: Engine) -> None:
    """Create any missing tables. Safe to run on every start."""
    Base.metadata.create_all(engine)


def check_db(engine: Engine) -> bool:
    """True if a trivial query succeeds."""
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - any DB failure means not ready
        log.warning("database not reachable", exc_info=True)
        return False
