"""SQLAlchemy 2.x engine and session factory for MySQL 8.0 (and SQLite tests)."""

import re
from functools import lru_cache

from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import Session, sessionmaker

from app.config.settings import Settings, get_settings
from app.db.models import Base

_CREDENTIAL_URL_RE = re.compile(r"://[^@/\s]+@")


def sanitize_db_error(exc: Exception) -> str:
    """Redact any credentials or connection URLs from database exception messages."""
    redacted = _CREDENTIAL_URL_RE.sub("://***:***@", str(exc))
    return f"{type(exc).__name__}: {redacted}"[:500]


def build_database_url(settings: Settings) -> str | URL:
    """Build SQLAlchemy connection URL from DATABASE_URL or MYSQL_* settings."""
    if settings.database_url and settings.database_url.strip():
        return settings.database_url.strip()

    return URL.create(
        drivername="mysql+pymysql",
        username=settings.mysql_user,
        password=settings.mysql_password or None,
        host=settings.mysql_host,
        port=settings.mysql_port,
        database=settings.mysql_database,
        query={"charset": "utf8mb4"},
    )


def create_db_engine(
    settings: Settings | None = None,
    database_url: str | URL | None = None,
) -> Engine:
    """Create a configured SQLAlchemy Engine supporting MySQL 8.0 and SQLite."""
    cfg = settings or get_settings()
    target_url = database_url if database_url is not None else build_database_url(cfg)
    parsed = make_url(target_url)

    if parsed.get_backend_name() == "mysql":
        return create_engine(
            target_url,
            pool_pre_ping=True,
            pool_size=cfg.mysql_pool_size,
            max_overflow=cfg.mysql_max_overflow,
            connect_args={"connect_timeout": 3},
            future=True,
        )

    return create_engine(
        target_url,
        pool_pre_ping=True,
        future=True,
    )


def create_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Create a SQLAlchemy sessionmaker bound to the provided engine."""
    return sessionmaker(
        bind=engine,
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


@lru_cache
def get_default_engine() -> Engine:
    """Return cached default SQLAlchemy engine for application runtime."""
    return create_db_engine(get_settings())


@lru_cache
def get_default_session_factory() -> sessionmaker[Session]:
    """Return cached default sessionmaker for application runtime."""
    return create_session_factory(get_default_engine())


def init_database(engine: Engine | None = None) -> None:
    """Create missing database tables safely without dropping existing data."""
    target_engine = engine or get_default_engine()
    Base.metadata.create_all(bind=target_engine)
