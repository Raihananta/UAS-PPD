"""Konfigurasi SQLAlchemy 2.0 (SQLite WAL lokal, siap migrasi ke PostgreSQL via DATABASE_URL)."""

from __future__ import annotations

from pathlib import Path
from typing import Generator

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    """Base class untuk seluruh ORM model SQLAlchemy."""


def build_engine(database_url: str) -> Engine:
    """Membuat SQLAlchemy engine dengan pengaturan khusus untuk SQLite atau Postgres."""
    is_sqlite = database_url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}

    if is_sqlite and ":memory:" not in database_url:
        db_file = Path(database_url.replace("sqlite:///", "", 1))
        db_file.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        database_url,
        connect_args=connect_args,
        pool_pre_ping=True,
        future=True,
    )

    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.execute("PRAGMA synchronous=NORMAL;")
            cursor.execute("PRAGMA foreign_keys=ON;")
            cursor.close()

    return engine


_settings = get_settings()
engine: Engine = build_engine(_settings.resolved_database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)


def init_db(target_engine: Engine | None = None) -> None:
    """Membuat seluruh tabel yang belum ada di database."""
    # Import ORM models agar metadata terdaftar di Base.metadata
    import app.models.prediction_log  # noqa: F401

    Base.metadata.create_all(bind=target_engine or engine)


def check_db_health(db: Session) -> bool:
    """Verifikasi koneksi database aktif."""
    db.execute(text("SELECT 1"))
    return True


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency untuk menyediakan DB session per request."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
