"""SQLAlchemy 2.x & SQLite WAL connection manager with clean PostgreSQL path."""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from storage.orm_models import Base


def create_sqlalchemy_engine(database_url: str = "sqlite:///./data/trading_bot.db") -> Engine:
    """Create SQLAlchemy Engine with SQLite WAL mode when using SQLite."""
    if database_url.startswith("sqlite:///"):
        db_path = database_url.replace("sqlite:///", "", 1)
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        engine = create_engine(database_url, connect_args={"check_same_thread": False})

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_conn: object, _rec: object) -> None:
            cursor = dbapi_conn.cursor()  # type: ignore[attr-defined]
            cursor.execute("PRAGMA foreign_keys=ON;")
            if db_path != ":memory:":
                cursor.execute("PRAGMA journal_mode=WAL;")
            cursor.close()

        return engine
    return create_engine(database_url)


class DatabaseManager:
    """Supports both SQLAlchemy ORM sessions and raw sqlite3 connections."""

    def __init__(self, database_url: str = "sqlite:///./data/trading_bot.db") -> None:
        self._database_url = database_url
        if database_url.startswith("sqlite:///"):
            db_path = database_url.replace("sqlite:///", "", 1)
            self._db_path = db_path
            if db_path != ":memory:":
                Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        else:
            self._db_path = database_url
        self._engine = create_sqlalchemy_engine(database_url)
        self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False)

    @property
    def db_path(self) -> str:
        return self._db_path

    @property
    def engine(self) -> Engine:
        return self._engine

    def init_orm_schema(self) -> None:
        """Create all 15 ORM tables if they do not exist."""
        Base.metadata.create_all(self._engine)

    @contextmanager
    def session(self) -> Iterator[Session]:
        sess = self._session_factory()
        try:
            yield sess
            sess.commit()
        except Exception:
            sess.rollback()
            raise
        finally:
            sess.close()

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        if self._db_path != ":memory:":
            conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
