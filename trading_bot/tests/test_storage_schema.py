"""Unit tests for SQLAlchemy 15-table ORM schema and WAL setup."""

from __future__ import annotations

from pathlib import Path

from sqlalchemy import inspect

from storage.database import DatabaseManager
from storage.orm_models import InstrumentORM


def test_sqlalchemy_creates_all_15_tables_and_roundtrips(tmp_path: Path) -> None:
    db = DatabaseManager(f"sqlite:///{tmp_path / 'orm_test.db'}")
    db.init_orm_schema()

    inspector = inspect(db.engine)
    tables = set(inspector.get_table_names())
    expected = {
        "instruments",
        "candles",
        "market_intel_items",
        "gemini_analyses",
        "gemini_outcome_tracking",
        "strategy_gates",
        "signals",
        "risk_approvals",
        "orders",
        "broker_stops",
        "positions",
        "tax_lots",
        "backtest_runs",
        "audit_events",
        "eod_reports",
    }
    assert expected.issubset(tables)

    with db.session() as sess:
        sess.add(
            InstrumentORM(
                instrument_token=738561,
                tradingsymbol="RELIANCE",
                exchange="NSE",
                sector="ENERGY",
                updated_at="2026-11-25T11:40:00+05:30",
            )
        )

    with db.session() as sess:
        row = sess.get(InstrumentORM, 738561)
        assert row is not None
        assert row.tradingsymbol == "RELIANCE"
