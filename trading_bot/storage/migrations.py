"""Idempotent SQLite schema migrations."""

from __future__ import annotations

from typing import List, Tuple

from storage.database import DatabaseManager

MIGRATIONS: List[Tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS signals (
            signal_id TEXT PRIMARY KEY,
            strategy TEXT NOT NULL,
            symbol TEXT NOT NULL,
            exchange TEXT NOT NULL,
            segment TEXT NOT NULL,
            side TEXT NOT NULL,
            entry_price REAL NOT NULL,
            stop_loss REAL NOT NULL,
            target_price REAL NOT NULL,
            product TEXT NOT NULL,
            order_type TEXT NOT NULL,
            confidence REAL NOT NULL,
            thesis TEXT NOT NULL,
            status TEXT NOT NULL,
            sector TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS risk_approvals (
            approval_id TEXT PRIMARY KEY,
            signal_id TEXT NOT NULL,
            approved INTEGER NOT NULL,
            approved_quantity INTEGER NOT NULL,
            risk_amount_inr REAL NOT NULL,
            position_notional_inr REAL NOT NULL,
            reward_risk_ratio REAL NOT NULL,
            reasons_json TEXT NOT NULL,
            checks_passed_json TEXT NOT NULL,
            evaluated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            broker_order_id TEXT,
            idempotency_key TEXT UNIQUE NOT NULL,
            signal_id TEXT NOT NULL,
            approval_id TEXT NOT NULL,
            strategy TEXT NOT NULL,
            symbol TEXT NOT NULL,
            exchange TEXT NOT NULL,
            side TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            filled_quantity INTEGER NOT NULL DEFAULT 0,
            price REAL,
            average_price REAL,
            stop_loss REAL NOT NULL,
            product TEXT NOT NULL,
            order_type TEXT NOT NULL,
            status TEXT NOT NULL,
            mode TEXT NOT NULL,
            rejection_reason TEXT,
            correlation_id TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS positions (
            position_id TEXT PRIMARY KEY,
            symbol TEXT NOT NULL,
            exchange TEXT NOT NULL,
            sector TEXT NOT NULL,
            strategy TEXT NOT NULL,
            side TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            entry_price REAL NOT NULL,
            current_price REAL NOT NULL,
            stop_loss REAL NOT NULL,
            target_price REAL,
            trailing_stop REAL,
            product TEXT NOT NULL,
            mode TEXT NOT NULL,
            is_open INTEGER NOT NULL DEFAULT 1,
            realized_pnl REAL NOT NULL DEFAULT 0.0,
            opened_at TEXT NOT NULL,
            closed_at TEXT
        );

        CREATE TABLE IF NOT EXISTS news_items (
            news_id TEXT PRIMARY KEY,
            source TEXT NOT NULL,
            title TEXT NOT NULL,
            url TEXT NOT NULL,
            published_at TEXT NOT NULL,
            language TEXT NOT NULL,
            symbols_json TEXT NOT NULL,
            relevance_score REAL NOT NULL,
            raw_text TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS gemini_analyses (
            cache_key TEXT PRIMARY KEY,
            news_id TEXT NOT NULL,
            prompt_version TEXT NOT NULL,
            model TEXT NOT NULL,
            analysis_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS backtest_runs (
            run_id TEXT PRIMARY KEY,
            strategy TEXT NOT NULL,
            config_json TEXT NOT NULL,
            metrics_json TEXT NOT NULL,
            equity_curve_json TEXT NOT NULL,
            disclaimer TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_type TEXT NOT NULL,
            correlation_id TEXT,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        """,
    ),
]


def run_migrations(db: DatabaseManager) -> None:
    """Apply all pending SQL migrations."""
    with db.connection() as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations "
            "(version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP);"
        )
        rows = conn.execute("SELECT version FROM schema_migrations;").fetchall()
        applied = {int(r["version"]) for r in rows}
        for version, sql in MIGRATIONS:
            if version not in applied:
                conn.executescript(sql)
                conn.execute("INSERT INTO schema_migrations (version) VALUES (?);", (version,))
