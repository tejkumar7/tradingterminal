"""Unit tests for deterministic RiskEngine, position sizing, and exposure limits."""

from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.logging_config import AuditJsonlLogger
from core.models import OrderType, PortfolioSnapshot, Position, ProductType, Segment, Side, TradeSignal
from risk.risk_engine import RiskEngine
from storage.database import DatabaseManager
from storage.migrations import run_migrations
from storage.repositories import TradingRepository


def _build_engine(tmp_path: Path) -> RiskEngine:
    settings = Settings(_env_file=None, database_url=f"sqlite:///{tmp_path / 'test.db'}", jsonl_log_dir=tmp_path / "logs")
    db = DatabaseManager(settings.database_url)
    run_migrations(db)
    repo = TradingRepository(db)
    audit = AuditJsonlLogger(settings.jsonl_log_dir)
    return RiskEngine(settings, repo, audit)


def _sample_signal(
    entry: float = 1000.0,
    stop: float = 980.0,
    target: float = 1040.0,
    order_type: OrderType = OrderType.LIMIT,
) -> TradeSignal:
    return TradeSignal(
        signal_id="sig_001",
        strategy="momentum_breakout",
        symbol="RELIANCE",
        segment=Segment.NSE,
        side=Side.BUY,
        entry_price=entry,
        stop_loss=stop,
        target_price=target,
        product=ProductType.CNC,
        order_type=order_type,
        confidence=0.8,
        thesis="Breakout above 20-bar high",
        sector="ENERGY",
    )


def test_risk_engine_approves_valid_signal(tmp_path: Path) -> None:
    engine = _build_engine(tmp_path)
    portfolio = PortfolioSnapshot(account_equity=500000.0, available_margin=500000.0)
    record = engine.evaluate(_sample_signal(), portfolio, ignore_market_hours=True)
    assert record.approved is True
    # 0.5% of 500,000 = 2,500; stop distance = 20 -> 125 shares, capped by 15% (75,000 / 1,000 = 75 shares)
    assert record.approved_quantity == 75


def test_risk_engine_vetoes_daily_loss_breach(tmp_path: Path) -> None:
    engine = _build_engine(tmp_path)
    portfolio = PortfolioSnapshot(
        account_equity=500000.0,
        available_margin=500000.0,
        realized_pnl_today=-8000.0,
    )
    record = engine.evaluate(_sample_signal(), portfolio, ignore_market_hours=True)
    assert record.approved is False
    assert any("Daily loss limit" in r for r in record.reasons)


def test_risk_engine_vetoes_market_order_by_default(tmp_path: Path) -> None:
    engine = _build_engine(tmp_path)
    portfolio = PortfolioSnapshot(account_equity=500000.0, available_margin=500000.0)
    record = engine.evaluate(_sample_signal(order_type=OrderType.MARKET), portfolio, ignore_market_hours=True)
    assert record.approved is False
    assert any("MARKET orders are disabled" in r for r in record.reasons)


def test_risk_engine_vetoes_kill_switch_and_conflicting_position(tmp_path: Path) -> None:
    engine = _build_engine(tmp_path)
    pos = Position(
        position_id="pos1",
        symbol="RELIANCE",
        sector="ENERGY",
        strategy="momentum_breakout",
        side=Side.BUY,
        quantity=10,
        entry_price=1000.0,
        current_price=1010.0,
        stop_loss=980.0,
    )
    portfolio = PortfolioSnapshot(
        account_equity=500000.0,
        available_margin=490000.0,
        open_positions=[pos],
        kill_switch_active=True,
    )
    record = engine.evaluate(_sample_signal(), portfolio, ignore_market_hours=True)
    assert record.approved is False
    assert any("Kill switch" in r for r in record.reasons)
    assert any("conflicts" in r for r in record.reasons)
