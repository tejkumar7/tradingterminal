"""Unit tests for OrderManager: RiskApproval gate, idempotency, SAFE_MODE, PAPER & APPROVAL."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings, TradingMode
from app.logging_config import AuditJsonlLogger
from core.exceptions import DuplicateOrderError, KillSwitchActiveError, RiskVetoError, SafeModeError
from core.models import OrderStatus, PortfolioSnapshot, RiskApprovalRecord, Segment, Side, TradeSignal
from execution.order_manager import OrderManager
from market_data.kite_client import MockKiteService
from risk.kill_switch import KillSwitchManager
from risk.risk_engine import RiskEngine
from storage.database import DatabaseManager
from storage.migrations import run_migrations
from storage.repositories import TradingRepository


def _setup(tmp_path: Path, safe_mode: bool = True, mode: TradingMode = TradingMode.SEMI_AUTO):
    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'orders.db'}",
        jsonl_log_dir=tmp_path / "logs",
        safe_mode=safe_mode,
        trading_mode=mode,
    )
    db = DatabaseManager(settings.database_url)
    run_migrations(db)
    repo = TradingRepository(db)
    audit = AuditJsonlLogger(settings.jsonl_log_dir)
    kite = MockKiteService()
    ks = KillSwitchManager(repo, audit)
    risk = RiskEngine(settings, repo, audit)
    om = OrderManager(settings, repo, audit, ks, kite)
    return settings, repo, ks, risk, om


def _signal() -> TradeSignal:
    return TradeSignal(
        signal_id="sig_om_1",
        strategy="momentum_breakout",
        symbol="TCS",
        segment=Segment.NSE,
        side=Side.BUY,
        entry_price=3500.0,
        stop_loss=3450.0,
        target_price=3600.0,
        confidence=0.8,
        thesis="TCS breakout",
        sector="IT",
    )


def test_paper_order_executes_and_prevents_duplicates(tmp_path: Path) -> None:
    _, repo, _, risk, om = _setup(tmp_path)
    sig = _signal()
    snap = PortfolioSnapshot(account_equity=500000.0, available_margin=500000.0)
    approval = risk.evaluate(sig, snap, ignore_market_hours=True)
    order = om.submit_signal(sig, approval, mode=TradingMode.SEMI_AUTO, user_confirmed=True)
    assert order.status == OrderStatus.ORDER_EXECUTED
    assert len(repo.list_open_positions()) == 1

    with pytest.raises(DuplicateOrderError):
        om.submit_signal(sig, approval, mode=TradingMode.PAPER)


def test_safe_mode_blocks_live_orders(tmp_path: Path) -> None:
    _, _, _, risk, om = _setup(tmp_path, safe_mode=True, mode=TradingMode.LIVE)
    sig = _signal()
    snap = PortfolioSnapshot(account_equity=500000.0, available_margin=500000.0)
    approval = risk.evaluate(sig, snap, ignore_market_hours=True)
    with pytest.raises(SafeModeError):
        om.submit_signal(sig, approval, mode=TradingMode.LIVE)


def test_unapproved_risk_record_raises(tmp_path: Path) -> None:
    _, _, _, _, om = _setup(tmp_path)
    sig = _signal()
    vetoed = RiskApprovalRecord(
        approval_id="app1",
        signal_id=sig.signal_id,
        approved=False,
        approved_quantity=0,
        risk_amount_inr=0.0,
        position_notional_inr=0.0,
        reward_risk_ratio=2.0,
        reasons=["Daily loss limit breached"],
    )
    with pytest.raises(RiskVetoError):
        om.submit_signal(sig, vetoed)


def test_kill_switch_blocks_new_orders(tmp_path: Path) -> None:
    _, _, ks, risk, om = _setup(tmp_path)
    sig = _signal()
    snap = PortfolioSnapshot(account_equity=500000.0, available_margin=500000.0)
    approval = risk.evaluate(sig, snap, ignore_market_hours=True)
    ks.engage("Test emergency")
    with pytest.raises(KillSwitchActiveError):
        om.submit_signal(sig, approval)
