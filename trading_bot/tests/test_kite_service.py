"""Unit tests for MockKiteService and OrderReconciler."""

from __future__ import annotations

from pathlib import Path

from core.models import OrderRecord, OrderRequest, OrderStatus, ProductType, Segment, Side
from execution.order_reconciler import OrderReconciler
from market_data.kite_client import MockKiteService
from storage.database import DatabaseManager
from storage.migrations import run_migrations
from storage.repositories import TradingRepository


def test_mock_kite_place_and_reconcile(tmp_path: Path) -> None:
    db = DatabaseManager(f"sqlite:///{tmp_path / 'kite.db'}")
    run_migrations(db)
    repo = TradingRepository(db)
    kite = MockKiteService(initial_cash=500000.0)

    req = OrderRequest(
        idempotency_key="idem_1",
        signal_id="sig_1",
        approval_id="app_1",
        strategy="momentum_breakout",
        symbol="SBIN",
        exchange="NSE",
        segment=Segment.NSE,
        side=Side.BUY,
        quantity=50,
        price=800.0,
        stop_loss=780.0,
        product=ProductType.CNC,
        correlation_id="corr_1",
    )
    broker_id = kite.place_order(req)
    assert broker_id.startswith("MOCK_ORD_")

    repo.save_order(
        OrderRecord(
            order_id="ord_1",
            broker_order_id=broker_id,
            idempotency_key="idem_1",
            signal_id="sig_1",
            approval_id="app_1",
            strategy="momentum_breakout",
            symbol="SBIN",
            exchange="NSE",
            side=Side.BUY,
            quantity=50,
            price=800.0,
            stop_loss=780.0,
            product=ProductType.CNC,
            order_type=req.order_type,
            status=OrderStatus.ORDER_ACCEPTED,
            correlation_id="corr_1",
        )
    )

    reconciler = OrderReconciler(kite, repo)
    updates = reconciler.reconcile()
    assert len(updates) == 1
    assert "ORDER_EXECUTED" in updates[0]
