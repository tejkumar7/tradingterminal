"""Unit tests for Phase 2: Kite auth/expiry, static-IP check, and full reconciliation."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from core.models import Position, ProductType, Side
from core.utils import IST
from execution.order_reconciler import OrderReconciler
from market_data.kite_auth import check_static_ip_status, compute_next_kite_expiry, get_token_status
from market_data.kite_client import MockKiteService
from storage.database import DatabaseManager
from storage.migrations import run_migrations
from storage.repositories import TradingRepository


def test_kite_token_expiry_before_and_after_6am_ist() -> None:
    morning_early = datetime(2026, 11, 25, 5, 30, tzinfo=IST)
    exp_early = compute_next_kite_expiry(morning_early)
    assert exp_early.day == 25 and exp_early.hour == 6

    afternoon = datetime(2026, 11, 25, 13, 15, tzinfo=IST)
    exp_afternoon = compute_next_kite_expiry(afternoon)
    assert exp_afternoon.day == 26 and exp_afternoon.hour == 6

    status = get_token_status("tok_123", user_id="EJC686", reference=afternoon)
    assert status.has_token is True
    assert status.is_expired is False
    assert status.seconds_remaining > 0


def test_static_ip_check_blocks_full_auto_on_mismatch() -> None:
    missing = check_static_ip_status("", detected_ip="1.2.3.4")
    assert missing.full_auto_allowed is False

    mismatch = check_static_ip_status("10.20.30.40", detected_ip="1.2.3.4")
    assert mismatch.is_matched is False
    assert mismatch.full_auto_allowed is False

    matched = check_static_ip_status("1.2.3.4", detected_ip="1.2.3.4")
    assert matched.is_matched is True
    assert matched.full_auto_allowed is True


def test_full_reconciliation_detects_position_mismatch(tmp_path: Path) -> None:
    db = DatabaseManager(f"sqlite:///{tmp_path / 'rec.db'}")
    run_migrations(db)
    repo = TradingRepository(db)
    kite = MockKiteService(initial_cash=250000.0)

    reconciler = OrderReconciler(kite, repo)
    clean_rep = reconciler.reconcile_full()
    assert clean_rep.clean is True
    assert clean_rep.available_cash_inr == 250000.0

    # Add a local open position not present in broker net positions
    repo.save_position(
        Position(
            position_id="p1",
            symbol="INFY",
            strategy="s2_rs_swing",
            side=Side.BUY,
            quantity=10,
            entry_price=1500.0,
            current_price=1510.0,
            stop_loss=1470.0,
            product=ProductType.CNC,
        )
    )
    dirty_rep = reconciler.reconcile_full()
    assert dirty_rep.clean is False
    assert any("INFY" in m for m in dirty_rep.mismatches)
