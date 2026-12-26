"""Tests for multi-segment architecture, locks, correlation caps, margin limits, rollover, costs, and debt analyzers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import build_container, create_app
from backtesting.costs import calculate_segment_charges, estimate_segment_tax_informational
from core.models import PortfolioSnapshot, Position, ProductType, Side, TradeSignal
from core.segments import (
    SEGMENT_UNLOCK_PHRASE,
    MarketSegment,
    SegmentManager,
    get_segment_clock_status,
)
from execution.rollover_manager import RolloverAndExpiryManager


def _cfg(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'seg.db'}",
        jsonl_log_dir=tmp_path / "logs",
        total_capital=50000.0,
        whitelisted_static_ip="49.37.181.159",
        kite_api_key="k",
        kite_access_token="t",
        max_single_stock_exposure_pct=100.0,
        max_sector_exposure_pct=100.0,
        max_strategy_exposure_pct=100.0,
    )


def test_default_segment_locks_and_not_enabled_on_account() -> None:
    mgr = SegmentManager(total_capital=50000.0)
    # Only EQUITY_CASH and ETF start unlocked
    assert mgr.get_state(MarketSegment.EQUITY_CASH).locked is False
    assert mgr.get_state(MarketSegment.ETF).locked is False
    for locked_seg in (MarketSegment.EQUITY_FNO, MarketSegment.COMMODITY, MarketSegment.CURRENCY, MarketSegment.DEBT):
        assert mgr.get_state(locked_seg).locked is True
        assert mgr.get_state(locked_seg).capital_cap_inr == 0.0

    # Account capability sync marks missing exchange as "Not enabled on account"
    mgr.sync_account_capabilities({"exchanges": ["NSE", "BSE"]}, {"equity": {}, "commodity": None})
    com_sum = mgr.segment_summary(MarketSegment.COMMODITY)
    assert com_sum["account_enabled"] is False
    assert com_sum["status"] == "Not enabled on account"

    # Unlock fails if not enabled on account
    try:
        mgr.unlock_segment(MarketSegment.COMMODITY, 1000.0, SEGMENT_UNLOCK_PHRASE, gate_passed=True)
        assert False, "Should block unlock when segment not enabled on account"
    except PermissionError:
        pass

    # Unlock succeeds for EQUITY_FNO when enabled + gate passed + phrase matched
    mgr.sync_account_capabilities({"exchanges": ["NSE", "BSE", "NFO"]}, {"equity": {}})
    res = mgr.unlock_segment(MarketSegment.EQUITY_FNO, 5000.0, SEGMENT_UNLOCK_PHRASE, gate_passed=True)
    assert res["locked"] is False
    assert res["capital_cap_inr"] == 5000.0
    assert res["auto_trading_enabled"] is False  # separate toggle


def test_per_segment_sessions_and_clocks() -> None:
    ist = ZoneInfo("Asia/Kolkata")
    # 20:00 IST on Thursday: EQUITY_CASH closed, COMMODITY (MCX 09:00-23:30) OPEN
    eve = datetime(2026, 11, 26, 20, 0, tzinfo=ist)
    assert get_segment_clock_status(MarketSegment.EQUITY_CASH, now=eve)["is_open"] is False
    assert get_segment_clock_status(MarketSegment.COMMODITY, now=eve)["is_open"] is True
    assert get_segment_clock_status(MarketSegment.CURRENCY, now=eve)["is_open"] is False


def test_cross_segment_gold_correlation_margin_cap_and_currency_rbi_block(tmp_path: Path) -> None:
    c = build_container(settings=_cfg(tmp_path), use_mocks=True)
    # Unlock COMMODITY & CURRENCY in segment manager for risk testing
    c.segments._states[MarketSegment.COMMODITY].locked = False
    c.segments._states[MarketSegment.CURRENCY].locked = False

    snap = PortfolioSnapshot(
        account_equity=50000.0,
        available_margin=50000.0,
        open_positions=[
            Position(position_id="pos-gold-1", symbol="GOLDBEES", side=Side.BUY, quantity=10, entry_price=100.0, current_price=100.0, stop_loss=95.0, product=ProductType.CNC, strategy="e1_etf_rotation")
        ],
    )
    # Opposing short on MCX GOLDM blocked by cross-segment GOLD correlation rule
    gold_short = TradeSignal(
        signal_id="g1", symbol="GOLDM", strategy="m1_commodity_trend", side=Side.SELL,
        product=ProductType.MIS, entry_price=75000.0, stop_loss=76000.0, target_price=73000.0,
        confidence=0.7, sector="COMMODITY", thesis="Test opposing gold",
        metadata={"market_segment": "COMMODITY"},
    )
    ap_gold = c.risk_engine.evaluate(gold_short, snap, ignore_market_hours=True)
    assert ap_gold.approved is False
    assert any("GOLD" in r for r in ap_gold.reasons)

    # Margin-after-trade exceeding 40% cap blocked
    high_margin_sig = TradeSignal(
        signal_id="m1", symbol="TATASTEEL", strategy="s1_orb", side=Side.BUY,
        product=ProductType.MIS, entry_price=150.0, stop_loss=148.0, target_price=155.0,
        confidence=0.75, sector="METALS", thesis="Margin cap test",
        metadata={"broker_margin_required": 25000.0},
    )
    ap_margin = c.risk_engine.evaluate(high_margin_sig, PortfolioSnapshot(account_equity=50000.0, available_margin=50000.0), ignore_market_hours=True)
    assert ap_margin.approved is False
    assert any("margin utilization" in r.lower() for r in ap_margin.reasons)

    # Cross-currency pair EURUSD blocked without RBI attestation
    cross_fx = TradeSignal(
        signal_id="fx1", symbol="EURUSD", strategy="c1_usdinr_trend", side=Side.BUY,
        product=ProductType.MIS, entry_price=1.08, stop_loss=1.07, target_price=1.10,
        confidence=0.7, sector="CURRENCY", thesis="Cross fx test",
        metadata={"market_segment": "CURRENCY"},
    )
    ap_fx = c.risk_engine.evaluate(cross_fx, PortfolioSnapshot(account_equity=50000.0, available_margin=50000.0), ignore_market_hours=True)
    assert ap_fx.approved is False
    assert any("RBI" in r for r in ap_fx.reasons)


def test_rollover_ban_mwpl_freeze_qty_and_segment_costs() -> None:
    rm = RolloverAndExpiryManager(mwpl_block_pct=80.0)
    rm.update_ban_list(["SAIL"], {"SAIL": 92.0, "PNB": 82.0, "SBIN": 45.0})
    assert rm.check_entry_allowed("SAIL")[0] is False
    assert rm.check_entry_allowed("PNB")[0] is False
    assert rm.check_entry_allowed("SBIN")[0] is True
    assert rm.slice_by_freeze_qty("NIFTY", 4000) == [1800, 1800, 400]
    assert rm.should_force_exit_expiry(1, is_physical_delivery=False)[0] is True

    # Segment cost & tax models
    c_fno = calculate_segment_charges(100000.0, is_buy=False, segment="EQUITY_FNO", is_option=True, is_exercised=True)
    c_mcx = calculate_segment_charges(100000.0, is_buy=False, segment="COMMODITY")
    c_cds = calculate_segment_charges(100000.0, is_buy=False, segment="CURRENCY")
    assert c_fno.stt > 0 and c_mcx.stt > 0 and c_cds.stt == 0.0
    assert estimate_segment_tax_informational(1000.0, "COMMODITY")["category"] == "NON_SPECULATIVE_BUSINESS_INCOME"


def test_debt_analyzers_and_segment_endpoints(tmp_path: Path) -> None:
    c = build_container(settings=_cfg(tmp_path), use_mocks=True)
    client = TestClient(create_app(c))

    segs = client.get("/segments/status").json()
    assert len(segs["segments"]) == 6

    debt = client.get("/debt/analytics").json()
    assert debt["ladder"]["auto_execution"] is False
    assert debt["sgb"]["auto_execution"] is False
    assert debt["sgb"]["correlation_group"] == "GOLD"
    assert debt["cash_sweep"]["symbol"] == "LIQUIDBEES"

    # DEBT cannot enable auto-trading
    resp_debt_auto = client.post("/segments/toggle-auto", json={"segment": "DEBT", "enabled": True})
    assert resp_debt_auto.status_code == 403


def test_commodity_pipeline_scan_and_mcx_instruments(tmp_path) -> None:
    from app.main import build_container
    from app.config import Settings
    from core.segments import SEGMENT_UNLOCK_PHRASE
    from market_data.kite_client import MockKiteService

    cfg = Settings(
        total_capital=50000.0,
        database_url=f"sqlite:///{tmp_path / 'comm_test.db'}",
    )
    ctx = build_container(cfg)
    ctx.kite = MockKiteService()
    ctx.scanner._kite = ctx.kite
    added = ctx.instruments.sync_from_kite_rows(
        [
            {
                "instrument_token": 99887766,
                "tradingsymbol": "GOLDM26DECFUT",
                "exchange": "MCX",
                "segment": "MCX-FUT",
                "name": "GOLDM",
                "lot_size": 1,
                "tick_size": 1.0,
                "instrument_type": "FUT",
            }
        ]
    )
    assert added == 1
    assert len(ctx.instruments.list_by_exchange("MCX")) == 1

    # Mock quote for MCX contract
    ctx.kite._quotes["MCX:GOLDM26DECFUT"] = {"last_price": 76500.0}
    ctx.segments.sync_account_capabilities(
        {"exchanges": ["NSE", "BSE", "MCX"]},
        {"equity": {"available": {"cash": 50000.0}}, "commodity": {"available": {"cash": 50000.0}}},
    )
    ctx.segments.unlock_segment(MarketSegment.COMMODITY, 10000.0, SEGMENT_UNLOCK_PHRASE, gate_passed=True)
    ctx.scanner.scan_once(ignore_market_hours=True)

    snap = ctx.pipeline.snapshot()
    comm_items = [it for it in snap["items"] if it.get("segment") == "COMMODITY"]
    assert len(comm_items) >= 1
    assert any(it["symbol"] == "GOLDM26DECFUT" for it in comm_items)


def test_segment_scan_only_toggle_and_editable_risk_limits(tmp_path: Path) -> None:
    app = create_app(build_container(_cfg(tmp_path)))
    client = TestClient(app)

    # Account has MCX enabled -> can turn COMMODITY scan ON without unlocking auto-trading
    ctx = app.state.container
    ctx.segments.sync_account_capabilities(
        {"exchanges": ["NSE", "BSE", "MCX"]},
        {"equity": {"available": {"cash": 50000.0}}, "commodity": {"available": {"cash": 50000.0}}},
    )
    r_scan = client.post("/segments/toggle-scan", json={"segment": "COMMODITY", "enabled": True})
    assert r_scan.status_code == 200
    assert r_scan.json()["status"] == "SCAN_ONLY"
    assert r_scan.json()["scan_enabled"] is True
    assert r_scan.json()["auto_trading_enabled"] is False

    # Auto-trading remains blocked while locked
    r_auto = client.post("/segments/toggle-auto", json={"segment": "COMMODITY", "enabled": True})
    assert r_auto.status_code == 403

    # Risk limits editable from UI/API
    r_upd = client.post(
        "/risk/limits",
        json={
            "risk_per_trade_pct": 1.0,
            "daily_max_loss_pct": 2.5,
            "weekly_max_loss_pct": 6.0,
            "max_open_positions": 8,
            "max_trades_per_day": 20,
            "min_reward_risk_ratio": 2.0,
        },
    )
    assert r_upd.status_code == 200
    assert r_upd.json()["risk_per_trade_pct"] == 1.0
    assert ctx.settings.max_trades_per_day == 20
    assert client.get("/risk/limits").json()["min_reward_risk_ratio"] == 2.0
