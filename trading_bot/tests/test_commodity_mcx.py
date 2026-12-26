"""Comprehensive tests for MCX Commodity (COMMODITY) rules, strategies M1-M9, risk, and endpoints."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi.testclient import TestClient

from app.config import Settings
from app.logging_config import AuditJsonlLogger
from app.main import build_container, create_app
from core.commodity_rules import (
    CommodityEvent,
    CommodityEventCalendar,
    build_roll_adjusted_series,
    check_limit_locked,
    compute_global_mcx_basis,
    detect_commodity_regime,
    get_mcx_contract_spec,
    select_most_liquid_contract,
)
from core.models import Candle, PortfolioSnapshot, Position, ProductType, Side, TradeSignal
from core.segments import MarketSegment, SegmentManager
from strategies.base import StrategyContext
from strategies.commodity_strategies import (
    M5CommodityRangeMr,
    M7CarryTermStructureAnalyzer,
    M8SeasonalityAnalyzer,
    M9CommodityDefinedRiskOptions,
)


def _cfg(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'comm.db'}",
        jsonl_log_dir=tmp_path / "logs",
        total_capital=100_000.0,
        whitelisted_static_ip="49.37.181.159",
        kite_api_key="k",
        kite_access_token="t",
        max_single_stock_exposure_pct=100.0,
        max_sector_exposure_pct=100.0,
        max_strategy_exposure_pct=100.0,
    )


def _candles(n: int = 40, base: float = 75000.0, step: float = 50.0) -> list[Candle]:
    t0 = datetime(2026, 1, 1, 9, 15, tzinfo=ZoneInfo("Asia/Kolkata"))
    out = []
    for i in range(n):
        c = base + i * step
        out.append(Candle(timestamp=t0 + timedelta(days=i), open=c - 20, high=c + 40, low=c - 40, close=c, volume=1000))
    return out


def test_commodity_contract_specs_liquidity_limit_lock_and_roll_series() -> None:
    assert SegmentManager().get_state(MarketSegment.COMMODITY).locked is True
    ng = get_mcx_contract_spec("NATGASMINI26DECFUT")
    assert ng.default_disabled is True
    assert ng.risk_scale == 0.5
    agri = get_mcx_contract_spec("MENTHAOIL26DECFUT")
    assert agri.session_close == "17:00"

    best = select_most_liquid_contract(
        [
            {"tradingsymbol": "GOLDM26NOVFUT", "days_to_expiry": 3, "tender_period_days": 5, "volume": 5000, "oi": 2000},
            {"tradingsymbol": "GOLDM26DECFUT", "days_to_expiry": 25, "tender_period_days": 5, "volume": 4000, "oi": 3000},
            {"tradingsymbol": "GOLDM27FEBFUT", "days_to_expiry": 80, "tender_period_days": 5, "volume": 5, "oi": 1},
        ]
    )
    assert best is not None and best["tradingsymbol"] == "GOLDM26DECFUT"

    locked, _ = check_limit_locked(78000.0, upper_circuit=78010.0, lower_circuit=72000.0)
    assert locked is True

    front = _candles(10, base=70000.0, step=10.0)
    nxt = _candles(10, base=70500.0, step=10.0)
    adj, doc = build_roll_adjusted_series(front, nxt, roll_index=5)
    assert "BACKWARD_PANAMA" in doc
    assert adj[4].close == front[4].close + 500.0
    assert adj[5].close == nxt[5].close


def test_commodity_global_basis_event_calendar_and_regime() -> None:
    basis = compute_global_mcx_basis("GOLDM", mcx_price=85000.0, global_usd_price=2700.0, usdinr_rate=84.5)
    assert basis["secondary_feed_label"] == "DELAYED"
    assert basis["basis_warning"] is True

    cal = CommodityEventCalendar()
    now = datetime(2026, 5, 1, 18, 0, tzinfo=ZoneInfo("Asia/Kolkata"))
    cal.set_events([CommodityEvent("e1", "EIA Petroleum", "EIA_PETROLEUM", now + timedelta(minutes=10), "HIGH")], updated_at=now)
    ev = cal.check_event_window(now=now)
    assert ev["entries_paused"] is True

    # Missing/stale calendar triggers conservative fallback
    cal_stale = CommodityEventCalendar(events=[])
    assert cal_stale.check_event_window(now=now)["entries_paused"] is True

    # Regime disables M5 in TREND
    trend_candles = _candles(40, base=70000.0, step=400.0)
    reg, _ = detect_commodity_regime(trend_candles)
    assert reg in ("TREND", "HIGH_VOLATILITY")
    m5 = M5CommodityRangeMr()
    assert m5.generate_signal(StrategyContext(symbol="GOLDM", sector="COMMODITY", candles=trend_candles, extra={"commodity_unlocked": True})) is None


def test_commodity_risk_rules_natural_gas_one_lot_margin_and_m9_hedged(tmp_path: Path) -> None:
    ctx = build_container(_cfg(tmp_path))
    ctx.segments.sync_account_capabilities({"exchanges": ["NSE", "MCX"]}, {"equity": {}, "commodity": {}})
    ctx.segments.unlock_segment(MarketSegment.COMMODITY, 50_000.0, "I UNDERSTAND DERIVATIVES AND COMMODITIES ARE LEVERAGED", gate_passed=True)
    re = ctx.risk_engine

    port = PortfolioSnapshot(
        account_equity=100_000.0,
        available_margin=100_000.0,
        open_positions=[Position(position_id="p1", symbol="GOLDBEES", strategy="e1_etf_rotation", side=Side.BUY, quantity=100, entry_price=200.0, average_price=200.0, current_price=200.0, last_price=200.0, stop_loss=190.0)],
    )
    # 1) Gold correlation cap exceeded (GOLDBEES + GOLDM)
    sig_gold = TradeSignal(
        signal_id="cg1", symbol="GOLDM26DECFUT", strategy="m1_commodity_trend", side=Side.BUY,
        product=ProductType.MIS, lot_size=10, entry_price=75000.0, stop_loss=74500.0, target_price=76500.0,
        confidence=0.7, thesis="MCX gold test", invalidation="stop",
        metadata={"market_segment": "COMMODITY", "group_exposure_cap_pct": 25.0},
    )
    res_gold = re.evaluate(sig_gold, port, ignore_market_hours=True)
    assert res_gold.approved is False
    assert any("Group exposure cap" in r or "One lot risk" in r for r in res_gold.reasons)

    # 2) Natural Gas blocked by default + Limit-locked + Event paused + Tender period + Margin cap
    sig_ng = TradeSignal(
        signal_id="ng1", symbol="NATGASMINI26DECFUT", strategy="m1_commodity_trend", side=Side.BUY,
        product=ProductType.MIS, lot_size=250, entry_price=220.0, stop_loss=210.0, target_price=245.0,
        confidence=0.7, thesis="MCX natgas test", invalidation="stop",
        metadata={
            "market_segment": "COMMODITY", "limit_locked": True, "event_paused": True,
            "days_to_expiry": 1, "required_margin_inr": 25000.0, "commodity_margin_cap_inr": 10000.0,
        },
    )
    res_ng = re.evaluate(sig_ng, PortfolioSnapshot(account_equity=100_000.0, available_margin=100_000.0), ignore_market_hours=True)
    assert res_ng.approved is False
    assert any("disabled by default" in r for r in res_ng.reasons)
    assert any("circuit limit" in r for r in res_ng.reasons)
    assert any("scheduled high-impact event" in r for r in res_ng.reasons)
    assert any("margin cap" in r for r in res_ng.reasons)

    # 3) M7, M8 analyzers & M9 defined-risk options (expiry week blocked, hedged vertical allowed)
    assert M7CarryTermStructureAnalyzer().analyze_curve("GOLDM", [])["sufficient_data"] is False
    assert M8SeasonalityAnalyzer().analyze_seasonality("CRUDEOILM", [])["evidence_grade"] == "WEAK_EVIDENCE"
    m9 = M9CommodityDefinedRiskOptions()
    assert m9.build_vertical_spread("GOLDM", 75000, 76000, 400, 10, days_to_expiry=5)["approved"] is False
    ok_spread = m9.build_vertical_spread("GOLDM", 75000, 76000, 400, 10, days_to_expiry=14)
    assert ok_spread["approved"] is True
    assert ok_spread["max_loss_inr"] == 4000.0


def test_commodity_overview_endpoint(tmp_path: Path) -> None:
    app = create_app(build_container(_cfg(tmp_path)))
    client = TestClient(app)
    r = client.get("/commodity/overview")
    assert r.status_code == 200
    d = r.json()
    assert "DST" in d["dst_note"]
    assert len(d["contracts"]) == 5
    assert d["analyzers"]["m7_carry"]["auto_execution"] is False
