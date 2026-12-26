"""Tests for Compliance module, S10-S13, locked F1-F3, Anti-Pitfall engine, and Edge-Decay monitor."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings, TradingMode
from app.main import build_container, create_app
from backtesting.anti_pitfall import EdgeDecayMonitor, TrialRegistry, evaluate_anti_pitfall
from compliance.compliance_manager import scan_ui_for_banned_phrases
from core.models import PortfolioSnapshot, ProductType, Segment, Side, TradeSignal
from execution.order_manager import OrderRateQueue
from market_data.historical_data import generate_synthetic_candles
from strategies.advanced_strategies import (
    FactorCandidate,
    S12PositionalFactorRotation,
    S13TrendEnsemble,
    compute_pair_cointegration,
)
from strategies.base import StrategyContext
from strategies.fno_strategies import (
    FNO_CONFIRMATION_PHRASE,
    F2DefinedRiskOptions,
    F3CashFuturesArbitrageAnalyzer,
    FnoLockManager,
)


def _cfg(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'comp.db'}",
        jsonl_log_dir=tmp_path / "logs",
        total_capital=50000.0,
        whitelisted_static_ip="49.37.181.159",
        kite_api_key="k",
        kite_access_token="t",
        max_orders_per_sec=3,
        max_single_stock_exposure_pct=100.0,
        max_sector_exposure_pct=100.0,
        max_strategy_exposure_pct=100.0,
    )


def test_rate_cap_enforcement_under_burst() -> None:
    q = OrderRateQueue(max_ops=3)
    t0 = time.monotonic()
    for _ in range(4):
        q.acquire()
    elapsed = time.monotonic() - t0
    assert q.queued_waits >= 1
    assert elapsed >= 0.85


def test_audit_log_append_only_export_and_banned_phrases(tmp_path: Path) -> None:
    c = build_container(settings=_cfg(tmp_path), use_mocks=True)
    client = TestClient(create_app(c))

    c.audit.log_event("SIGNAL_GENERATED", {"symbol": "TATASTEEL"}, correlation_id="corr-1")
    chk = client.get("/compliance/checklist").json()
    assert len(chk["items"]) == 8

    ks = client.post("/compliance/kill-switch/test").json()
    assert ks["passed"] is True

    csv_resp = client.get("/compliance/audit/export?format=csv")
    assert csv_resp.status_code == 200
    assert "corr-1" in csv_resp.text

    json_resp = client.get("/compliance/audit/export?format=json")
    assert json_resp.status_code == 200
    assert "SIGNAL_GENERATED" in json_resp.text

    ui_html = Path("/Users/tejkumar/TRADINGBOT/trading_bot/terminal_ui/index.html").read_text(encoding="utf-8")
    assert scan_ui_for_banned_phrases(ui_html) == []


def test_pairs_cointegration_break_and_leg_failure_unwind(tmp_path: Path) -> None:
    # Diverging series => cointegration broken
    pa = [100.0 + i * 1.5 for i in range(50)]
    pb = [100.0 - i * 0.8 for i in range(50)]
    st = compute_pair_cointegration("HDFCBANK", "ICICIBANK", "BANKING", pa, pb)
    assert st.cointegrated is False

    # Leg 2 failure triggers unwind of Leg 1
    c = build_container(settings=_cfg(tmp_path), use_mocks=True)
    snap = PortfolioSnapshot(account_equity=50000.0, available_margin=50000.0)
    s1 = TradeSignal(
        signal_id="p1", symbol="HDFCBANK", strategy="s10_pairs_rv", side=Side.BUY,
        product=ProductType.MIS, entry_price=1500.0, stop_loss=1470.0, target_price=1545.0,
        confidence=0.75, sector="BANKING", thesis="Pairs leg 1",
    )
    s2 = TradeSignal(
        signal_id="p2", symbol="ICICIBANK", strategy="s10_pairs_rv", side=Side.SELL,
        product=ProductType.MIS, entry_price=1200.0, stop_loss=1225.0, target_price=1160.0,
        confidence=0.75, sector="BANKING", thesis="Pairs leg 2",
    )
    a1 = c.risk_engine.evaluate(s1, snap, ignore_market_hours=True)
    a2 = c.risk_engine.evaluate(s2, snap, ignore_market_hours=True)
    assert a1.approved and a2.approved

    # Force leg 2 to fail by triggering duplicate idempotency on same symbol or mocking place_order
    orig_place = c.kite.place_order
    calls = {"n": 0}
    def _fail_second(req):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("Leg 2 margin shortfall")
        return orig_place(req)
    c.kite.place_order = _fail_second  # type: ignore

    rec1, rec2, unwound = c.order_manager.execute_pair_legs(s1, a1, s2, a2, mode=TradingMode.FULL_AUTO)
    assert rec1 is not None
    assert rec2 is None
    assert unwound is True


def test_mis_only_for_cash_shorts_and_naked_option_blocked(tmp_path: Path) -> None:
    c = build_container(settings=_cfg(tmp_path), use_mocks=True)
    snap = PortfolioSnapshot(account_equity=50000.0, available_margin=50000.0)

    # Delivery shorting (CNC SELL without holding) must be BLOCKED
    cnc_short = TradeSignal(
        signal_id="cs1", symbol="TATASTEEL", strategy="s1_orb", side=Side.SELL,
        product=ProductType.CNC, entry_price=160.0, stop_loss=164.0, target_price=150.0,
        confidence=0.7, sector="METALS", thesis="CNC short test",
    )
    ap_cnc = c.risk_engine.evaluate(cnc_short, snap, ignore_market_hours=True)
    assert ap_cnc.approved is False
    assert any("Delivery shorting" in r for r in ap_cnc.reasons)

    # MIS SELL is allowed
    mis_short = TradeSignal(
        signal_id="ms1", symbol="TATASTEEL", strategy="s1_orb", side=Side.SELL,
        product=ProductType.MIS, entry_price=160.0, stop_loss=164.0, target_price=150.0,
        confidence=0.7, sector="METALS", thesis="MIS short test",
    )
    ap_mis = c.risk_engine.evaluate(mis_short, snap, ignore_market_hours=True)
    assert ap_mis.approved is True

    # Naked short option leg BLOCKED
    f2 = F2DefinedRiskOptions()
    sig_naked, msg_naked = f2.build_spread_signal(
        "NIFTY",
        [{"side": "SELL", "strike": 25800, "premium": 120.0, "lot_size": 25}],
        fno_unlocked=True,
    )
    assert sig_naked is None
    assert "Naked option selling" in msg_naked

    # Hedged vertical spread ALLOWED in F2 builder
    sig_spread, msg_spread = f2.build_spread_signal(
        "NIFTY",
        [
            {"side": "SELL", "strike": 25800, "premium": 120.0, "lot_size": 25},
            {"side": "BUY", "strike": 26000, "premium": 50.0, "lot_size": 25},
        ],
        fno_unlocked=True,
    )
    assert sig_spread is not None and msg_spread == "OK"


def test_factor_rebalance_and_fno_locked_by_default() -> None:
    s12 = S12PositionalFactorRotation(max_turnover_pct=50.0, min_net_benefit_pct=1.0)
    plan = s12.build_rebalance_plan(
        candidates=[
            FactorCandidate("TCS", 3900.0, 0.25, 45.0, 0.05, 0.18, 30, holding_days=400),
            FactorCandidate("INFY", 1800.0, 0.20, 32.0, 0.08, 0.20, 150, holding_days=45),
        ],
        current_holdings=[],
        capital_inr=50000.0,
        top_n=2,
    )
    assert plan["approved"] is True
    assert plan["rebalance"][0]["tax_regime"] == "LTCG_12.5%"
    assert plan["rebalance"][1]["fundamentals_status"] == "STALE"

    lock = FnoLockManager()
    assert lock.unlocked is False
    try:
        lock.unlock("wrong phrase", fno_gate_passed=True)
        assert False, "Should have raised PermissionError"
    except PermissionError:
        pass
    st = lock.unlock(FNO_CONFIRMATION_PHRASE, fno_gate_passed=True)
    assert st["unlocked"] is True

    arb = F3CashFuturesArbitrageAnalyzer().analyze_basis("RELIANCE", 1280.0, 1288.0, 250, 20, 500.0)
    assert arb["auto_execution"] is False
    assert arb["economical"] is False


def test_anti_pitfall_overfitting_and_edge_decay() -> None:
    candles = generate_synthetic_candles(base_price=150.0, count=140, trend_per_bar=0.003, volatility=0.01)
    reg = TrialRegistry()
    reg.record_trial("s13_trend_ensemble", 15)
    d_sharpe_many = reg.deflated_sharpe(1.5, "s13_trend_ensemble", 20)
    assert d_sharpe_many < 1.5

    rep = evaluate_anti_pitfall(S13TrendEnsemble(), "RELIANCE", candles, reg, initial_capital=100_000.0, min_trades=1)
    assert rep.trials_count >= 16
    assert rep.cost_sensitivity.expectancy_2x <= rep.cost_sensitivity.expectancy_1_5x <= rep.cost_sensitivity.expectancy_1x

    mon = EdgeDecayMonitor()
    dec = mon.evaluate("s13_trend_ensemble", backtest_expectancy_inr=120.0, live_expectancy_inr=-30.0, live_drawdown_pct=1.0)
    assert dec["action"] == "SCALE_DOWN"
    dis = mon.evaluate("s13_trend_ensemble", backtest_expectancy_inr=120.0, live_expectancy_inr=-30.0, live_drawdown_pct=6.5)
    assert dis["action"] == "DISABLE"
