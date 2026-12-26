"""Tests for AutomatedTradingSwitch, TradeScorecard, DeskFeed, S1-S9, Regime, Allocator, and No-Lookahead."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings
from app.logging_config import AuditJsonlLogger
from core.desk_feed import DeskEventType, DeskFeedService
from core.models import Position, ProductType, Segment, Side, TradeSignal
from execution.auto_switch import AutomatedTradingSwitch, SwitchState, TurnOffChoice
from market_data.historical_data import generate_synthetic_candles
from risk.kill_switch import KillSwitchManager
from risk.scorecard import ScorecardInput, ScorecardVerdict, compute_trade_scorecard
from storage.database import DatabaseManager
from storage.migrations import run_migrations
from storage.repositories import TradingRepository
from strategies.base import StrategyContext
from strategies.equity_strategies import ALL_EQUITY_STRATEGIES
from strategies.portfolio_engine import (
    CapitalAllocator,
    MarketRegime,
    PortfolioConflictGuard,
    RegimeDetector,
    evaluate_strategy_gate,
)


def _make_switch(tmp_path: Path):
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'sw.db'}", jsonl_log_dir=tmp_path / "logs")
    db = DatabaseManager(settings.database_url)
    run_migrations(db)
    repo = TradingRepository(db)
    audit = AuditJsonlLogger(settings.jsonl_log_dir)
    ks = KillSwitchManager(repo, audit)
    sw = AutomatedTradingSwitch(settings, db, repo, audit, ks)
    return settings, db, repo, ks, sw


def test_switch_state_machine_restart_off_and_turn_off_choices(tmp_path: Path) -> None:
    settings, db, repo, ks, sw = _make_switch(tmp_path)
    assert sw.state == SwitchState.OFF

    # Failing readiness blocks turning ON
    bad_readiness = sw.check_readiness(False, True, True, True, True, True)
    with pytest.raises(PermissionError):
        sw.turn_on(bad_readiness, confirmed=True)

    # Passing readiness + confirmation -> ARMED
    good_readiness = sw.check_readiness(True, True, True, True, True, True)
    assert sw.turn_on(good_readiness, confirmed=True) == SwitchState.ARMED

    # Open position -> ACTIVE
    repo.save_position(
        Position(
            position_id="p1",
            symbol="RELIANCE",
            strategy="s1_orb",
            side=Side.BUY,
            quantity=10,
            entry_price=1300.0,
            current_price=1310.0,
            stop_loss=1285.0,
            product=ProductType.MIS,
        )
    )
    assert sw.state == SwitchState.ACTIVE

    # Choice A: stop new entries, keep open position
    sw.turn_off(TurnOffChoice.STOP_NEW_ENTRIES, "Pause")
    assert sw.state == SwitchState.OFF
    assert len(repo.list_open_positions()) == 1

    # Re-arm and Choice B: exit all bot positions
    sw.turn_on(good_readiness, confirmed=True)
    sw.turn_off(TurnOffChoice.EXIT_ALL_BOT_POSITIONS, "Flatten")
    assert len(repo.list_open_positions()) == 0

    # Re-arm and Choice C: kill switch
    sw.turn_on(good_readiness, confirmed=True)
    sw.turn_off(TurnOffChoice.KILL_SWITCH, "Emergency")
    assert ks.is_active is True

    # Restart behavior: new instance always boots OFF
    ks.reset("Clear")
    sw_restarted = AutomatedTradingSwitch(settings, db, repo, AuditJsonlLogger(settings.jsonl_log_dir), ks)
    assert sw_restarted.state == SwitchState.OFF


def test_scorecard_determinism() -> None:
    inp = ScorecardInput(80, 75, 85, 90, 100, 95, 80, 70, risk_passed=True)
    sc1 = compute_trade_scorecard(inp)
    sc2 = compute_trade_scorecard(inp)
    assert sc1.total_score == sc2.total_score
    assert sc1.verdict == ScorecardVerdict.TAKE

    bad = compute_trade_scorecard(ScorecardInput(80, 75, 85, 30, 100, 95, 80, 70, risk_passed=True))
    assert bad.verdict == ScorecardVerdict.SKIP
    assert "liquidity_slippage" in bad.failing_components


def test_desk_feed_newest_first_and_filters() -> None:
    feed = DeskFeedService()
    feed.emit(DeskEventType.SCAN, "RELIANCE", "s1_orb", "BUY", "First scan", outcome="INFO")
    feed.emit(DeskEventType.RISK_PASS, "TCS", "s4_rs_swing", "BUY", "Passed risk", outcome="PASS")
    items = feed.list_events()
    assert items[0]["symbol"] == "TCS"
    assert len(feed.list_events(strategy="s1_orb")) == 1


def test_all_9_strategies_no_lookahead_and_portfolio_guards() -> None:
    candles = generate_synthetic_candles(base_price=1000.0, count=120, trend_per_bar=0.004, volatility=0.01)
    assert len(ALL_EQUITY_STRATEGIES) >= 9
    for name, strat in ALL_EQUITY_STRATEGIES.items():
        # Point-in-time check: running on prefix must not crash and must return None or valid TradeSignal
        sig = strat.generate_signal(
            StrategyContext(
                symbol="RELIANCE",
                sector="ENERGY",
                candles=candles[:80],
                extra={"regime": "RANGE", "post_earnings_beat": True, "benchmark_20d_return": -0.02},
            )
        )
        if sig is not None:
            assert sig.stop_loss < sig.entry_price < sig.target_price

    # RegimeDetector + CapitalAllocator + Opposing Position Guard
    regime = RegimeDetector().detect(candles, india_vix=14.0)
    assert regime in (MarketRegime.TREND, MarketRegime.RANGE, MarketRegime.HIGH_VOL)

    alloc = CapitalAllocator().allocate(500000.0, ["s1_orb", "s4_rs_swing"], {"s1_orb": 1.2, "s4_rs_swing": 0.8}, max_strategy_pct=40.0)
    assert alloc["s1_orb"] <= 200000.0

    guard = PortfolioConflictGuard()
    open_pos = [
        Position(
            position_id="p1",
            symbol="INFY",
            strategy="s1_orb",
            side=Side.BUY,
            quantity=10,
            entry_price=1500.0,
            current_price=1510.0,
            stop_loss=1480.0,
        )
    ]
    sell_sig = TradeSignal(
        signal_id="s_opp",
        strategy="s3_intraday_mr",
        symbol="INFY",
        segment=Segment.NSE,
        side=Side.SELL,
        entry_price=1510.0,
        stop_loss=1530.0,
        target_price=1470.0,
        confidence=0.7,
        thesis="Test opposing",
    )
    ok, reason = guard.check_signal(sell_sig, open_pos, trades_today=1, max_trades_per_day=10)
    assert ok is False
    assert "Opposing position rule" in reason

    gate = evaluate_strategy_gate(ALL_EQUITY_STRATEGIES["s5_donchian_breakout"], "RELIANCE", candles)
    assert gate.strategy == "s5_donchian_breakout"


def test_scanner_semi_auto_recommends_without_placing_and_auto_executes(tmp_path: Path) -> None:
    from app.main import build_container

    settings = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'scan.db'}",
        jsonl_log_dir=tmp_path / "logs",
        total_capital=500.0,
        max_single_stock_exposure_pct=100.0,
        max_sector_exposure_pct=100.0,
        max_strategy_exposure_pct=100.0,
        watchlist=["TATASTEEL"],
        safe_mode=False,
    )
    ctx = build_container(settings=settings, use_mocks=True)
    candles = generate_synthetic_candles(base_price=140.0, count=60, trend_per_bar=0.008, volatility=0.004)
    candles[-1].volume = candles[-2].volume * 2
    ctx.kite.seed_candles(895745, candles)  # type: ignore[attr-defined]

    recs = ctx.scanner.scan_once(ignore_market_hours=True)
    assert len(recs) >= 1
    assert all(r["auto_executed"] is False for r in recs)

    readiness = ctx.auto_switch.check_readiness(True, True, True, True, True, True)
    ctx.auto_switch.turn_on(readiness, confirmed=True)
    recs_auto = ctx.scanner.scan_once(ignore_market_hours=True)
    assert any(r["auto_executed"] is True for r in recs_auto)
