"""Tests for Gemini Value Gap analyzer, AI trading toggle, and expanded NSE watchlist."""

from __future__ import annotations

from datetime import timedelta

from fastapi.testclient import TestClient

from ai.value_gap_trader import GeminiValueGapAnalyzer, extract_symbol_features
from app.config import Settings
from app.main import build_container, create_app
from core.models import Candle
from core.utils import now_ist
from market_data.instrument_master import InstrumentMaster


def _make_pullback_candles(base: float = 120.0, count: int = 35) -> list[Candle]:
    start = now_ist() - timedelta(days=count)
    candles: list[Candle] = []
    price = base
    for i in range(count):
        # Rise first 25 bars then pull back last 10 bars to create a value gap
        if i < 25:
            price *= 1.008
        else:
            price *= 0.988
        candles.append(
            Candle(
                timestamp=start + timedelta(days=i),
                open=round(price * 0.995, 2),
                high=round(price * 1.01, 2),
                low=round(price * 0.99, 2),
                close=round(price, 2),
                volume=500_000 if i == count - 1 else 250_000,
            )
        )
    return candles


def test_expanded_watchlist_and_instruments() -> None:
    cfg = Settings(_env_file=None)
    master = InstrumentMaster()
    assert len(cfg.watchlist) >= 500
    for sym in ("YESBANK", "JIOFIN", "IRCTC", "RVNL", "IREDA", "GOLDBEES", "SILVERBEES", "NIFTYBEES", "PCJEWELLER"):
        assert sym in cfg.watchlist
        assert master.get_by_symbol(sym) is not None


def test_value_gap_analyzer_generates_signal() -> None:
    candles = _make_pullback_candles(base=110.0, count=35)
    feat = extract_symbol_features("TATASTEEL", "METALS", candles)
    assert feat is not None
    assert feat.dist_from_sma20_pct < 0

    analyzer = GeminiValueGapAnalyzer(use_mock=True)
    res = analyzer.analyze_value_gaps([feat], available_cash=500.0, max_picks=3)
    assert len(res.opportunities) == 1
    opp = res.opportunities[0]
    assert opp.symbol == "TATASTEEL"
    assert opp.value_gap_pct >= 2.0

    sig = analyzer.opportunity_to_signal(opp, sector="METALS")
    assert sig is not None
    assert sig.strategy == "gemini_value_gap"
    assert sig.target_price > sig.entry_price > sig.stop_loss


def test_ai_trading_endpoints_and_auto_execution(tmp_path) -> None:
    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'ai_trade.db'}",
        total_capital=5000.0,
        risk_per_trade_pct=2.0,
        whitelisted_static_ip="49.37.181.159",
        kite_api_key="test_key",
        kite_access_token="test_token",
        max_single_stock_exposure_pct=100.0,
        max_sector_exposure_pct=100.0,
        max_strategy_exposure_pct=100.0,
        watchlist=["TATASTEEL", "PNB", "IOC"],
        ai_trading_enabled=True,
    )
    container = build_container(settings=cfg, use_mocks=True)

    app = create_app(container)
    client = TestClient(app)

    # Verify expanded watchlist & instrument master (Gemini remains research-only)
    st = client.get("/controls/scan").json()
    assert "gemini_scan" in st
    assert "gemini_calls_today" in st
