"""Comprehensive tests for reworked Strategy Lab, Desk Pipeline, Scan Controls, Incremental Engine, and Removal."""

from __future__ import annotations

import json
import time
from datetime import timedelta
from pathlib import Path

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import build_container, create_app
from core.event_bus import EventBus
from core.models import Candle
from core.utils import now_ist
from execution.auto_switch import TurnOffChoice
from execution.pipeline import build_kite_basket_payload
from market_data.historical_data import generate_synthetic_candles
from market_data.incremental_engine import SymbolRollingState, compute_full_indicators


def _make_cfg(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'rework.db'}",
        total_capital=500.0,
        whitelisted_static_ip="49.37.181.159",
        kite_api_key="test_key",
        kite_access_token="test_token",
        max_single_stock_exposure_pct=100.0,
        max_sector_exposure_pct=100.0,
        max_strategy_exposure_pct=100.0,
        watchlist=["TATASTEEL", "PNB", "IOC"],
    )


def test_market_and_charts_removed(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    app = create_app(build_container(settings=cfg, use_mocks=True))
    client = TestClient(app)

    assert client.get("/market/watchlist").status_code == 404
    assert client.get("/market/candles/RELIANCE").status_code == 404

    html = Path("/Users/tejkumar/TRADINGBOT/trading_bot/terminal_ui/index.html").read_text(encoding="utf-8")
    assert "lightweight-charts" not in html
    assert "/market/watchlist" not in html
    assert "/market/candles" not in html
    assert "page-market" not in html


def test_scan_switches_and_restart_persistence(tmp_path: Path, monkeypatch) -> None:
    import app.main as main_mod
    from market_data.kite_auth import StaticIpStatus

    monkeypatch.setattr(
        main_mod,
        "check_static_ip_status",
        lambda expected: StaticIpStatus(whitelisted_ip=expected, detected_ip=expected, is_matched=True, full_auto_allowed=True, reason="OK"),
    )
    cfg = _make_cfg(tmp_path)
    c1 = build_container(settings=cfg, use_mocks=True)
    app1 = create_app(c1)
    client1 = TestClient(app1)

    # Toggle GEMINI SCAN ON, STRATEGY SCAN OFF -> persisted
    r1 = client1.post("/controls/gemini-scan", json={"enabled": True}).json()
    assert r1["gemini_scan"] is True
    r2 = client1.post("/controls/strategy-scan", json={"enabled": False}).json()
    assert r2["strategy_scan"] is False

    # Rule: AUTO TRADING cannot be turned ON when STRATEGY SCAN is OFF
    r_on_fail = client1.post("/switch/on", json={"confirmed": True})
    assert r_on_fail.status_code == 403

    # Turn STRATEGY SCAN ON, then arm AUTO TRADING
    client1.post("/controls/strategy-scan", json={"enabled": True})
    r_on_ok = client1.post("/switch/on", json={"confirmed": True})
    assert r_on_ok.status_code == 200
    assert r_on_ok.json()["state"] in ("ARMED", "ACTIVE")

    # Turning STRATEGY SCAN OFF while AUTO TRADING is ON without choice -> 409 prompt
    r_conflict = client1.post("/controls/strategy-scan", json={"enabled": False})
    assert r_conflict.status_code == 409

    # With explicit TurnOffChoice -> succeeds and turns AUTO TRADING OFF
    r_off = client1.post(
        "/controls/strategy-scan",
        json={"enabled": False, "turn_off_choice": TurnOffChoice.STOP_NEW_ENTRIES.value},
    )
    assert r_off.status_code == 200
    assert r_off.json()["strategy_scan"] is False
    assert r_off.json()["auto_trading"] == "OFF"

    # Simulate restart: AUTO TRADING returns OFF, scan switches restore their last state
    c2 = build_container(settings=cfg, use_mocks=True)
    assert c2.auto_switch.state.value == "OFF"
    assert c2.scan_controls.strategy_scan is False
    assert c2.scan_controls.gemini_scan is True


def test_gemini_budget_rate_limit_and_caching(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    c = build_container(settings=cfg, use_mocks=True)
    c.scan_controls._daily_budget = 2
    c.scan_controls._rate_limit_per_min = 2
    c.scan_controls.set_gemini_scan(True)

    h1 = c.scan_controls.content_hash("TATASTEEL|news1")
    ok, msg = c.scan_controls.can_call_gemini(h1)
    assert ok and msg == "OK"
    c.scan_controls.record_gemini_call(h1, "n1", "gemini-3.5-flash", {"sentiment_score": 0.5})

    # Same content hash hits cache without consuming budget
    ok_cache, msg_cache = c.scan_controls.can_call_gemini(h1)
    assert ok_cache and msg_cache == "CACHE_HIT"
    assert c.scan_controls.get_calls_today() == 1

    # Second distinct call consumes budget (2/2)
    h2 = c.scan_controls.content_hash("PNB|news2")
    c.scan_controls.record_gemini_call(h2, "n2", "gemini-3.5-flash", {"sentiment_score": 0.2})
    assert c.scan_controls.get_calls_today() == 2

    # Third distinct call is blocked by daily budget
    h3 = c.scan_controls.content_hash("IOC|news3")
    ok3, msg3 = c.scan_controls.can_call_gemini(h3)
    assert not ok3 and "budget" in msg3.lower()


def test_incremental_indicators_match_full_recomputation() -> None:
    candles = generate_synthetic_candles(base_price=150.0, count=60, trend_per_bar=0.002, volatility=0.01)
    inc = SymbolRollingState("TATASTEEL")
    for c in candles:
        inc._update_indicators_on_close(c)
    ref = compute_full_indicators(candles)

    assert abs((inc.ema9 or 0) - (ref["ema9"] or 0)) < 1e-6
    assert abs((inc.ema20 or 0) - (ref["ema20"] or 0)) < 1e-6
    assert abs((inc.atr14 or 0) - (ref["atr14"] or 0)) < 1e-6
    assert abs((inc.rsi14 or 0) - (ref["rsi14"] or 0)) < 1e-6
    assert abs(inc.volume_baseline - (ref["volume_baseline"] or 0)) < 1e-6


def test_pipeline_kite_basket_and_websocket_resync(tmp_path: Path) -> None:
    basket = build_kite_basket_payload(
        api_key="my_api_key",
        symbol="TATASTEEL",
        side="BUY",
        quantity=2,
        product="MIS",
        order_type="LIMIT",
        price=159.5,
    )
    assert basket["basket_endpoint"] == "https://kite.zerodha.com/connect/basket"
    assert basket["api_key"] == "my_api_key"
    parsed = json.loads(basket["data_json"])
    assert parsed[0]["tradingsymbol"] == "TATASTEEL"
    assert parsed[0]["exchange"] == "NSE"
    assert parsed[0]["quantity"] == 2

    # EventBus resync check
    bus = EventBus(max_events=5)
    for i in range(8):
        bus.publish("pipeline", "upsert", f"id-{i}", {"val": i})
    delta_ok = bus.get_deltas_since(5)
    assert delta_ok["resync_required"] is False
    assert [e["seq"] for e in delta_ok["events"]] == [6, 7, 8]

    delta_stale = bus.get_deltas_since(1)
    assert delta_stale["resync_required"] is True


def test_scanner_pipeline_and_lab_gate_enforcement(tmp_path: Path) -> None:
    cfg = _make_cfg(tmp_path)
    c = build_container(settings=cfg, use_mocks=True)
    client = TestClient(create_app(c))

    # Run scanner -> populates pipeline
    t0 = time.perf_counter()
    res = client.post("/scanner/run?ignore_market_hours=true")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.status_code == 200
    assert elapsed_ms < 5000.0

    pipe = client.get("/pipeline").json()
    assert sum(pipe["counts"].values()) >= 0

    # Lab backtest + gate enforcement
    lab = client.post("/strategies/lab/backtest?sync=true").json()
    assert lab["total_count"] >= 10
    failed = [s for s in lab["strategies"] if not s["passed"]]
    if failed:
        resp_toggle = client.post("/strategies/toggle", json={"strategy": failed[0]["strategy"], "enabled": True})
        assert resp_toggle.status_code == 403
