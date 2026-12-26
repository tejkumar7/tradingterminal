"""Unit tests for Phase 3: KiteTicker, InstrumentMaster, YahooFinanceAdapter, and DataQualityGuard."""

from __future__ import annotations

from datetime import timedelta

from app.config import TradingMode
from core.utils import now_ist
from market_data.data_quality import DataQualityGuard
from market_data.instrument_master import InstrumentMaster
from market_data.ticker_stream import MAX_INSTRUMENTS_PER_CONNECTION, TickerStreamService
from market_data.yahoo_adapter import YahooFinanceAdapter, to_yahoo_symbol


def test_ticker_stream_cap_backoff_and_staleness() -> None:
    master = InstrumentMaster()
    stream = TickerStreamService(master, staleness_seconds=10)

    # 3,000-instrument cap
    tokens = list(range(1, 3505))
    subscribed = stream.set_subscriptions(tokens)
    assert len(subscribed) == MAX_INSTRUMENTS_PER_CONNECTION

    # Exponential backoff & reset on connect
    assert stream.next_reconnect_delay_seconds(base=1.0, cap=60.0) == 1.0
    assert stream.next_reconnect_delay_seconds(base=1.0, cap=60.0) == 2.0
    assert stream.next_reconnect_delay_seconds(base=1.0, cap=60.0) == 4.0
    stream.mark_connected(True)
    assert stream.reconnect_attempt == 0

    # Tick-gap staleness detection
    old_ts = now_ist() - timedelta(seconds=25)
    stream.on_raw_ticks([{"instrument_token": 738561, "last_price": 1300.0, "timestamp": old_ts}])
    assert "RELIANCE" in stream.get_stale_symbols()


def test_yahoo_symbol_mapping_and_freshness_badges() -> None:
    assert to_yahoo_symbol("RELIANCE", "NSE") == "RELIANCE.NS"
    assert to_yahoo_symbol("TCS", "BSE") == "TCS.BO"
    assert to_yahoo_symbol("NIFTY 50") == "^NSEI"
    assert to_yahoo_symbol("INDIA VIX") == "^INDIAVIX"

    now = now_ist()
    call_count = {"n": 0}

    def fake_fetcher(syms):
        call_count["n"] += 1
        return {
            "RELIANCE.NS": {
                "last_price": 1300.0,
                "prev_close": 1280.0,
                "exchange_timestamp": now - timedelta(seconds=120),
                "fetch_timestamp": now,
            },
            "INFY.NS": {
                "last_price": 1800.0,
                "prev_close": 1790.0,
                "exchange_timestamp": now - timedelta(seconds=1200),
                "fetch_timestamp": now,
            },
        }

    adapter = YahooFinanceAdapter(cache_ttl_seconds=60, delayed_threshold_seconds=60, stale_threshold_seconds=900, fetcher=fake_fetcher)
    quotes = adapter.get_quotes(["RELIANCE", "INFY"], now=now)
    assert quotes["RELIANCE"].freshness_badge == "DELAYED"
    assert quotes["INFY"].freshness_badge == "STALE"
    # Second call within TTL hits cache
    adapter.get_quotes(["RELIANCE"], now=now)
    assert call_count["n"] == 1


def test_data_quality_guard_divergence_and_mode_blocks() -> None:
    guard = DataQualityGuard(kite_staleness_seconds=15, yahoo_staleness_seconds=900, max_divergence_pct=1.0)
    now = now_ist()
    yf_adapter = YahooFinanceAdapter(
        fetcher=lambda syms: {
            "RELIANCE.NS": {
                "last_price": 1350.0,
                "prev_close": 1300.0,
                "exchange_timestamp": now - timedelta(seconds=90),
                "fetch_timestamp": now,
            }
        }
    )
    yq = yf_adapter.get_quotes(["RELIANCE"], now=now)["RELIANCE"]

    # Diverged > 1% -> untradable
    div = guard.assess("RELIANCE", kite_price=1300.0, kite_age_seconds=2.0, yahoo_quote=yq, mode=TradingMode.FULL_AUTO)
    assert div.tradable is False
    assert div.full_auto_allowed is False
    assert div.divergence_pct is not None and div.divergence_pct > 1.0

    # Kite missing, Yahoo fresh -> SEMI-AUTO allowed with warning, FULL-AUTO blocked
    semi = guard.assess("RELIANCE", kite_price=None, kite_age_seconds=None, yahoo_quote=yq, mode=TradingMode.SEMI_AUTO)
    assert semi.semi_auto_allowed is True
    assert semi.full_auto_allowed is False
    assert "delayed Yahoo" in semi.warning

    full = guard.assess("RELIANCE", kite_price=None, kite_age_seconds=None, yahoo_quote=yq, mode=TradingMode.FULL_AUTO)
    assert full.tradable is False
    assert full.full_auto_allowed is False


def test_instrument_master_kite_sync() -> None:
    master = InstrumentMaster([])
    added = master.sync_from_kite_rows(
        [
            {"instrument_token": 738561, "tradingsymbol": "RELIANCE", "exchange": "NSE", "instrument_type": "EQ", "tick_size": 0.05},
            {"instrument_token": 999999, "tradingsymbol": "NIFTY26NOVFUT", "exchange": "NFO", "instrument_type": "FUT"},
        ]
    )
    assert added == 1
    assert master.get_by_symbol("RELIANCE") is not None
