"""Unit tests for India-only market rules, sessions, tick size, and exclusions."""

from __future__ import annotations

from datetime import datetime

from core.market_rules import (
    InstrumentRulesProfile,
    MarketSession,
    check_instrument_tradability,
    get_market_session,
    is_valid_tick_price,
    round_to_tick_size,
    should_force_mis_squareoff,
)
from core.utils import IST


def test_market_sessions_and_mis_cutoff() -> None:
    pre = datetime(2026, 11, 25, 9, 5, tzinfo=IST)
    norm = datetime(2026, 11, 25, 10, 30, tzinfo=IST)
    sq_win = datetime(2026, 11, 25, 15, 12, tzinfo=IST)
    holiday = datetime(2026, 1, 26, 11, 0, tzinfo=IST)
    muhurat = datetime(2026, 11, 8, 18, 30, tzinfo=IST)

    assert get_market_session(pre) == MarketSession.PRE_OPEN
    assert get_market_session(norm) == MarketSession.NORMAL
    assert get_market_session(sq_win) == MarketSession.MIS_SQUAREOFF_WINDOW
    assert should_force_mis_squareoff(sq_win) is True
    assert should_force_mis_squareoff(norm) is False
    assert get_market_session(holiday, holidays=["2026-01-26"]) == MarketSession.HOLIDAY
    assert get_market_session(muhurat, muhurat_dates=["2026-11-08"]) == MarketSession.MUHURAT


def test_tick_size_rounding_and_validation() -> None:
    assert round_to_tick_size(1234.53, 0.05) == 1234.55
    assert is_valid_tick_price(1234.55, 0.05) is True
    assert is_valid_tick_price(1234.53, 0.05) is False


def test_exclusions_t2t_asm_gsm_circuit_and_corporate_events() -> None:
    clean = InstrumentRulesProfile(
        symbol="RELIANCE",
        lower_circuit=1200.0,
        upper_circuit=1500.0,
        last_price=1350.0,
        avg_daily_turnover_inr=5e8,
        days_to_corporate_event=10,
    )
    ok, reasons = check_instrument_tradability(clean, 1350.0, 10)
    assert ok is True
    assert reasons == []

    bad = InstrumentRulesProfile(
        symbol="RISKY",
        series="BE",
        is_asm=True,
        is_gsm=True,
        is_sme=True,
        is_fno_ban=True,
        lower_circuit=90.0,
        upper_circuit=110.0,
        last_price=110.0,
        avg_daily_turnover_inr=1e6,
        days_to_corporate_event=1,
    )
    ok_bad, bad_reasons = check_instrument_tradability(bad, 115.03, 5)
    assert ok_bad is False
    assert len(bad_reasons) >= 7
