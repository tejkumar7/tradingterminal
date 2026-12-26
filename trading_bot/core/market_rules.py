"""Deterministic India (NSE/BSE) cash-equity market rules, sessions, and exclusions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, time, timedelta
from enum import Enum
from typing import Iterable, List, Optional, Tuple

from core.utils import IST


class MarketSession(str, Enum):
    CLOSED = "CLOSED"
    HOLIDAY = "HOLIDAY"
    PRE_OPEN = "PRE_OPEN"
    NORMAL = "NORMAL"
    MIS_SQUAREOFF_WINDOW = "MIS_SQUAREOFF_WINDOW"
    CLOSING = "CLOSING"
    MUHURAT = "MUHURAT"


@dataclass(frozen=True)
class InstrumentRulesProfile:
    """Instrument-level regulatory and liquidity attributes from instrument master."""

    symbol: str
    exchange: str = "NSE"
    series: str = "EQ"
    tick_size: float = 0.05
    lot_size: int = 1
    freeze_qty: int = 100000
    lower_circuit: Optional[float] = None
    upper_circuit: Optional[float] = None
    last_price: Optional[float] = None
    avg_daily_turnover_inr: float = 1e8
    is_asm: bool = False
    is_gsm: bool = False
    is_sme: bool = False
    is_fno_ban: bool = False
    days_to_corporate_event: Optional[int] = None


def get_market_session(
    dt: Optional[datetime] = None,
    holidays: Optional[Iterable[str]] = None,
    muhurat_dates: Optional[Iterable[str]] = None,
    muhurat_start: str = "18:00",
    muhurat_end: str = "19:00",
) -> MarketSession:
    """Determine the current NSE/BSE market session in Asia/Kolkata (IST)."""
    current = dt.astimezone(IST) if dt else datetime.now(IST)
    date_str = current.strftime("%Y-%m-%d")

    if muhurat_dates and date_str in set(muhurat_dates):
        ms_h, ms_m = (int(x) for x in muhurat_start.split(":"))
        me_h, me_m = (int(x) for x in muhurat_end.split(":"))
        if time(ms_h, ms_m) <= current.time() <= time(me_h, me_m):
            return MarketSession.MUHURAT
        return MarketSession.HOLIDAY

    if current.weekday() >= 5:
        return MarketSession.CLOSED
    if holidays and date_str in set(holidays):
        return MarketSession.HOLIDAY

    t = current.time()
    if time(9, 0) <= t < time(9, 15):
        return MarketSession.PRE_OPEN
    if time(9, 15) <= t < time(15, 10):
        return MarketSession.NORMAL
    if time(15, 10) <= t <= time(15, 30):
        return MarketSession.MIS_SQUAREOFF_WINDOW
    if time(15, 40) <= t <= time(16, 0):
        return MarketSession.CLOSING
    return MarketSession.CLOSED


def should_force_mis_squareoff(dt: Optional[datetime] = None) -> bool:
    """Bot must close all MIS positions before 15:10 IST (prior to Zerodha ~15:20 auto square-off)."""
    current = dt.astimezone(IST) if dt else datetime.now(IST)
    return current.time() >= time(15, 10)


def round_to_tick_size(price: float, tick_size: float = 0.05) -> float:
    """Round price to nearest valid exchange tick size."""
    if tick_size <= 0:
        return round(price, 2)
    steps = round(price / tick_size)
    return round(steps * tick_size, 4)


def is_valid_tick_price(price: float, tick_size: float = 0.05) -> bool:
    """Check whether price is an exact multiple of tick_size."""
    if tick_size <= 0 or price <= 0:
        return False
    remainder = abs((price / tick_size) - round(price / tick_size))
    return remainder < 1e-6


def check_instrument_tradability(
    profile: InstrumentRulesProfile,
    proposed_price: float,
    proposed_qty: int,
    min_avg_turnover_inr: float = 5e7,
    corporate_event_buffer_days: int = 2,
    allow_near_corporate_event: bool = False,
) -> Tuple[bool, List[str]]:
    """Deterministic India-only tradability, exclusion, price-band, and freeze-qty checks."""
    reasons: List[str] = []

    if profile.series.upper() in ("BE", "BZ", "T2T", "ST", "SM"):
        reasons.append(f"Excluded series {profile.series} (T2T/BE/BZ/SME)")
    if profile.is_asm:
        reasons.append("Excluded: stock is under ASM surveillance")
    if profile.is_gsm:
        reasons.append("Excluded: stock is under GSM surveillance")
    if profile.is_sme:
        reasons.append("Excluded: SME board stock")
    if profile.is_fno_ban:
        reasons.append("Excluded: stock is in F&O ban")
    if profile.avg_daily_turnover_inr < min_avg_turnover_inr:
        reasons.append(
            f"Illiquid: avg daily turnover ₹{profile.avg_daily_turnover_inr:,.0f} < ₹{min_avg_turnover_inr:,.0f}"
        )
    if (
        not allow_near_corporate_event
        and profile.days_to_corporate_event is not None
        and abs(profile.days_to_corporate_event) <= corporate_event_buffer_days
    ):
        reasons.append(
            f"Corporate-action/results buffer: event in {profile.days_to_corporate_event} day(s)"
        )

    # Circuit-locked check
    if profile.last_price is not None:
        if profile.upper_circuit is not None and profile.last_price >= profile.upper_circuit:
            reasons.append(f"Stock is locked at upper circuit ₹{profile.upper_circuit}")
        if profile.lower_circuit is not None and profile.last_price <= profile.lower_circuit:
            reasons.append(f"Stock is locked at lower circuit ₹{profile.lower_circuit}")

    # Price band check
    if profile.lower_circuit is not None and proposed_price < profile.lower_circuit:
        reasons.append(f"Order price ₹{proposed_price} below lower circuit ₹{profile.lower_circuit}")
    if profile.upper_circuit is not None and proposed_price > profile.upper_circuit:
        reasons.append(f"Order price ₹{proposed_price} above upper circuit ₹{profile.upper_circuit}")

    # Tick size & freeze quantity
    if not is_valid_tick_price(proposed_price, profile.tick_size):
        reasons.append(f"Price ₹{proposed_price} does not align with tick size {profile.tick_size}")
    if proposed_qty <= 0 or proposed_qty > profile.freeze_qty:
        reasons.append(f"Quantity {proposed_qty} outside valid range [1, {profile.freeze_qty}]")
    if profile.lot_size > 1 and proposed_qty % profile.lot_size != 0:
        reasons.append(f"Quantity {proposed_qty} is not a multiple of lot size {profile.lot_size}")

    return len(reasons) == 0, reasons
