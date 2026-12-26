"""Utility helpers: IST time, market hours, idempotency keys, correlation IDs."""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, time, timedelta, timezone
from typing import Iterable, Optional

IST = timezone(timedelta(hours=5, minutes=30))


def now_ist() -> datetime:
    """Return current timezone-aware datetime in IST."""
    return datetime.now(IST)


def new_correlation_id() -> str:
    """Generate a short unique correlation ID for tracing decisions."""
    return uuid.uuid4().hex[:16]


def build_idempotency_key(
    strategy: str,
    symbol: str,
    side: str,
    signal_timestamp: datetime,
    quantity: int,
) -> str:
    """Deterministic SHA-256 idempotency key for duplicate-order prevention."""
    raw = f"{strategy}|{symbol.upper()}|{side.upper()}|{signal_timestamp.isoformat()}|{quantity}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def is_market_open(
    dt: Optional[datetime] = None,
    open_time_str: str = "09:15",
    close_time_str: str = "15:30",
    holidays: Optional[Iterable[str]] = None,
    avoid_first_last_15_min: bool = False,
) -> bool:
    """Check whether NSE is open at `dt` (defaults to current IST time)."""
    current = dt.astimezone(IST) if dt else now_ist()
    if current.weekday() >= 5:  # Saturday=5, Sunday=6
        return False
    date_str = current.strftime("%Y-%m-%d")
    if holidays and date_str in set(holidays):
        return False

    oh, om = (int(x) for x in open_time_str.split(":"))
    ch, cm = (int(x) for x in close_time_str.split(":"))
    start_dt = current.replace(hour=oh, minute=om, second=0, microsecond=0)
    end_dt = current.replace(hour=ch, minute=cm, second=0, microsecond=0)

    if avoid_first_last_15_min:
        start_dt += timedelta(minutes=15)
        end_dt -= timedelta(minutes=15)

    return start_dt <= current <= end_dt
