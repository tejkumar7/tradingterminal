"""KiteTicker WebSocket stream manager with reconnect backoff, 3000-cap, and staleness detection."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Callable, Dict, List, Optional

from core.models import Tick
from core.utils import now_ist
from market_data.instrument_master import InstrumentMaster

logger = logging.getLogger("trading_bot.ticker")

MAX_INSTRUMENTS_PER_CONNECTION = 3000


class TickerStreamService:
    """Manages KiteTicker WebSocket subscriptions, reconnect backoff, and tick-gap staleness."""

    def __init__(
        self,
        instrument_master: InstrumentMaster,
        staleness_seconds: int = 15,
    ) -> None:
        self._master = instrument_master
        self._staleness_seconds = staleness_seconds
        self._latest_ticks: Dict[str, Tick] = {}
        self._callbacks: List[Callable[[Tick], None]] = []
        self._subscribed_tokens: List[int] = []
        self._connected: bool = False
        self._reconnect_attempt: int = 0
        self._last_tick_at: Optional[datetime] = None

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def subscribed_count(self) -> int:
        return len(self._subscribed_tokens)

    @property
    def reconnect_attempt(self) -> int:
        return self._reconnect_attempt

    def set_subscriptions(self, tokens: List[int]) -> List[int]:
        """Enforce KiteTicker 3,000-instrument per-connection cap."""
        unique = list(dict.fromkeys(tokens))
        if len(unique) > MAX_INSTRUMENTS_PER_CONNECTION:
            logger.warning(
                "Truncating subscriptions from %d to %d (KiteTicker cap)",
                len(unique),
                MAX_INSTRUMENTS_PER_CONNECTION,
            )
            unique = unique[:MAX_INSTRUMENTS_PER_CONNECTION]
        self._subscribed_tokens = unique
        return self._subscribed_tokens

    def next_reconnect_delay_seconds(self, base: float = 1.0, cap: float = 60.0) -> float:
        """Exponential backoff delay for KiteTicker reconnects."""
        delay = min(cap, base * (2 ** self._reconnect_attempt))
        self._reconnect_attempt += 1
        return float(delay)

    def mark_connected(self, state: bool) -> None:
        self._connected = state
        if state:
            self._reconnect_attempt = 0

    def subscribe_callback(self, callback: Callable[[Tick], None]) -> None:
        self._callbacks.append(callback)

    def on_raw_ticks(self, raw_ticks: List[Dict[str, object]]) -> None:
        """Convert raw KiteTicker dicts into validated Tick models."""
        for raw in raw_ticks:
            token = int(raw.get("instrument_token", 0))
            inst = self._master.get_by_token(token)
            symbol = inst.tradingsymbol if inst else str(token)
            ohlc = raw.get("ohlc") or {}
            prev_close = float(ohlc.get("close", 0.0)) if isinstance(ohlc, dict) else 0.0
            last_price = float(raw.get("last_price", 0.0))
            change_pct = ((last_price - prev_close) / prev_close * 100.0) if prev_close > 0 else 0.0
            ts = raw.get("timestamp")
            tick_ts = ts if isinstance(ts, datetime) else now_ist()
            tick = Tick(
                instrument_token=token,
                tradingsymbol=symbol,
                last_price=last_price,
                volume=int(raw.get("volume_traded", raw.get("volume", 0)) or 0),
                vwap=float(raw["average_traded_price"]) if raw.get("average_traded_price") else None,
                day_high=float(ohlc.get("high")) if isinstance(ohlc, dict) and ohlc.get("high") else None,
                day_low=float(ohlc.get("low")) if isinstance(ohlc, dict) and ohlc.get("low") else None,
                change_pct=round(change_pct, 2),
                timestamp=tick_ts,
            )
            self._latest_ticks[symbol] = tick
            self._last_tick_at = tick_ts
            for cb in self._callbacks:
                try:
                    cb(tick)
                except Exception as exc:
                    logger.error("Tick callback error for %s: %s", symbol, exc)

    def get_latest_tick(self, symbol: str) -> Optional[Tick]:
        return self._latest_ticks.get(symbol.upper())

    def get_tick_age_seconds(self, symbol: str, now: Optional[datetime] = None) -> Optional[float]:
        tick = self.get_latest_tick(symbol)
        if tick is None:
            return None
        ref = now or now_ist()
        return max(0.0, (ref - tick.timestamp).total_seconds())

    def get_stale_symbols(self, now: Optional[datetime] = None) -> List[str]:
        """Return symbols whose latest tick exceeds staleness_seconds."""
        stale: List[str] = []
        ref = now or now_ist()
        for sym, tick in self._latest_ticks.items():
            if (ref - tick.timestamp).total_seconds() > self._staleness_seconds:
                stale.append(sym)
        return stale

    def get_all_latest(self) -> Dict[str, Tick]:
        return dict(self._latest_ticks)
