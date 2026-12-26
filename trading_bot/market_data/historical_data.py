"""Historical candle fetcher and synthetic sample generator for offline/paper runs."""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import List

from core.models import Candle
from core.utils import IST
from market_data.kite_client import KiteService


class HistoricalDataService:
    """Fetches historical OHLCV data through KiteService."""

    def __init__(self, kite: KiteService) -> None:
        self._kite = kite

    def fetch_candles(
        self,
        instrument_token: int,
        days: int = 60,
        interval: str = "day",
    ) -> List[Candle]:
        end = datetime.now(IST)
        start = end - timedelta(days=days)
        return self._kite.get_historical_data(
            instrument_token=instrument_token,
            from_date=start.strftime("%Y-%m-%d %H:%M:%S"),
            to_date=end.strftime("%Y-%m-%d %H:%M:%S"),
            interval=interval,
        )


def generate_synthetic_candles(
    base_price: float = 1000.0,
    count: int = 100,
    trend_per_bar: float = 0.0015,
    volatility: float = 0.012,
) -> List[Candle]:
    """Deterministic OHLCV generator for tests, backtest demos, and paper simulation."""
    candles: List[Candle] = []
    price = base_price
    start = datetime(2026, 1, 1, 9, 15, tzinfo=IST)
    for idx in range(count):
        wave = math.sin(idx / 5.0) * volatility
        ret = trend_per_bar + wave
        open_p = round(price, 2)
        close_p = round(max(10.0, open_p * (1.0 + ret)), 2)
        high_p = round(max(open_p, close_p) * (1.0 + volatility * 0.6), 2)
        low_p = round(min(open_p, close_p) * (1.0 - volatility * 0.6), 2)
        vol = int(200000 + abs(math.cos(idx / 3.0)) * 350000)
        candles.append(
            Candle(
                timestamp=start + timedelta(days=idx),
                open=open_p,
                high=high_p,
                low=low_p,
                close=close_p,
                volume=vol,
            )
        )
        price = close_p
    return candles
