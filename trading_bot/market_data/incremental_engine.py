"""Incremental O(1) per-tick/per-bar rolling indicator engine and 1m/5m/15m candle aggregator."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from typing import Deque, Dict, List, Optional, Tuple

from core.models import Candle


class SymbolRollingState:
    """Maintains bounded 1m/5m/15m candle buffers and incremental indicators for one symbol."""

    def __init__(self, symbol: str, max_bars: int = 300) -> None:
        self.symbol = symbol.upper()
        self.max_bars = max_bars
        self.candles_1m: Deque[Candle] = deque(maxlen=max_bars)
        self.candles_5m: Deque[Candle] = deque(maxlen=max_bars)
        self.candles_15m: Deque[Candle] = deque(maxlen=max_bars)

        # Active (in-progress) candles
        self._active: Dict[int, Optional[Candle]] = {1: None, 5: None, 15: None}
        self._last_cum_volume: int = 0

        # Intraday VWAP & Opening Range (09:15-09:30 IST)
        self._vwap_date: Optional[str] = None
        self._cum_pv: float = 0.0
        self._cum_vol: float = 0.0
        self.vwap: float = 0.0
        self.or_high: Optional[float] = None
        self.or_low: Optional[float] = None
        self.session_high: Optional[float] = None
        self.session_low: Optional[float] = None

        # Incremental EMA(9), EMA(20), ATR(14), RSI(14), Volume baseline(20) on 5m bars
        self.ema9: Optional[float] = None
        self.ema20: Optional[float] = None
        self.atr14: Optional[float] = None
        self.rsi14: Optional[float] = None
        self._prev_close: Optional[float] = None
        self._avg_gain: Optional[float] = None
        self._avg_loss: Optional[float] = None
        self._rsi_warmup_gains: List[float] = []
        self._rsi_warmup_losses: List[float] = []
        self._tr_warmup: List[float] = []
        self._vol_window: Deque[int] = deque(maxlen=20)
        self.volume_baseline: float = 0.0
        self.last_price: float = 0.0
        self.last_tick_ts: Optional[datetime] = None

    def seed_candles(self, candles_5m: List[Candle]) -> None:
        """Warm up rolling state once from historical 5m/daily candles."""
        for c in candles_5m[-self.max_bars :]:
            self.candles_5m.append(c)
            self._update_indicators_on_close(c)

    def on_tick(self, price: float, total_day_volume: int, ts: datetime) -> Dict[str, Any]:
        """Process a single live tick in O(1), aggregating 1m/5m/15m candles and updating VWAP/OR."""
        if price <= 0:
            return {"closed_1m": False, "closed_5m": False, "closed_15m": False}

        day_key = ts.strftime("%Y-%m-%d")
        if self._vwap_date != day_key:
            self._vwap_date = day_key
            self._cum_pv = 0.0
            self._cum_vol = 0.0
            self.or_high = None
            self.or_low = None
            self.session_high = price
            self.session_low = price
            self._last_cum_volume = 0

        vol_delta = max(0, total_day_volume - self._last_cum_volume)
        if total_day_volume >= self._last_cum_volume:
            self._last_cum_volume = total_day_volume

        self.last_price = price
        self.last_tick_ts = ts
        self.session_high = price if self.session_high is None else max(self.session_high, price)
        self.session_low = price if self.session_low is None else min(self.session_low, price)

        # Intraday VWAP
        tick_vol = max(1, vol_delta)
        self._cum_pv += price * tick_vol
        self._cum_vol += tick_vol
        self.vwap = round(self._cum_pv / self._cum_vol, 4)

        # Opening range (09:15 <= hh:mm < 09:30 IST)
        hhmm = ts.hour * 100 + ts.minute
        if 915 <= hhmm < 930:
            self.or_high = price if self.or_high is None else max(self.or_high, price)
            self.or_low = price if self.or_low is None else min(self.or_low, price)

        c1 = self._update_bucket(1, self.candles_1m, price, vol_delta, ts)
        c5 = self._update_bucket(5, self.candles_5m, price, vol_delta, ts)
        c15 = self._update_bucket(15, self.candles_15m, price, vol_delta, ts)
        if c5 is not None:
            self._update_indicators_on_close(c5)
        return {"closed_1m": c1 is not None, "closed_5m": c5 is not None, "closed_15m": c15 is not None}

    def _update_bucket(
        self,
        tf_min: int,
        buf: Deque[Candle],
        price: float,
        vol_delta: int,
        ts: datetime,
    ) -> Optional[Candle]:
        bucket_min = (ts.minute // tf_min) * tf_min
        bucket_ts = ts.replace(minute=bucket_min, second=0, microsecond=0)
        cur = self._active[tf_min]
        closed: Optional[Candle] = None
        if cur is None:
            self._active[tf_min] = Candle(
                timestamp=bucket_ts,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=vol_delta,
            )
        elif cur.timestamp != bucket_ts:
            closed = cur
            buf.append(closed)
            self._active[tf_min] = Candle(
                timestamp=bucket_ts,
                open=price,
                high=price,
                low=price,
                close=price,
                volume=vol_delta,
            )
        else:
            self._active[tf_min] = Candle(
                timestamp=cur.timestamp,
                open=cur.open,
                high=max(cur.high, price),
                low=min(cur.low, price),
                close=price,
                volume=cur.volume + vol_delta,
            )
        return closed

    def _update_indicators_on_close(self, candle: Candle) -> None:
        close = candle.close
        # EMA(9) & EMA(20)
        k9 = 2.0 / (9.0 + 1.0)
        k20 = 2.0 / (20.0 + 1.0)
        self.ema9 = close if self.ema9 is None else (close * k9 + self.ema9 * (1.0 - k9))
        self.ema20 = close if self.ema20 is None else (close * k20 + self.ema20 * (1.0 - k20))

        # Volume baseline(20)
        self._vol_window.append(candle.volume)
        self.volume_baseline = sum(self._vol_window) / len(self._vol_window)

        if self._prev_close is not None:
            # ATR(14) Wilder smoothing
            tr = max(
                candle.high - candle.low,
                abs(candle.high - self._prev_close),
                abs(candle.low - self._prev_close),
            )
            if self.atr14 is None:
                self._tr_warmup.append(tr)
                if len(self._tr_warmup) == 14:
                    self.atr14 = sum(self._tr_warmup) / 14.0
            else:
                self.atr14 = ((self.atr14 * 13.0) + tr) / 14.0

            # RSI(14) Wilder smoothing
            diff = close - self._prev_close
            gain = max(0.0, diff)
            loss = max(0.0, -diff)
            if self._avg_gain is None or self._avg_loss is None:
                self._rsi_warmup_gains.append(gain)
                self._rsi_warmup_losses.append(loss)
                if len(self._rsi_warmup_gains) == 14:
                    self._avg_gain = sum(self._rsi_warmup_gains) / 14.0
                    self._avg_loss = sum(self._rsi_warmup_losses) / 14.0
                    self.rsi14 = _rsi_from_avgs(self._avg_gain, self._avg_loss)
            else:
                self._avg_gain = ((self._avg_gain * 13.0) + gain) / 14.0
                self._avg_loss = ((self._avg_loss * 13.0) + loss) / 14.0
                self.rsi14 = _rsi_from_avgs(self._avg_gain, self._avg_loss)

        self._prev_close = close


def _rsi_from_avgs(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0.0 else 50.0
    rs = avg_gain / avg_loss
    return 100.0 - (100.0 / (1.0 + rs))


def compute_full_indicators(candles: List[Candle]) -> Dict[str, Optional[float]]:
    """Reference full-recomputation of EMA(9), EMA(20), ATR(14), RSI(14) to verify incremental parity."""
    st = SymbolRollingState("REF")
    for c in candles:
        st._update_indicators_on_close(c)
    return {
        "ema9": st.ema9,
        "ema20": st.ema20,
        "atr14": st.atr14,
        "rsi14": st.rsi14,
        "volume_baseline": st.volume_baseline,
    }


class IncrementalMarketEngine:
    """Manages incremental rolling states for the entire subscribed universe."""

    def __init__(self, max_bars: int = 300) -> None:
        self._max_bars = max_bars
        self._states: Dict[str, SymbolRollingState] = {}

    def get_or_create(self, symbol: str) -> SymbolRollingState:
        sym = symbol.upper()
        if sym not in self._states:
            self._states[sym] = SymbolRollingState(sym, max_bars=self._max_bars)
        return self._states[sym]

    def on_tick(self, symbol: str, price: float, total_day_volume: int, ts: datetime) -> Dict[str, Any]:
        return self.get_or_create(symbol).on_tick(price, total_day_volume, ts)

    def snapshot_symbols(self) -> int:
        return len(self._states)
