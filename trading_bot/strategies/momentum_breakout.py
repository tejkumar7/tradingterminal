"""Momentum Breakout strategy for liquid NSE equities."""

from __future__ import annotations

import uuid
from typing import Optional

from core.models import OrderType, ProductType, Segment, Side, TradeSignal
from strategies.base import BaseStrategy, StrategyContext, compute_atr, compute_ema


class MomentumBreakoutStrategy(BaseStrategy):
    """Enters on 20-bar high breakout with volume expansion and ATR stop-loss."""

    name = "momentum_breakout"

    def __init__(self, lookback: int = 20, volume_multiplier: float = 1.2) -> None:
        self._lookback = lookback
        self._volume_multiplier = volume_multiplier

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < self._lookback + 2:
            return None
        if ctx.upcoming_earnings:
            return None

        cur = ctx.candles[-1]
        prev_window = ctx.candles[-(self._lookback + 1) : -1]
        rolling_high = max(c.high for c in prev_window)
        avg_vol = sum(c.volume for c in prev_window) / len(prev_window)
        closes = [c.close for c in ctx.candles]
        ema20 = compute_ema(closes, 20)
        atr = compute_atr(ctx.candles, 14)

        if ema20 is None or atr is None or atr <= 0:
            return None

        # Avoid excessive gap risk (> 4% gap from previous close)
        prev_close = ctx.candles[-2].close
        gap_pct = abs(cur.open - prev_close) / prev_close if prev_close > 0 else 0.0
        if gap_pct > 0.04:
            return None

        if cur.close > rolling_high and cur.volume >= avg_vol * self._volume_multiplier and cur.close > ema20:
            entry = round(cur.close, 2)
            stop_loss = round(max(1.0, entry - 1.5 * atr), 2)
            target = round(entry + 2.5 * atr, 2)
            return TradeSignal(
                signal_id=uuid.uuid4().hex[:16],
                strategy=self.name,
                symbol=ctx.symbol,
                segment=Segment.NSE,
                side=Side.BUY,
                entry_price=entry,
                stop_loss=stop_loss,
                target_price=target,
                product=ProductType.CNC,
                order_type=OrderType.LIMIT,
                confidence=0.72,
                thesis=f"{ctx.symbol} broke above {self._lookback}-bar high ({rolling_high:.2f}) on {cur.volume / avg_vol:.2f}x volume above EMA20.",
                invalidation_condition=f"Close below ATR stop {stop_loss:.2f}",
                sector=ctx.sector,
                lot_size=ctx.lot_size,
                metadata={"atr": atr, "rolling_high": rolling_high},
            )
        return None
