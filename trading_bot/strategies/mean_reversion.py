"""Mean Reversion strategy using RSI, Bollinger Bands, and VWAP."""

from __future__ import annotations

import uuid
from typing import Optional

from core.models import OrderType, ProductType, Segment, Side, TradeSignal
from strategies.base import BaseStrategy, StrategyContext, compute_atr, compute_bollinger_bands, compute_rsi


class MeanReversionStrategy(BaseStrategy):
    """Buys oversold liquid stocks bouncing off lower Bollinger Band with RSI < 32."""

    name = "mean_reversion"

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 25:
            return None
        closes = [c.close for c in ctx.candles]
        rsi = compute_rsi(closes, 14)
        bb = compute_bollinger_bands(closes, 20, 2.0)
        atr = compute_atr(ctx.candles, 14)
        if rsi is None or bb is None or atr is None or atr <= 0:
            return None

        lower_bb, mid_bb, _ = bb
        cur = ctx.candles[-1]
        prev = ctx.candles[-2]
        # Confirmation: previous bar closed near/below lower band & current bar closes green
        if rsi < 32.0 and prev.close <= lower_bb * 1.01 and cur.close > cur.open:
            entry = round(cur.close, 2)
            stop_loss = round(max(1.0, entry - 1.2 * atr), 2)
            target = round(max(entry + 2.0 * atr, mid_bb), 2)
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
                confidence=0.65,
                thesis=f"{ctx.symbol} oversold bounce (RSI={rsi:.1f}) off lower Bollinger Band ({lower_bb:.2f}).",
                invalidation_condition=f"Break below {stop_loss:.2f}",
                sector=ctx.sector,
                lot_size=ctx.lot_size,
                metadata={"rsi": rsi, "lower_bb": lower_bb},
            )
        return None
