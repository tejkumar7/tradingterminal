"""Index Trend Following strategy for NIFTY / BANKNIFTY."""

from __future__ import annotations

import uuid
from typing import Optional

from core.models import OrderType, ProductType, Segment, Side, TradeSignal
from strategies.base import BaseStrategy, StrategyContext, compute_atr, compute_ema, compute_vwap


class IndexTrendStrategy(BaseStrategy):
    """Trades NIFTY / BANKNIFTY directionally using EMA trend + VWAP alignment."""

    name = "index_trend"

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if "NIFTY" not in ctx.symbol.upper() or len(ctx.candles) < 22:
            return None

        closes = [c.close for c in ctx.candles]
        ema9 = compute_ema(closes, 9)
        ema21 = compute_ema(closes, 21)
        vwap = compute_vwap(ctx.candles, 20)
        atr = compute_atr(ctx.candles, 14)
        if ema9 is None or ema21 is None or vwap is None or atr is None or atr <= 0:
            return None

        cur = ctx.candles[-1]
        if ema9 > ema21 and cur.close > vwap:
            entry = round(cur.close, 2)
            stop_loss = round(max(1.0, entry - 1.5 * atr), 2)
            target = round(entry + 2.5 * atr, 2)
            return TradeSignal(
                signal_id=uuid.uuid4().hex[:16],
                strategy=self.name,
                symbol=ctx.symbol,
                segment=Segment.NFO,
                side=Side.BUY,
                entry_price=entry,
                stop_loss=stop_loss,
                target_price=target,
                product=ProductType.NRML,
                order_type=OrderType.LIMIT,
                confidence=0.70,
                thesis=f"{ctx.symbol} trend aligned: EMA9 ({ema9:.1f}) > EMA21 ({ema21:.1f}) and price > VWAP ({vwap:.1f}).",
                invalidation_condition=f"Break below {stop_loss:.2f}",
                sector="INDEX",
                lot_size=ctx.lot_size,
            )
        return None
