"""Earnings Play strategy with pre-earnings uncertainty block."""

from __future__ import annotations

import uuid
from typing import Optional

from core.models import OrderType, ProductType, Segment, Side, TradeSignal
from strategies.base import BaseStrategy, StrategyContext, compute_atr


class EarningsPlayStrategy(BaseStrategy):
    """Post-earnings momentum continuation; blocks pre-earnings entries by default."""

    name = "earnings_play"

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if ctx.upcoming_earnings and not ctx.extra.get("allow_pre_earnings", False):
            return None
        if len(ctx.candles) < 16 or not ctx.extra.get("post_earnings_beat", False):
            return None

        cur = ctx.candles[-1]
        atr = compute_atr(ctx.candles, 14)
        if atr is None or atr <= 0:
            return None

        entry = round(cur.close, 2)
        stop_loss = round(max(1.0, entry - 1.5 * atr), 2)
        target = round(entry + 2.6 * atr, 2)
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
            confidence=0.68,
            thesis=f"Post-earnings continuation setup on {ctx.symbol}.",
            invalidation_condition=f"Close below {stop_loss:.2f}",
            sector=ctx.sector,
            lot_size=ctx.lot_size,
        )
