"""News Catalyst strategy triggered only on Gemini-classified material events + price confirmation."""

from __future__ import annotations

import uuid
from typing import Optional

from ai.schemas import RecommendedAction
from core.models import OrderType, ProductType, Segment, Side, TradeSignal
from strategies.base import BaseStrategy, StrategyContext, compute_atr


class NewsCatalystStrategy(BaseStrategy):
    """Requires high-materiality Gemini analysis AND price/volume confirmation."""

    name = "news_catalyst"

    def __init__(self, min_materiality: float = 0.65, min_confidence: float = 0.70) -> None:
        self._min_materiality = min_materiality
        self._min_confidence = min_confidence

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 16 or not ctx.gemini_analyses:
            return None

        relevant = [
            a
            for a in ctx.gemini_analyses
            if ctx.symbol.upper() in [s.upper() for s in a.affected_symbols]
            and a.recommended_action == RecommendedAction.PROPOSE_TRADE
            and a.materiality_score >= self._min_materiality
            and a.confidence >= self._min_confidence
        ]
        if not relevant:
            return None

        best = max(relevant, key=lambda a: a.materiality_score * a.confidence)
        cur = ctx.candles[-1]
        prev = ctx.candles[-2]
        atr = compute_atr(ctx.candles, 14)
        if atr is None or atr <= 0:
            return None

        # Price confirmation: positive catalyst must have positive candle & volume > prior bar
        if best.sentiment_score >= 0.4 and cur.close > prev.close and cur.volume >= prev.volume:
            entry = round(cur.close, 2)
            stop_loss = round(max(1.0, entry - 1.8 * atr), 2)
            target = round(entry + 3.4 * atr, 2)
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
                confidence=round(best.confidence, 2),
                thesis=f"Gemini catalyst ({best.event_type}): {best.bull_case}",
                invalidation_condition=f"Price falls below event stop {stop_loss:.2f}",
                sector=ctx.sector,
                lot_size=ctx.lot_size,
                metadata={"event_type": best.event_type, "materiality": best.materiality_score},
            )
        return None
