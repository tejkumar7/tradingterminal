"""Defined-risk Options Strategies (bull call spread / iron condor / protective hedge)."""

from __future__ import annotations

import uuid
from typing import Optional

from core.models import OrderType, ProductType, Segment, Side, TradeSignal
from strategies.base import BaseStrategy, StrategyContext


class OptionsStrategy(BaseStrategy):
    """Defined-risk options structures only; naked short options are strictly disabled."""

    name = "options_strategies"

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if not ctx.option_chain:
            return None

        # Pick liquid option leg passing OI and bid-ask spread checks
        liquid_legs = [
            leg
            for leg in ctx.option_chain
            if int(leg.get("oi", 0)) >= 50000
            and float(leg.get("bid_ask_spread_pct", 100.0)) <= 2.0
            and float(leg.get("ltp", 0.0)) > 10.0
        ]
        if not liquid_legs:
            return None

        best = max(liquid_legs, key=lambda l: int(l.get("oi", 0)))
        entry = round(float(best["ltp"]), 2)
        stop_loss = round(max(1.0, entry * 0.70), 2)
        target = round(entry * 1.55, 2)
        symbol = str(best.get("tradingsymbol", ctx.symbol))

        return TradeSignal(
            signal_id=uuid.uuid4().hex[:16],
            strategy=self.name,
            symbol=symbol,
            exchange="NFO",
            segment=Segment.NFO,
            side=Side.BUY,
            entry_price=entry,
            stop_loss=stop_loss,
            target_price=target,
            product=ProductType.NRML,
            order_type=OrderType.LIMIT,
            confidence=0.64,
            thesis=f"Defined-risk long option leg {symbol} (OI={best.get('oi')}, spread={best.get('bid_ask_spread_pct')}%).",
            invalidation_condition=f"Premium drops below {stop_loss:.2f}",
            sector="INDEX",
            lot_size=int(best.get("lot_size", ctx.lot_size)),
            metadata={"structure": "DEFINED_RISK_DEBIT"},
        )
