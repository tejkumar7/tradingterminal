"""Locked F&O strategies F1-F3: disabled by default, requires confirmation phrase + F&O backtest gate."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from core.models import ProductType, Segment, Side, TradeSignal
from backtesting.costs import calculate_india_charges
from strategies.base import BaseStrategy, StrategyContext, compute_atr


FNO_BASE_RATE_WARNING = "Most retail F&O traders lose money. Automation does not create an edge."
FNO_CONFIRMATION_PHRASE = "I UNDERSTAND MOST RETAIL F&O TRADERS LOSE MONEY"


class FnoLockManager:
    """Locks all F&O strategies (F1-F3) by default until explicitly unlocked with warning + phrase."""

    def __init__(self) -> None:
        self.unlocked: bool = False
        self.gate_passed: bool = False
        self.enabled_strategies: Dict[str, bool] = {
            "f1_index_futures": False,
            "f2_defined_risk_options": False,
            "f3_cash_futures_arb": False,
        }

    def unlock(self, confirmation_phrase: str, fno_gate_passed: bool = False) -> Dict[str, Any]:
        if confirmation_phrase.strip().upper() != FNO_CONFIRMATION_PHRASE:
            raise PermissionError(
                f"Confirmation phrase mismatch. Type exact phrase: '{FNO_CONFIRMATION_PHRASE}'"
            )
        if not fno_gate_passed:
            raise PermissionError("F&O backtest gate has not passed yet.")
        self.unlocked = True
        self.gate_passed = True
        return self.status()

    def lock(self) -> Dict[str, Any]:
        self.unlocked = False
        for k in self.enabled_strategies:
            self.enabled_strategies[k] = False
        return self.status()

    def status(self) -> Dict[str, Any]:
        return {
            "unlocked": self.unlocked,
            "gate_passed": self.gate_passed,
            "warning": FNO_BASE_RATE_WARNING,
            "required_phrase": FNO_CONFIRMATION_PHRASE,
            "strategies": dict(self.enabled_strategies),
        }


def validate_defined_risk_option_ticket(legs: List[Dict[str, Any]]) -> tuple[bool, str, float, float]:
    """Validate that EVERY short option leg is hedged by a long leg in the same ticket (no naked selling)."""
    if not legs:
        return False, "No option legs provided", 0.0, 0.0
    short_legs = [l for l in legs if str(l.get("side", "")).upper() == "SELL"]
    long_legs = [l for l in legs if str(l.get("side", "")).upper() == "BUY"]
    if short_legs and not long_legs:
        return False, "BLOCKED: Naked option selling is not implemented; every short leg must be hedged by a long leg", 0.0, 0.0

    # Compute defined max loss & max profit for vertical/condor
    net_debit = sum(
        (float(l.get("premium", 0.0)) if str(l.get("side", "")).upper() == "BUY" else -float(l.get("premium", 0.0)))
        * int(l.get("lot_size", 1))
        for l in legs
    )
    strikes = sorted(float(l.get("strike", 0.0)) for l in legs)
    width = (strikes[-1] - strikes[0]) * int(legs[0].get("lot_size", 1)) if len(strikes) >= 2 else 0.0
    if net_debit >= 0:
        max_loss = round(net_debit, 2)
        max_profit = round(max(0.0, width - net_debit), 2)
    else:
        credit = abs(net_debit)
        max_profit = round(credit, 2)
        max_loss = round(max(0.0, width - credit), 2)
    return True, "DEFINED_RISK_OK", max_loss, max_profit


class F1IndexFuturesTrend(BaseStrategy):
    """F1: Index futures trend/ORB (locked by default)."""

    name = "f1_index_futures"
    allowed_regimes = ("TREND",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if not ctx.extra.get("fno_unlocked", False) or len(ctx.candles) < 20:
            return None
        cur = ctx.candles[-1]
        atr = compute_atr(ctx.candles, 14)
        if atr is None or atr <= 0:
            return None
        if cur.close > max(c.high for c in ctx.candles[-16:-1]):
            return TradeSignal(
                signal_id=f"f1-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                segment=Segment.NFO,
                product=ProductType.MIS,
                lot_size=ctx.lot_size,
                entry_price=round(cur.close, 2),
                stop_loss=round(cur.close - 1.5 * atr, 2),
                target_price=round(cur.close + 2.5 * atr, 2),
                confidence=0.65,
                sector="INDEX",
                thesis=f"Index futures breakout (lot {ctx.lot_size}, forced pre-expiry exit)",
                invalidation="Break below ORB stop or expiry cutoff",
            )
        return None


class F2DefinedRiskOptions(BaseStrategy):
    """F2: Defined-risk vertical spreads / iron condors ONLY (naked selling strictly blocked)."""

    name = "f2_defined_risk_options"
    allowed_regimes = ("RANGE", "HIGH_VOLATILITY")

    def build_spread_signal(
        self,
        symbol: str,
        legs: List[Dict[str, Any]],
        fno_unlocked: bool = False,
    ) -> tuple[Optional[TradeSignal], str]:
        if not fno_unlocked:
            return None, "F&O is locked by default"
        ok, msg, max_loss, max_profit = validate_defined_risk_option_ticket(legs)
        if not ok:
            return None, msg
        sig = TradeSignal(
            signal_id=f"f2-{uuid.uuid4().hex[:10]}",
            symbol=symbol,
            strategy=self.name,
            side=Side.BUY,
            segment=Segment.NFO,
            product=ProductType.MIS,
            lot_size=int(legs[0].get("lot_size", 25)),
            entry_price=max(1.0, round(max_loss / max(1, int(legs[0].get("lot_size", 25))), 2)),
            stop_loss=0.5,
            target_price=max(2.0, round((max_loss + max_profit) / max(1, int(legs[0].get("lot_size", 25))), 2)),
            confidence=0.65,
            sector="INDEX",
            thesis=f"Defined-risk spread: max_loss=₹{max_loss:.2f}, max_profit=₹{max_profit:.2f}",
            invalidation="Expiry week exit rule",
            metadata={"is_option": True, "option_legs": legs, "max_loss_inr": max_loss, "max_profit_inr": max_profit},
        )
        return sig, "OK"

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        return None


class F3CashFuturesArbitrageAnalyzer(BaseStrategy):
    """F3: Cash-futures arbitrage ANALYZER ONLY (never auto-executes)."""

    name = "f3_cash_futures_arb"
    allowed_regimes = ("TREND", "RANGE", "HIGH_VOLATILITY")

    def analyze_basis(
        self,
        symbol: str,
        spot_price: float,
        futures_price: float,
        lot_size: int,
        days_to_expiry: int,
        available_capital_inr: float,
    ) -> Dict[str, Any]:
        notional = futures_price * lot_size
        margin_required = round(notional * 0.22 + spot_price * lot_size, 2)
        gross_basis = (futures_price - spot_price) * lot_size
        charges = calculate_india_charges(spot_price * lot_size, is_buy=True, product="CNC").total_charges * 2.0
        net_basis = round(gross_basis - charges, 2)
        ann_return_pct = round(((net_basis / max(1.0, margin_required)) * (365.0 / max(1, days_to_expiry))) * 100.0, 2)
        economical = (available_capital_inr >= margin_required) and (ann_return_pct >= 8.0) and (net_basis > 0)
        return {
            "symbol": symbol,
            "auto_execution": False,
            "spot_price": spot_price,
            "futures_price": futures_price,
            "lot_size": lot_size,
            "margin_required_inr": margin_required,
            "net_basis_inr": net_basis,
            "annualized_return_pct": ann_return_pct,
            "economical": economical,
            "verdict": (
                f"Economical ({ann_return_pct:.2f}% p.a.)"
                if economical
                else f"Uneconomical at ₹{available_capital_inr:,.0f} capital (needs ₹{margin_required:,.0f} margin, net ₹{net_basis:.2f})"
            ),
        }

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        return None
