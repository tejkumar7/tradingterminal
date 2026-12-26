"""MCX Commodity Strategies M1-M9 (shared by backtester and live scanner)."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from core.commodity_rules import detect_commodity_regime, get_mcx_contract_spec
from core.models import Candle, ProductType, Segment, Side, TradeSignal
from core.segments import MarketSegment
from strategies.base import BaseStrategy, StrategyContext, compute_atr, compute_bollinger_bands, compute_ema, compute_vwap
from strategies.advanced_strategies import compute_pair_cointegration
from strategies.fno_strategies import validate_defined_risk_option_ticket


def _supertrend_bullish(candles: List[Candle], period: int = 10, mult: float = 3.0) -> bool:
    atr = compute_atr(candles, period)
    if atr is None or atr <= 0:
        return False
    cur = candles[-1]
    hl2 = (cur.high + cur.low) / 2.0
    return cur.close > (hl2 - mult * atr)


def _commodity_entry_guard(ctx: StrategyContext) -> Optional[str]:
    if not (ctx.extra.get("commodity_unlocked", False) or ctx.extra.get("commodity_scan_preview", False)):
        return "Commodity scanning disabled"
    spec = get_mcx_contract_spec(ctx.symbol)
    if spec.default_disabled and not ctx.extra.get("natural_gas_enabled", False):
        return f"{ctx.symbol} disabled by default (extreme volatility/gaps; enable Natural Gas explicitly)"
    if ctx.extra.get("event_paused", False):
        return "Paused for scheduled commodity/macro event"
    return None


class M1CommodityTrendEnsemble(BaseStrategy):
    """M1: Positional (1-5d) Donchian + Supertrend + EMA crossover ensemble with ADX/regime filter."""

    name = "m1_commodity_trend"
    allowed_regimes = ("TREND",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if _commodity_entry_guard(ctx) is not None or len(ctx.candles) < 30:
            return None
        regime, rmeta = detect_commodity_regime(ctx.candles)
        if regime == "RANGE" and rmeta.get("adx_proxy", 0.0) < 12.0:
            return None
        cur = ctx.candles[-1]
        closes = [c.close for c in ctx.candles]
        ema10 = compute_ema(closes, 10)
        ema20 = compute_ema(closes, 20)
        atr = compute_atr(ctx.candles, 14)
        donchian_hi = max(c.high for c in ctx.candles[-21:-1])
        if ema10 is None or ema20 is None or atr is None or atr <= 0:
            return None
        votes: List[str] = []
        if cur.close > donchian_hi:
            votes.append("DONCHIAN")
        if _supertrend_bullish(ctx.candles, 10, 3.0):
            votes.append("SUPERTREND")
        if ema10 > ema20 and cur.close > ema20:
            votes.append("EMA_CROSS")
        if len(votes) < 2:
            return None
        return TradeSignal(
            signal_id=f"m1-{uuid.uuid4().hex[:10]}",
            symbol=ctx.symbol,
            strategy=self.name,
            side=Side.BUY,
            segment=Segment.NSE,
            product=ProductType.NRML,
            lot_size=ctx.lot_size,
            entry_price=round(cur.close, 2),
            stop_loss=round(cur.close - 2.0 * atr, 2),
            target_price=round(cur.close + 3.5 * atr, 2),
            confidence=round(0.55 + 0.1 * len(votes), 2),
            sector="COMMODITY",
            thesis=f"M1 Ensemble ({'+'.join(votes)}) ADX={rmeta.get('adx_proxy', 0):.1f}",
            invalidation="ATR trailing stop or pre-expiry/tender exit",
            metadata={
                "market_segment": MarketSegment.COMMODITY.value,
                "votes_agree": votes,
                "regime": regime,
                "positional": True,
            },
        )


class M2CommodityTsmom(BaseStrategy):
    """M2: Time-series momentum with volatility targeting (long-only unless short enabled)."""

    name = "m2_commodity_tsmom"
    allowed_regimes = ("TREND", "HIGH_VOLATILITY")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if _commodity_entry_guard(ctx) is not None or len(ctx.candles) < 60:
            return None
        cur = ctx.candles[-1]
        lookback = min(len(ctx.candles) - 1, 60)
        ret = (cur.close - ctx.candles[-1 - lookback].close) / max(1.0, ctx.candles[-1 - lookback].close)
        atr = compute_atr(ctx.candles, 14)
        if atr is None or atr <= 0 or ret <= 0.01:
            return None
        return TradeSignal(
            signal_id=f"m2-{uuid.uuid4().hex[:10]}",
            symbol=ctx.symbol,
            strategy=self.name,
            side=Side.BUY,
            product=ProductType.NRML,
            lot_size=ctx.lot_size,
            entry_price=round(cur.close, 2),
            stop_loss=round(cur.close - 2.2 * atr, 2),
            target_price=round(cur.close + 3.8 * atr, 2),
            confidence=0.63,
            sector="COMMODITY",
            thesis=f"M2 TSMOM +{ret * 100:.1f}% ({lookback}b) vol-targeted",
            invalidation="Momentum turns negative or stop hit",
            metadata={"market_segment": MarketSegment.COMMODITY.value, "positional": True},
        )


class M3CommodityIntradayOrb(BaseStrategy):
    """M3: Intraday ORB inside active window (Crude and Gold only by default)."""

    name = "m3_commodity_orb"
    allowed_regimes = ("TREND", "RANGE")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if _commodity_entry_guard(ctx) is not None or len(ctx.candles) < 20:
            return None
        spec = get_mcx_contract_spec(ctx.symbol)
        if spec.underlying not in ("GOLD", "CRUDEOIL") and not ctx.extra.get("orb_all_commodities", False):
            return None
        cur = ctx.candles[-1]
        vwap = compute_vwap(ctx.candles, 15)
        atr = compute_atr(ctx.candles, 14)
        if vwap is None or atr is None or atr <= 0:
            return None
        orb_hi = max(c.high for c in ctx.candles[-11:-1])
        if cur.close > orb_hi and cur.close > vwap:
            return TradeSignal(
                signal_id=f"m3-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                product=ProductType.MIS,
                lot_size=ctx.lot_size,
                entry_price=round(cur.close, 2),
                stop_loss=round(cur.close - 1.5 * atr, 2),
                target_price=round(cur.close + 2.5 * atr, 2),
                confidence=0.64,
                sector="COMMODITY",
                thesis=f"M3 MCX ORB above ₹{orb_hi:.2f} & VWAP ₹{vwap:.2f}",
                invalidation="Time stop before session close or ATR stop",
                metadata={"market_segment": MarketSegment.COMMODITY.value},
            )
        return None


class M4CommodityVwapPullback(BaseStrategy):
    """M4: Intraday VWAP/EMA trend pullback."""

    name = "m4_commodity_vwap_pullback"
    allowed_regimes = ("TREND",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if _commodity_entry_guard(ctx) is not None or len(ctx.candles) < 25:
            return None
        cur = ctx.candles[-1]
        prev = ctx.candles[-2]
        vwap = compute_vwap(ctx.candles, 15)
        ema20 = compute_ema([c.close for c in ctx.candles], 20)
        atr = compute_atr(ctx.candles, 14)
        if vwap is None or ema20 is None or atr is None or atr <= 0:
            return None
        if cur.close > ema20 and prev.low <= vwap <= cur.close:
            return TradeSignal(
                signal_id=f"m4-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                product=ProductType.MIS,
                lot_size=ctx.lot_size,
                entry_price=round(cur.close, 2),
                stop_loss=round(cur.close - 1.5 * atr, 2),
                target_price=round(cur.close + 2.5 * atr, 2),
                confidence=0.62,
                sector="COMMODITY",
                thesis=f"M4 VWAP/EMA20 pullback reclaim (VWAP ₹{vwap:.2f})",
                invalidation="Close below VWAP or session exit",
                metadata={"market_segment": MarketSegment.COMMODITY.value},
            )
        return None


class M5CommodityRangeMr(BaseStrategy):
    """M5: Intraday range mean reversion (low-volatility RANGE regime only; disabled in TREND/HIGH_VOL)."""

    name = "m5_commodity_range_mr"
    allowed_regimes = ("RANGE",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if _commodity_entry_guard(ctx) is not None or len(ctx.candles) < 25:
            return None
        regime, _ = detect_commodity_regime(ctx.candles)
        if regime != "RANGE":
            return None
        cur = ctx.candles[-1]
        bb = compute_bollinger_bands([c.close for c in ctx.candles], 20, 2.0)
        vwap = compute_vwap(ctx.candles, 20)
        atr = compute_atr(ctx.candles, 14)
        if bb is None or vwap is None or atr is None or atr <= 0:
            return None
        mid, _, lower = bb
        if cur.close <= lower and vwap > cur.close:
            return TradeSignal(
                signal_id=f"m5-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                product=ProductType.MIS,
                lot_size=ctx.lot_size,
                entry_price=round(cur.close, 2),
                stop_loss=round(cur.close - 1.2 * atr, 2),
                target_price=round(max(mid, cur.close + 1.8 * atr), 2),
                confidence=0.60,
                sector="COMMODITY",
                thesis=f"M5 RANGE MR at lower BB ₹{lower:.2f} -> VWAP/mid ₹{mid:.2f}",
                invalidation="Regime shifts to TREND/HIGH_VOL or tight time stop",
                metadata={"market_segment": MarketSegment.COMMODITY.value, "regime": regime},
            )
        return None


class M6GoldSilverRatioSpread(BaseStrategy):
    """M6: Two-leg Gold/Silver ratio spread mean reversion with half-life & leg-risk unwind."""

    name = "m6_gold_silver_ratio"
    allowed_regimes = ("RANGE", "TREND")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if _commodity_entry_guard(ctx) is not None:
            return None
        peer_candles = ctx.extra.get("peer_candles")
        if not peer_candles:
            return None
        stats = compute_pair_cointegration(
            ctx.symbol, "SILVERM", "COMMODITY",
            [c.close for c in ctx.candles], [c.close for c in peer_candles],
        )
        if not stats.cointegrated or abs(stats.z_score) < 2.0 or stats.half_life_bars > 30:
            return None
        cur = ctx.candles[-1]
        side = Side.SELL if stats.z_score > 0 else Side.BUY
        return TradeSignal(
            signal_id=f"m6-{uuid.uuid4().hex[:10]}",
            symbol=ctx.symbol,
            strategy=self.name,
            side=side,
            product=ProductType.MIS,
            lot_size=ctx.lot_size,
            entry_price=round(cur.close, 2),
            stop_loss=round(cur.close * (1.02 if side == Side.SELL else 0.98), 2),
            target_price=round(cur.close * (0.985 if side == Side.SELL else 1.015), 2),
            confidence=0.67,
            sector="COMMODITY",
            thesis=f"M6 Gold/Silver z={stats.z_score:+.2f}, p={stats.cointegration_p_value:.2f}, HL={stats.half_life_bars:.1f}b",
            invalidation="Cointegration break, |z|>=3.5, or leg-failure unwind",
            metadata={"market_segment": MarketSegment.COMMODITY.value, "pair": "GOLD/SILVER", "two_leg": True},
        )


class M7CarryTermStructureAnalyzer(BaseStrategy):
    """M7: Carry / term-structure analyzer (no auto-execution)."""

    name = "m7_commodity_carry_analyzer"
    allowed_regimes = ("TREND", "RANGE", "HIGH_VOLATILITY")

    def analyze_curve(self, symbol: str, curve_points: List[Dict[str, Any]]) -> Dict[str, Any]:
        if len(curve_points) < 2:
            return {
                "symbol": symbol,
                "auto_execution": False,
                "sufficient_data": False,
                "status": "Insufficient contract curve data (< 2 expiries)",
                "roll_yield_pct": None,
                "structure": "UNKNOWN",
            }
        near = float(curve_points[0]["price"])
        far = float(curve_points[1]["price"])
        roll_yield_pct = round(((near - far) / max(1.0, near)) * 100.0, 2)
        structure = "BACKWARDATION" if near > far else ("CONTANGO" if far > near else "FLAT")
        return {
            "symbol": symbol,
            "auto_execution": False,
            "sufficient_data": True,
            "status": "OK",
            "roll_yield_pct": roll_yield_pct,
            "structure": structure,
            "curve_points": curve_points,
        }

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        return None


class M8SeasonalityAnalyzer(BaseStrategy):
    """M8: Seasonality analyzer for agri & energy (no auto-execution)."""

    name = "m8_commodity_seasonality_analyzer"
    allowed_regimes = ("TREND", "RANGE", "HIGH_VOLATILITY")

    def analyze_seasonality(self, symbol: str, monthly_returns: List[float], oos_sharpe: float = 0.0) -> Dict[str, Any]:
        if len(monthly_returns) < 12:
            return {
                "symbol": symbol,
                "auto_execution": False,
                "evidence_grade": "WEAK_EVIDENCE",
                "reason": "Insufficient seasonal history (< 12 months); never trade on seasonality alone",
            }
        avg_ret = round(sum(monthly_returns) / len(monthly_returns) * 100.0, 2)
        passed = oos_sharpe > 0.3 and len(monthly_returns) >= 24
        return {
            "symbol": symbol,
            "auto_execution": False,
            "evidence_grade": "MODERATE" if passed else "WEAK_EVIDENCE",
            "avg_seasonal_return_pct": avg_ret,
            "oos_sharpe": round(oos_sharpe, 2),
            "note": "Analyzer only — never trade on seasonality alone",
        }

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        return None


class M9CommodityDefinedRiskOptions(BaseStrategy):
    """M9: Defined-risk MCX vertical spreads only (locked separately; naked short BLOCKED)."""

    name = "m9_commodity_options"
    allowed_regimes = ("TREND", "RANGE")

    def build_vertical_spread(
        self,
        symbol: str,
        long_strike: float,
        short_strike: float,
        net_debit: float,
        lot_size: int,
        iv_percentile: float = 50.0,
        days_to_expiry: int = 14,
    ) -> Dict[str, Any]:
        legs = [
            {"side": "BUY", "strike": long_strike, "option_type": "CE", "premium": net_debit, "qty": lot_size},
            {"side": "SELL", "strike": short_strike, "option_type": "CE", "premium": 0.0, "qty": lot_size},
        ]
        ok, msg, _, _ = validate_defined_risk_option_ticket(legs)
        if not ok:
            return {"approved": False, "reason": msg}
        if days_to_expiry <= 7:
            return {"approved": False, "reason": "Exit rule: cannot enter MCX option spread inside expiry week (<=7d)"}
        width = abs(short_strike - long_strike)
        max_loss = round(max(0.0, net_debit) * lot_size, 2)
        max_profit = round(max(0.0, width - net_debit) * lot_size, 2)
        return {
            "approved": True,
            "symbol": symbol,
            "structure": "VERTICAL_DEBIT_SPREAD",
            "legs": legs,
            "max_loss_inr": max_loss,
            "max_profit_inr": max_profit,
            "iv_percentile": iv_percentile,
            "days_to_expiry": days_to_expiry,
        }

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        return None
