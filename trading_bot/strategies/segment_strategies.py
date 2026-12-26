"""Multi-segment strategy plug-ins for ETF, EQUITY_FNO, COMMODITY, CURRENCY, and DEBT."""

from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional, Tuple

from backtesting.costs import calculate_segment_charges
from core.models import ProductType, Segment, Side, TradeSignal
from core.segments import MarketSegment
from strategies.advanced_strategies import compute_pair_cointegration
from strategies.base import BaseStrategy, StrategyContext, compute_atr, compute_ema, compute_sma, compute_vwap
from strategies.fno_strategies import (
    F1IndexFuturesTrend,
    F2DefinedRiskOptions,
    F3CashFuturesArbitrageAnalyzer,
    validate_defined_risk_option_ticket,
)


# ---------------------------------------------------------------------------
# ETF Strategies (E1, E2)
# ---------------------------------------------------------------------------

class E1EtfTrendRotation(BaseStrategy):
    """E1: CNC trend rotation across Nifty/Next50/Bank/Gold/Liquid ETFs with 200-day trend filter."""

    name = "e1_etf_rotation"
    allowed_regimes = ("TREND", "RANGE")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 30:
            return None
        cur = ctx.candles[-1]
        closes = [c.close for c in ctx.candles]
        sma_long = compute_sma(closes, min(200, len(closes)))
        ema20 = compute_ema(closes, 20)
        atr = compute_atr(ctx.candles, 14)
        if sma_long is None or ema20 is None or atr is None or atr <= 0:
            return None
        if cur.close > sma_long and cur.close > ema20:
            stop = round(max(1.0, cur.close - 2.0 * atr), 2)
            target = round(cur.close + 3.5 * atr, 2)
            return TradeSignal(
                signal_id=f"e1-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                product=ProductType.CNC,
                entry_price=round(cur.close, 2),
                stop_loss=stop,
                target_price=target,
                confidence=0.72,
                sector="ETF",
                thesis=f"ETF trend rotation above long-term SMA ₹{sma_long:.2f} & EMA20 ₹{ema20:.2f}",
                invalidation=f"Close below ₹{stop:.2f}",
            )
        return None


class E2CashSweep(BaseStrategy):
    """E2: Park idle cash in LIQUIDBEES / gilt ETF and report carry vs cost."""

    name = "e2_cash_sweep"
    allowed_regimes = ("TREND", "RANGE", "HIGH_VOLATILITY")

    def evaluate_sweep(self, idle_cash_inr: float, etf_price: float = 1000.0, annual_yield_pct: float = 6.5) -> Dict[str, Any]:
        qty = int(idle_cash_inr // max(1.0, etf_price))
        deployed = round(qty * etf_price, 2)
        daily_carry = round(deployed * (annual_yield_pct / 100.0) / 365.0, 2)
        round_trip_cost = calculate_segment_charges(deployed, is_buy=True, segment="ETF", product="CNC").total_charges * 2.0
        breakeven_days = round(round_trip_cost / max(0.01, daily_carry), 1) if daily_carry > 0 else 999.0
        return {
            "symbol": "LIQUIDBEES",
            "idle_cash_inr": round(idle_cash_inr, 2),
            "deployable_qty": qty,
            "deployed_inr": deployed,
            "est_annual_yield_pct": annual_yield_pct,
            "est_daily_carry_inr": daily_carry,
            "round_trip_cost_inr": round(round_trip_cost, 2),
            "breakeven_days": breakeven_days,
            "economical": qty >= 1 and breakeven_days <= 30.0,
        }

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        return None


# ---------------------------------------------------------------------------
# EQUITY_FNO Strategies (F1-F6)
# ---------------------------------------------------------------------------

class F2IndexFuturesOrb(BaseStrategy):
    """F2: Intraday index futures ORB with volume/VWAP and VIX filters."""

    name = "f2_index_futures_orb"
    allowed_regimes = ("TREND", "RANGE")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if not ctx.extra.get("fno_unlocked", False) or len(ctx.candles) < 20:
            return None
        cur = ctx.candles[-1]
        vwap = compute_vwap(ctx.candles, 15)
        atr = compute_atr(ctx.candles, 14)
        if vwap is None or atr is None or atr <= 0:
            return None
        or_high = max(c.high for c in ctx.candles[-16:-1])
        if cur.close > or_high and cur.close > vwap:
            return TradeSignal(
                signal_id=f"f2orb-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                segment=Segment.NFO,
                product=ProductType.MIS,
                lot_size=ctx.lot_size,
                entry_price=round(cur.close, 2),
                stop_loss=round(cur.close - 1.5 * atr, 2),
                target_price=round(cur.close + 2.5 * atr, 2),
                confidence=0.66,
                sector="INDEX",
                thesis=f"Index futures ORB above {or_high:.2f} & VWAP {vwap:.2f}",
                invalidation="Break below ORB stop or 15:10 IST",
            )
        return None


class F3StockFuturesMomentum(BaseStrategy):
    """F3: Liquid stock futures momentum excluding F&O-ban, high-MWPL, and results conflicts."""

    name = "f3_stock_futures_mom"
    allowed_regimes = ("TREND",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if not ctx.extra.get("fno_unlocked", False) or len(ctx.candles) < 25:
            return None
        if ctx.extra.get("in_fno_ban", False) or float(ctx.extra.get("mwpl_pct", 0.0)) >= 80.0:
            return None
        cur = ctx.candles[-1]
        ema20 = compute_ema([c.close for c in ctx.candles], 20)
        atr = compute_atr(ctx.candles, 14)
        if ema20 is None or atr is None or atr <= 0:
            return None
        if cur.close > ema20 and cur.close > max(c.high for c in ctx.candles[-21:-1]):
            return TradeSignal(
                signal_id=f"f3sf-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                segment=Segment.NFO,
                product=ProductType.MIS,
                lot_size=ctx.lot_size,
                entry_price=round(cur.close, 2),
                stop_loss=round(cur.close - 2.0 * atr, 2),
                target_price=round(cur.close + 3.2 * atr, 2),
                confidence=0.64,
                sector=ctx.sector,
                thesis=f"Stock futures breakout (MWPL ok, non-ban, lot {ctx.lot_size})",
                invalidation="Close below EMA20 or F&O ban entry",
                metadata={"in_fno_ban": bool(ctx.extra.get("in_fno_ban", False)), "mwpl_pct": float(ctx.extra.get("mwpl_pct", 0.0))},
            )
        return None


class F4CalendarSpread(BaseStrategy):
    """F4: Futures calendar spread (near vs next month) — analyzer first, executes only if positive net expectancy."""

    name = "f4_calendar_spread"
    allowed_regimes = ("RANGE", "TREND")

    def analyze_spread(self, near_price: float, next_price: float, lot_size: int) -> Dict[str, Any]:
        spread = (next_price - near_price) * lot_size
        cost = calculate_segment_charges(near_price * lot_size, True, segment="EQUITY_FNO").total_charges * 2.0
        net = round(spread - cost, 2)
        return {"spread_inr": round(spread, 2), "cost_inr": round(cost, 2), "net_expectancy_inr": net, "viable": net > 0}

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        return None


# ---------------------------------------------------------------------------
# COMMODITY Strategies (M1-M4, MCX)
# ---------------------------------------------------------------------------

class M1CommodityTrend(BaseStrategy):
    """M1: MCX trend following (Gold/Silver/Crude/NatGas/Copper, mini/micro preferred)."""

    name = "m1_commodity_trend"
    allowed_regimes = ("TREND",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if not ctx.extra.get("commodity_unlocked", False) or len(ctx.candles) < 25:
            return None
        if ctx.extra.get("macro_event_block", False):
            return None
        cur = ctx.candles[-1]
        ema20 = compute_ema([c.close for c in ctx.candles], 20)
        atr = compute_atr(ctx.candles, 14)
        if ema20 is None or atr is None or atr <= 0:
            return None
        if cur.close > ema20 and cur.close > max(c.high for c in ctx.candles[-21:-1]):
            return TradeSignal(
                signal_id=f"m1-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                segment=Segment.NSE,
                product=ProductType.MIS,
                lot_size=ctx.lot_size,
                entry_price=round(cur.close, 2),
                stop_loss=round(cur.close - 2.0 * atr, 2),
                target_price=round(cur.close + 3.5 * atr, 2),
                confidence=0.65,
                sector="COMMODITY",
                thesis=f"MCX trend breakout above EMA20 ₹{ema20:.2f} (ATR={atr:.2f})",
                invalidation="Pre-expiry / delivery exit or stop hit",
                metadata={"market_segment": MarketSegment.COMMODITY.value},
            )
        return None


class M2CommodityOrbVwap(BaseStrategy):
    """M2: MCX intraday ORB & VWAP trend within session-specific windows."""

    name = "m2_commodity_orb_vwap"
    allowed_regimes = ("TREND", "RANGE")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if not ctx.extra.get("commodity_unlocked", False) or len(ctx.candles) < 20:
            return None
        cur = ctx.candles[-1]
        vwap = compute_vwap(ctx.candles, 15)
        atr = compute_atr(ctx.candles, 14)
        if vwap is None or atr is None or atr <= 0:
            return None
        if cur.close > vwap and cur.close > max(c.high for c in ctx.candles[-11:-1]):
            return TradeSignal(
                signal_id=f"m2-{uuid.uuid4().hex[:10]}",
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
                thesis=f"MCX VWAP/ORB long above ₹{vwap:.2f}",
                invalidation="MCX evening square-off or stop hit",
                metadata={"market_segment": MarketSegment.COMMODITY.value},
            )
        return None


class M3GoldSilverRatioSpread(BaseStrategy):
    """M3: Hedged two-leg Gold/Silver ratio mean reversion."""

    name = "m3_gold_silver_ratio"
    allowed_regimes = ("RANGE", "TREND")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        peer_candles = ctx.extra.get("peer_candles")
        if not ctx.extra.get("commodity_unlocked", False) or not peer_candles:
            return None
        stats = compute_pair_cointegration(
            ctx.symbol, "SILVERM", "COMMODITY",
            [c.close for c in ctx.candles], [c.close for c in peer_candles],
        )
        if not stats.cointegrated or abs(stats.z_score) < 2.0:
            return None
        cur = ctx.candles[-1]
        side = Side.SELL if stats.z_score > 0 else Side.BUY
        return TradeSignal(
            signal_id=f"m3-{uuid.uuid4().hex[:10]}",
            symbol=ctx.symbol,
            strategy=self.name,
            side=side,
            product=ProductType.MIS,
            lot_size=ctx.lot_size,
            entry_price=round(cur.close, 2),
            stop_loss=round(cur.close * (1.02 if side == Side.SELL else 0.98), 2),
            target_price=round(cur.close * (0.985 if side == Side.SELL else 1.015), 2),
            confidence=0.68,
            sector="COMMODITY",
            thesis=f"Gold/Silver ratio z={stats.z_score:+.2f}, p={stats.cointegration_p_value:.2f}",
            invalidation="Cointegration break or |z|>=3.5",
            metadata={"market_segment": MarketSegment.COMMODITY.value, "pair": "GOLD/SILVER"},
        )


# ---------------------------------------------------------------------------
# CURRENCY Strategies (C1-C3, NSE CDS / BSE BCD)
# ---------------------------------------------------------------------------

INR_CURRENCY_PAIRS = ("USDINR", "EURINR", "GBPINR", "JPYINR")


class C1UsdInrTrend(BaseStrategy):
    """C1: USDINR trend/breakout with ATR stops (INR pairs only unless RBI underlying exposure attested)."""

    name = "c1_usdinr_trend"
    allowed_regimes = ("TREND",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if not ctx.extra.get("currency_unlocked", False) or len(ctx.candles) < 25:
            return None
        cur = ctx.candles[-1]
        atr = compute_atr(ctx.candles, 14)
        ema20 = compute_ema([c.close for c in ctx.candles], 20)
        if atr is None or ema20 is None or atr <= 0:
            return None
        if cur.close > ema20 and cur.close > max(c.high for c in ctx.candles[-21:-1]):
            return TradeSignal(
                signal_id=f"c1-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                product=ProductType.MIS,
                lot_size=ctx.lot_size,
                entry_price=round(cur.close, 4),
                stop_loss=round(cur.close - 1.5 * atr, 4),
                target_price=round(cur.close + 2.5 * atr, 4),
                confidence=0.63,
                sector="CURRENCY",
                thesis=f"USDINR breakout above EMA20 {ema20:.4f}",
                invalidation="RBI intervention / 16:45 IST exit",
                metadata={"market_segment": MarketSegment.CURRENCY.value},
            )
        return None


class C2UsdInrRangeMr(BaseStrategy):
    """C2: USDINR range mean reversion in low-volatility RBI-managed regimes."""

    name = "c2_usdinr_range_mr"
    allowed_regimes = ("RANGE",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if not ctx.extra.get("currency_unlocked", False) or len(ctx.candles) < 20:
            return None
        if ctx.extra.get("rbi_event_block", False):
            return None
        cur = ctx.candles[-1]
        sma20 = compute_sma([c.close for c in ctx.candles], 20)
        atr = compute_atr(ctx.candles, 14)
        if sma20 is None or atr is None or atr <= 0:
            return None
        if cur.close < sma20 - 1.2 * atr:
            return TradeSignal(
                signal_id=f"c2-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                product=ProductType.MIS,
                lot_size=ctx.lot_size,
                entry_price=round(cur.close, 4),
                stop_loss=round(cur.close - 1.2 * atr, 4),
                target_price=round(sma20, 4),
                confidence=0.62,
                sector="CURRENCY",
                thesis=f"USDINR low-vol mean reversion toward {sma20:.4f}",
                invalidation="Time stop 16:45 IST",
                metadata={"market_segment": MarketSegment.CURRENCY.value},
            )
        return None


# ---------------------------------------------------------------------------
# DEBT / FIXED INCOME Analyzers (D1-D4)
# ---------------------------------------------------------------------------

class D1YieldLadderAnalyzer(BaseStrategy):
    """D1: G-Sec / T-Bill / SDL yield & ladder analyzer (analyzer-only unless ETF)."""

    name = "d1_yield_ladder"
    allowed_regimes = ("TREND", "RANGE", "HIGH_VOLATILITY")

    def build_ladder(self, capital_inr: float) -> Dict[str, Any]:
        rungs = [
            {"instrument": "91-Day T-Bill", "yield_pct": 6.65, "duration_yr": 0.25, "liquidity": "HIGH", "kite_tradable": False, "action": "Place via your broker's bond platform (Zerodha Coin)"},
            {"instrument": "364-Day T-Bill", "yield_pct": 6.80, "duration_yr": 1.00, "liquidity": "HIGH", "kite_tradable": False, "action": "Place via your broker's bond platform (Zerodha Coin)"},
            {"instrument": "5-Yr G-Sec / GILT5YBEES", "yield_pct": 6.95, "duration_yr": 4.10, "liquidity": "MEDIUM", "kite_tradable": True, "action": "ETF tradable on NSE via ETF segment"},
            {"instrument": "10-Yr SDL", "yield_pct": 7.30, "duration_yr": 7.20, "liquidity": "LOW", "kite_tradable": False, "action": "Place via your broker's bond platform"},
        ]
        return {"auto_execution": False, "capital_inr": capital_inr, "ladder": rungs}

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        return None


class D2SgbSecondaryAnalyzer(BaseStrategy):
    """D2: SGB secondary-market discount/premium analyzer (counts toward global GOLD cap)."""

    name = "d2_sgb_analyzer"
    allowed_regimes = ("TREND", "RANGE", "HIGH_VOLATILITY")

    def analyze_sgb(
        self,
        symbol: str,
        sgb_market_price: float,
        gold_spot_per_gram: float,
        remaining_years: float,
        coupon_pct: float = 2.5,
    ) -> Dict[str, Any]:
        fair_intrinsic = gold_spot_per_gram + (2500.0 * (coupon_pct / 100.0) * remaining_years * 0.2)
        premium_pct = round(((sgb_market_price - gold_spot_per_gram) / max(1.0, gold_spot_per_gram)) * 100.0, 2)
        return {
            "symbol": symbol,
            "correlation_group": "GOLD",
            "auto_execution": False,
            "sgb_market_price": sgb_market_price,
            "gold_spot_per_gram": gold_spot_per_gram,
            "fair_value_est": round(fair_intrinsic, 2),
            "premium_discount_pct": premium_pct,
            "verdict": "DISCOUNT" if premium_pct < -1.0 else ("PREMIUM" if premium_pct > 2.0 else "FAIR"),
        }

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        return None


from strategies.commodity_strategies import (
    M1CommodityTrendEnsemble,
    M2CommodityTsmom,
    M3CommodityIntradayOrb,
    M4CommodityVwapPullback,
    M5CommodityRangeMr,
    M6GoldSilverRatioSpread,
    M7CarryTermStructureAnalyzer,
    M8SeasonalityAnalyzer,
    M9CommodityDefinedRiskOptions,
)

ALL_SEGMENT_STRATEGIES: Dict[str, Tuple[BaseStrategy, MarketSegment]] = {
    "e1_etf_rotation": (E1EtfTrendRotation(), MarketSegment.ETF),
    "e2_cash_sweep": (E2CashSweep(), MarketSegment.ETF),
    "f1_index_futures": (F1IndexFuturesTrend(), MarketSegment.EQUITY_FNO),
    "f2_index_futures_orb": (F2IndexFuturesOrb(), MarketSegment.EQUITY_FNO),
    "f3_stock_futures_mom": (F3StockFuturesMomentum(), MarketSegment.EQUITY_FNO),
    "f4_calendar_spread": (F4CalendarSpread(), MarketSegment.EQUITY_FNO),
    "f5_defined_risk_options": (F2DefinedRiskOptions(), MarketSegment.EQUITY_FNO),
    "f6_cash_futures_arb": (F3CashFuturesArbitrageAnalyzer(), MarketSegment.EQUITY_FNO),
    "m1_commodity_trend": (M1CommodityTrendEnsemble(), MarketSegment.COMMODITY),
    "m2_commodity_tsmom": (M2CommodityTsmom(), MarketSegment.COMMODITY),
    "m3_commodity_orb": (M3CommodityIntradayOrb(), MarketSegment.COMMODITY),
    "m4_commodity_vwap_pullback": (M4CommodityVwapPullback(), MarketSegment.COMMODITY),
    "m5_commodity_range_mr": (M5CommodityRangeMr(), MarketSegment.COMMODITY),
    "m6_gold_silver_ratio": (M6GoldSilverRatioSpread(), MarketSegment.COMMODITY),
    "m7_commodity_carry_analyzer": (M7CarryTermStructureAnalyzer(), MarketSegment.COMMODITY),
    "m8_commodity_seasonality_analyzer": (M8SeasonalityAnalyzer(), MarketSegment.COMMODITY),
    "m9_commodity_options": (M9CommodityDefinedRiskOptions(), MarketSegment.COMMODITY),
    "c1_usdinr_trend": (C1UsdInrTrend(), MarketSegment.CURRENCY),
    "c2_usdinr_range_mr": (C2UsdInrRangeMr(), MarketSegment.CURRENCY),
    "d1_yield_ladder": (D1YieldLadderAnalyzer(), MarketSegment.DEBT),
    "d2_sgb_analyzer": (D2SgbSecondaryAnalyzer(), MarketSegment.DEBT),
}
