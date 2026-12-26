"""All 9 India cash-equity strategies (S1-S9) sharing the BaseStrategy interface."""

from __future__ import annotations

import uuid
from typing import Dict, Optional

from backtesting.costs import calculate_india_charges
from core.models import OrderType, ProductType, Segment, Side, TradeSignal
from strategies.base import (
    BaseStrategy,
    StrategyContext,
    compute_atr,
    compute_bollinger_bands,
    compute_ema,
    compute_rsi,
    compute_sma,
    compute_vwap,
)


def _make_buy_signal(
    strategy: str,
    ctx: StrategyContext,
    product: ProductType,
    entry: float,
    stop: float,
    target: float,
    confidence: float,
    thesis: str,
    invalidation: str,
    meta: Optional[Dict[str, object]] = None,
) -> TradeSignal:
    return TradeSignal(
        signal_id=uuid.uuid4().hex[:16],
        strategy=strategy,
        symbol=ctx.symbol,
        segment=Segment.NSE,
        side=Side.BUY,
        entry_price=round(entry, 2),
        stop_loss=round(max(1.0, stop), 2),
        target_price=round(target, 2),
        product=product,
        order_type=OrderType.LIMIT,
        confidence=confidence,
        thesis=thesis,
        invalidation_condition=invalidation,
        sector=ctx.sector,
        lot_size=ctx.lot_size,
        metadata=meta or {},
    )


class S1OpeningRangeBreakout(BaseStrategy):
    """S1 (MIS): 15-min Opening Range Breakout with volume, gap, VWAP, and VIX/regime filters."""

    name = "s1_orb"
    allowed_regimes = ("TREND",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 20 or ctx.upcoming_earnings:
            return None
        if float(ctx.extra.get("india_vix", 15.0)) > 24.0:
            return None

        cur = ctx.candles[-1]
        prev_close = ctx.candles[-2].close
        gap_pct = abs(cur.open - prev_close) / prev_close if prev_close > 0 else 0.0
        if gap_pct > 0.035:
            return None

        or_high = max(c.high for c in ctx.candles[-6:-1])
        avg_vol = sum(c.volume for c in ctx.candles[-16:-1]) / 15.0
        vwap = compute_vwap(ctx.candles, 15)
        atr = compute_atr(ctx.candles, 14)
        if vwap is None or atr is None or atr <= 0:
            return None

        if cur.close > or_high and cur.close > vwap and cur.volume >= avg_vol * 1.2:
            stop = cur.close - 1.2 * atr
            target = cur.close + 2.2 * atr
            return _make_buy_signal(
                self.name,
                ctx,
                ProductType.MIS,
                cur.close,
                stop,
                target,
                0.74,
                f"ORB long above {or_high:.2f}, volume {cur.volume / avg_vol:.1f}x avg, VWAP {vwap:.2f}",
                f"Close below VWAP {vwap:.2f} or 15:10 IST MIS exit",
            )
        return None


class S2VwapTrendPullback(BaseStrategy):
    """S2 (MIS): Buy pullbacks to VWAP/EMA9 in intraday uptrends."""

    name = "s2_vwap_pullback"
    allowed_regimes = ("TREND",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 22:
            return None
        closes = [c.close for c in ctx.candles]
        ema9 = compute_ema(closes, 9)
        ema21 = compute_ema(closes, 21)
        vwap = compute_vwap(ctx.candles, 20)
        atr = compute_atr(ctx.candles, 14)
        if ema9 is None or ema21 is None or vwap is None or atr is None or atr <= 0:
            return None

        cur = ctx.candles[-1]
        prev = ctx.candles[-2]
        if ema9 > ema21 and prev.low <= vwap * 1.003 and cur.close > vwap and cur.close > cur.open:
            return _make_buy_signal(
                self.name,
                ctx,
                ProductType.MIS,
                cur.close,
                cur.close - 1.2 * atr,
                cur.close + 2.1 * atr,
                0.70,
                f"VWAP pullback bounce at {vwap:.2f} with EMA9 > EMA21",
                f"Break below {vwap - atr:.2f}",
            )
        return None


class S3IntradayMeanReversion(BaseStrategy):
    """S3 (MIS): VWAP + Bollinger extreme fade in RANGE regimes only."""

    name = "s3_intraday_mr"
    allowed_regimes = ("RANGE",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 22 or ctx.extra.get("regime", "RANGE") != "RANGE":
            return None
        closes = [c.close for c in ctx.candles]
        bb = compute_bollinger_bands(closes, 20, 2.0)
        vwap = compute_vwap(ctx.candles, 20)
        atr = compute_atr(ctx.candles, 14)
        if bb is None or vwap is None or atr is None or atr <= 0:
            return None

        lower_bb, _, _ = bb
        cur = ctx.candles[-1]
        if cur.low <= lower_bb and cur.close > lower_bb and cur.close < vwap:
            stop = cur.close - 1.0 * atr
            target = max(cur.close + 1.8 * atr, vwap)
            return _make_buy_signal(
                self.name,
                ctx,
                ProductType.MIS,
                cur.close,
                stop,
                target,
                0.66,
                f"Range reversion off lower BB {lower_bb:.2f} toward VWAP {vwap:.2f}",
                f"Break below {stop:.2f} or tight time stop",
            )
        return None


class S4RelativeStrengthSwing(BaseStrategy):
    """S4 (CNC): Relative-strength swing momentum vs NIFTY 500 with ATR stops."""

    name = "s4_rs_swing"
    allowed_regimes = ("TREND", "RANGE")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 25 or ctx.upcoming_earnings:
            return None
        closes = [c.close for c in ctx.candles]
        ema20 = compute_ema(closes, 20)
        atr = compute_atr(ctx.candles, 14)
        if ema20 is None or atr is None or atr <= 0:
            return None

        stock_ret = (closes[-1] - closes[-20]) / closes[-20]
        bench_ret = float(ctx.extra.get("benchmark_20d_return", 0.01))
        if stock_ret > bench_ret + 0.03 and closes[-1] > ema20:
            return _make_buy_signal(
                self.name,
                ctx,
                ProductType.CNC,
                closes[-1],
                closes[-1] - 1.5 * atr,
                closes[-1] + 2.8 * atr,
                0.73,
                f"RS swing: 20d return {stock_ret * 100:.1f}% vs NIFTY {bench_ret * 100:.1f}%",
                f"Close below EMA20 {ema20:.2f}",
            )
        return None


class S5DonchianBreakout(BaseStrategy):
    """S5 (CNC): Donchian / 52-week-high breakout with volume expansion."""

    name = "s5_donchian_breakout"
    allowed_regimes = ("TREND",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 25 or ctx.upcoming_earnings:
            return None
        cur = ctx.candles[-1]
        prev_high = max(c.high for c in ctx.candles[-21:-1])
        avg_vol = sum(c.volume for c in ctx.candles[-21:-1]) / 20.0
        atr = compute_atr(ctx.candles, 14)
        if atr is None or atr <= 0:
            return None

        if cur.close > prev_high and cur.volume >= avg_vol * 1.25:
            return _make_buy_signal(
                self.name,
                ctx,
                ProductType.CNC,
                cur.close,
                cur.close - 1.8 * atr,
                cur.close + 3.2 * atr,
                0.72,
                f"Donchian breakout above {prev_high:.2f} on {cur.volume / avg_vol:.1f}x volume",
                f"ATR trailing stop {cur.close - 1.8 * atr:.2f}",
            )
        return None


class S6TrendPullback(BaseStrategy):
    """S6 (CNC): 20/50 EMA pullback inside 200 SMA uptrend with RSI confirmation."""

    name = "s6_trend_pullback"
    allowed_regimes = ("TREND",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 55:
            return None
        closes = [c.close for c in ctx.candles]
        sma_long = compute_sma(closes, min(200, len(closes)))
        ema20 = compute_ema(closes, 20)
        ema50 = compute_ema(closes, 50)
        rsi = compute_rsi(closes, 14)
        atr = compute_atr(ctx.candles, 14)
        if not all(v is not None for v in (sma_long, ema20, ema50, rsi, atr)) or atr <= 0:  # type: ignore[operator]
            return None

        cur = ctx.candles[-1]
        if cur.close > sma_long and ema20 > ema50 and 40.0 <= rsi <= 55.0 and cur.low <= ema20 * 1.01 and cur.close > cur.open:  # type: ignore[operator]
            return _make_buy_signal(
                self.name,
                ctx,
                ProductType.CNC,
                cur.close,
                cur.close - 1.5 * atr,  # type: ignore[operator]
                cur.close + 2.8 * atr,  # type: ignore[operator]
                0.69,
                f"Trend pullback to EMA20 {ema20:.2f} (RSI {rsi:.1f})",
                f"Close below EMA50 {ema50:.2f}",
            )
        return None


class S7Rsi2MeanReversion(BaseStrategy):
    """S7 (CNC): Short-term RSI(2) oversold mean reversion in uptrending large-caps."""

    name = "s7_rsi2_mr"
    allowed_regimes = ("TREND", "RANGE")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 50:
            return None
        closes = [c.close for c in ctx.candles]
        sma_long = compute_sma(closes, min(200, len(closes)))
        rsi2 = compute_rsi(closes, 2)
        atr = compute_atr(ctx.candles, 14)
        if sma_long is None or rsi2 is None or atr is None or atr <= 0:
            return None

        cur = ctx.candles[-1]
        if cur.close > sma_long and rsi2 < 15.0:
            return _make_buy_signal(
                self.name,
                ctx,
                ProductType.CNC,
                cur.close,
                cur.close - 1.4 * atr,
                cur.close + 2.3 * atr,
                0.67,
                f"RSI(2)={rsi2:.1f} oversold above long SMA {sma_long:.2f}",
                f"5-day time stop or break below {cur.close - 1.4 * atr:.2f}",
            )
        return None


class S8PostEarningsDrift(BaseStrategy):
    """S8 (CNC): Post-earnings drift with gap + volume confirmation; never pre-earnings."""

    name = "s8_post_earnings"
    allowed_regimes = ("TREND", "RANGE")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if ctx.upcoming_earnings or len(ctx.candles) < 20 or not ctx.extra.get("post_earnings_beat", False):
            return None
        cur = ctx.candles[-1]
        prev = ctx.candles[-2]
        atr = compute_atr(ctx.candles, 14)
        if atr is None or atr <= 0:
            return None

        gap = (cur.open - prev.close) / prev.close if prev.close > 0 else 0.0
        if gap >= 0.015 and cur.close > cur.open and cur.volume >= prev.volume * 1.3:
            return _make_buy_signal(
                self.name,
                ctx,
                ProductType.CNC,
                cur.close,
                cur.close - 1.6 * atr,
                cur.close + 3.0 * atr,
                0.71,
                f"Post-earnings drift: gap +{gap * 100:.1f}%, vol {cur.volume / max(1, prev.volume):.1f}x",
                f"Gap fill below {prev.close:.2f}",
            )
        return None


class S9SupertrendAtr(BaseStrategy):
    """S9 (CNC): ATR/Supertrend trend following on index-heavyweight stocks."""

    name = "s9_supertrend"
    allowed_regimes = ("TREND",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 25:
            return None
        cur = ctx.candles[-1]
        atr = compute_atr(ctx.candles, 10)
        if atr is None or atr <= 0:
            return None
        hl2 = (cur.high + cur.low) / 2.0
        basic_lower = hl2 - 2.0 * atr
        ema20 = compute_ema([c.close for c in ctx.candles], 20)
        if ema20 is None:
            return None

        if cur.close > ema20 and cur.close > basic_lower + 0.5 * atr:
            return _make_buy_signal(
                self.name,
                ctx,
                ProductType.CNC,
                cur.close,
                basic_lower,
                cur.close + 2.8 * atr,
                0.68,
                f"Supertrend bullish above {basic_lower:.2f} (ATR={atr:.2f})",
                f"Close below Supertrend {basic_lower:.2f}",
            )
        return None


from strategies.advanced_strategies import (
    S10PairsRelativeValue,
    S11LongOnlyRsRotation,
    S12PositionalFactorRotation,
    S13TrendEnsemble,
    S14VcpBreakout,
    S15EmaGoldenMomentum,
    S16BollingerSqueeze,
)
from strategies.fno_strategies import (
    F1IndexFuturesTrend,
    F2DefinedRiskOptions,
    F3CashFuturesArbitrageAnalyzer,
)

ALL_EQUITY_STRATEGIES: Dict[str, BaseStrategy] = {
    "s1_orb": S1OpeningRangeBreakout(),
    "s2_vwap_pullback": S2VwapTrendPullback(),
    "s3_intraday_mr": S3IntradayMeanReversion(),
    "s4_rs_swing": S4RelativeStrengthSwing(),
    "s5_donchian_breakout": S5DonchianBreakout(),
    "s6_trend_pullback": S6TrendPullback(),
    "s7_rsi2_mr": S7Rsi2MeanReversion(),
    "s8_post_earnings": S8PostEarningsDrift(),
    "s9_supertrend": S9SupertrendAtr(),
    "s10_pairs_rv": S10PairsRelativeValue(),
    "s11_rs_rotation": S11LongOnlyRsRotation(),
    "s12_factor_rotation": S12PositionalFactorRotation(),
    "s13_trend_ensemble": S13TrendEnsemble(),
    "s14_vcp_breakout": S14VcpBreakout(),
    "s15_ema_golden_momentum": S15EmaGoldenMomentum(),
    "s16_bollinger_squeeze": S16BollingerSqueeze(),
}

ALL_FNO_STRATEGIES: Dict[str, BaseStrategy] = {
    "f1_index_futures": F1IndexFuturesTrend(),
    "f2_defined_risk_options": F2DefinedRiskOptions(),
    "f3_cash_futures_arb": F3CashFuturesArbitrageAnalyzer(),
}
