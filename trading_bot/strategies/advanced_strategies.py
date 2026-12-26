"""Advanced equity strategies S10-S13 sharing BaseStrategy interface for backtester and live engine."""

from __future__ import annotations

import math
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from core.models import Candle, ProductType, Side, TradeSignal
from backtesting.costs import calculate_india_charges
from strategies.base import BaseStrategy, StrategyContext, compute_atr, compute_ema, compute_rsi


DEFAULT_SECTOR_PAIRS: List[Tuple[str, str, str]] = [
    ("HDFCBANK", "ICICIBANK", "BANKING"),
    ("TCS", "INFY", "IT"),
    ("SBIN", "BANKBARODA", "BANKING"),
    ("TATASTEEL", "SAIL", "METALS"),
    ("NTPC", "POWERGRID", "POWER"),
]


@dataclass
class PairCointegrationStats:
    leg_a: str
    leg_b: str
    sector: str
    hedge_ratio: float
    spread: float
    z_score: float
    cointegration_p_value: float
    half_life_bars: float
    cointegrated: bool
    status_reason: str


def compute_pair_cointegration(
    leg_a: str,
    leg_b: str,
    sector: str,
    prices_a: Sequence[float],
    prices_b: Sequence[float],
    window: int = 60,
) -> PairCointegrationStats:
    """Rolling OLS hedge ratio, z-score, Engle-Granger stationarity p-value proxy, and OU half-life."""
    n = min(len(prices_a), len(prices_b), window)
    if n < 25:
        return PairCointegrationStats(
            leg_a=leg_a, leg_b=leg_b, sector=sector, hedge_ratio=1.0,
            spread=0.0, z_score=0.0, cointegration_p_value=1.0, half_life_bars=999.0,
            cointegrated=False, status_reason="Insufficient bars (<25)",
        )
    pa = list(prices_a[-n:])
    pb = list(prices_b[-n:])
    mean_a = sum(pa) / n
    mean_b = sum(pb) / n
    var_b = sum((b - mean_b) ** 2 for b in pb)
    cov_ab = sum((a - mean_a) * (b - mean_b) for a, b in zip(pa, pb))
    beta = (cov_ab / var_b) if var_b > 1e-9 else 1.0
    beta = max(0.05, min(20.0, beta))

    spreads = [a - beta * b for a, b in zip(pa, pb)]
    s_mean = sum(spreads) / n
    s_std = math.sqrt(sum((s - s_mean) ** 2 for s in spreads) / n)
    cur_spread = spreads[-1]
    z = ((cur_spread - s_mean) / s_std) if s_std > 1e-9 else 0.0

    # AR(1) regression on spread delta: dS_t = lambda * (S_{t-1} - mu) + eps
    ds = [spreads[i] - spreads[i - 1] for i in range(1, n)]
    lag = [spreads[i - 1] - s_mean for i in range(1, n)]
    var_lag = sum(x * x for x in lag)
    lam = (sum(d * x for d, x in zip(ds, lag)) / var_lag) if var_lag > 1e-9 else 0.0
    residuals = [d - lam * x for d, x in zip(ds, lag)]
    res_std = math.sqrt(sum(r * r for r in residuals) / max(1, len(residuals) - 2))
    se_lam = (res_std / math.sqrt(var_lag)) if var_lag > 1e-9 else 1.0
    t_stat = (lam / se_lam) if se_lam > 1e-9 else 0.0

    # MacKinnon approx for 2-variable Engle-Granger ADF t-stat: < -3.34 => p < 0.05
    if t_stat <= -3.9:
        p_val = 0.01
    elif t_stat <= -3.34:
        p_val = 0.04
    elif t_stat <= -2.85:
        p_val = 0.10
    else:
        p_val = 0.45

    half_life = (-math.log(2.0) / lam) if lam < -1e-4 else 999.0
    coint_ok = (p_val <= 0.05) and (0.5 <= half_life <= 30.0)
    reason = "COINTEGRATED" if coint_ok else (
        f"Cointegration broken (p={p_val:.2f}, half-life={half_life:.1f})"
    )
    return PairCointegrationStats(
        leg_a=leg_a,
        leg_b=leg_b,
        sector=sector,
        hedge_ratio=round(beta, 4),
        spread=round(cur_spread, 4),
        z_score=round(z, 3),
        cointegration_p_value=round(p_val, 3),
        half_life_bars=round(half_life, 2),
        cointegrated=coint_ok,
        status_reason=reason,
    )


class S10PairsRelativeValue(BaseStrategy):
    """S10: Intraday MIS pairs / relative value with rolling cointegration & leg-risk metadata."""

    name = "s10_pairs_rv"
    allowed_regimes = ("TREND", "RANGE")

    def __init__(self, entry_z: float = 2.0, exit_z: float = 0.3, stop_z: float = 3.5) -> None:
        self.entry_z = entry_z
        self.exit_z = exit_z
        self.stop_z = stop_z

    def evaluate_pair(
        self,
        leg_a: str,
        leg_b: str,
        sector: str,
        candles_a: List[Candle],
        candles_b: List[Candle],
    ) -> Tuple[PairCointegrationStats, Optional[Tuple[TradeSignal, TradeSignal]]]:
        stats = compute_pair_cointegration(
            leg_a, leg_b, sector,
            [c.close for c in candles_a],
            [c.close for c in candles_b],
        )
        if not stats.cointegrated or abs(stats.z_score) < self.entry_z:
            return stats, None

        pa = candles_a[-1].close
        pb = candles_b[-1].close
        # If z > entry_z: spread too high => SHORT A (MIS), LONG B (MIS)
        short_a = stats.z_score > 0
        side_a = Side.SELL if short_a else Side.BUY
        side_b = Side.BUY if short_a else Side.SELL

        sl_a = round(pa * (1.02 if short_a else 0.98), 2)
        tp_a = round(pa * (0.985 if short_a else 1.015), 2)
        sl_b = round(pb * (0.98 if short_a else 1.02), 2)
        tp_b = round(pb * (1.015 if short_a else 0.985), 2)

        sig_a = TradeSignal(
            signal_id=f"s10a-{uuid.uuid4().hex[:10]}",
            symbol=leg_a,
            strategy=self.name,
            side=side_a,
            product=ProductType.MIS,
            entry_price=round(pa, 2),
            stop_loss=sl_a,
            target_price=tp_a,
            confidence=0.74,
            sector=sector,
            thesis=f"Pairs {leg_a}/{leg_b} z={stats.z_score:+.2f}, beta={stats.hedge_ratio:.2f}, p={stats.cointegration_p_value:.2f}, HL={stats.half_life_bars:.1f}",
            invalidation=f"|z| >= {self.stop_z} or 15:10 IST",
            metadata={"pair": f"{leg_a}/{leg_b}", "leg": 1, "hedge_ratio": stats.hedge_ratio, "z_score": stats.z_score},
        )
        sig_b = TradeSignal(
            signal_id=f"s10b-{uuid.uuid4().hex[:10]}",
            symbol=leg_b,
            strategy=self.name,
            side=side_b,
            product=ProductType.MIS,
            entry_price=round(pb, 2),
            stop_loss=sl_b,
            target_price=tp_b,
            confidence=0.74,
            sector=sector,
            thesis=f"Pairs hedge leg {leg_b} (beta={stats.hedge_ratio:.2f})",
            invalidation=f"|z| >= {self.stop_z} or 15:10 IST",
            metadata={"pair": f"{leg_a}/{leg_b}", "leg": 2, "hedge_ratio": stats.hedge_ratio, "z_score": stats.z_score},
        )
        return stats, (sig_a, sig_b)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        peer_candles = ctx.extra.get("peer_candles")
        peer_symbol = ctx.extra.get("peer_symbol")
        if peer_candles and peer_symbol:
            _, legs = self.evaluate_pair(ctx.symbol, str(peer_symbol), ctx.sector, ctx.candles, peer_candles)
            return legs[0] if legs else None
        return None


class S11LongOnlyRsRotation(BaseStrategy):
    """S11: Long-only CNC relative-strength rotation (holds stronger peer, never shorts)."""

    name = "s11_rs_rotation"
    allowed_regimes = ("TREND", "RANGE")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 25:
            return None
        cur = ctx.candles[-1]
        ret20 = (cur.close - ctx.candles[-21].close) / max(1e-6, ctx.candles[-21].close)
        peer_ret20 = float(ctx.extra.get("peer_20d_return", 0.0))
        atr = compute_atr(ctx.candles, 14)
        if atr is None or atr <= 0:
            return None
        spread_rs = ret20 - peer_ret20
        if spread_rs > 0.025:
            stop = round(cur.close - 2.0 * atr, 2)
            target = round(cur.close + 3.5 * atr, 2)
            return TradeSignal(
                signal_id=f"s11-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                product=ProductType.CNC,
                entry_price=round(cur.close, 2),
                stop_loss=stop,
                target_price=target,
                confidence=0.70,
                sector=ctx.sector,
                thesis=f"Long-only RS rotation: +{spread_rs*100:.1f}% vs peer, ATR={atr:.2f}",
                invalidation=f"Close below ₹{stop:.2f}",
            )
        return None


@dataclass
class FactorCandidate:
    symbol: str
    price: float
    momentum_6m: float
    roe: float
    debt_to_equity: float
    volatility_ann: float
    fundamentals_age_days: int
    holding_days: int = 30


class S12PositionalFactorRotation(BaseStrategy):
    """S12: Monthly CNC factor rotation (momentum + quality + low-vol) with turnover/cost/tax gate."""

    name = "s12_factor_rotation"
    allowed_regimes = ("TREND", "RANGE")

    def __init__(self, max_turnover_pct: float = 40.0, min_net_benefit_pct: float = 1.2) -> None:
        self.max_turnover_pct = max_turnover_pct
        self.min_net_benefit_pct = min_net_benefit_pct

    def build_rebalance_plan(
        self,
        candidates: List[FactorCandidate],
        current_holdings: List[str],
        capital_inr: float,
        top_n: int = 5,
    ) -> Dict[str, Any]:
        """Rank candidates, enforce turnover cap and post-cost/STCG-LTCG tax benefit threshold."""
        if not candidates:
            return {"approved": False, "reason": "No candidates", "rebalance": []}

        scored: List[Tuple[float, FactorCandidate]] = []
        for c in candidates:
            qual = (c.roe / 20.0) - (c.debt_to_equity * 0.5)
            low_vol = max(0.0, 1.0 - c.volatility_ann)
            comp = (c.momentum_6m * 2.0) + qual + low_vol
            scored.append((comp, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        selected = [c for _, c in scored[:top_n]]
        selected_syms = {c.symbol for c in selected}
        cur_set = set(current_holdings)

        changes = len(selected_syms - cur_set) + len(cur_set - selected_syms)
        turnover_pct = (changes / max(1, top_n * 2)) * 100.0
        if turnover_pct > self.max_turnover_pct and cur_set:
            return {
                "approved": False,
                "reason": f"Turnover {turnover_pct:.1f}% exceeds cap {self.max_turnover_pct:.1f}%",
                "turnover_pct": round(turnover_pct, 2),
                "rebalance": [],
            }

        rebalance_rows = []
        for rank, c in enumerate(selected, start=1):
            est_gross_gain_pct = max(0.0, c.momentum_6m * 25.0)
            chg = calculate_india_charges(c.price, is_buy=True, product="CNC").total_charges * 2.0
            cost_pct = (chg / max(1.0, c.price)) * 100.0
            # STCG 20% (< 365d) vs LTCG 12.5% (>= 365d)
            tax_rate = 0.125 if c.holding_days >= 365 else 0.20
            net_benefit_pct = round((est_gross_gain_pct - cost_pct) * (1.0 - tax_rate), 2)
            stale_label = "STALE" if c.fundamentals_age_days > 120 else "FRESH"
            rebalance_rows.append({
                "rank": rank,
                "symbol": c.symbol,
                "price": c.price,
                "fundamentals_status": stale_label,
                "tax_regime": "LTCG_12.5%" if c.holding_days >= 365 else "STCG_20%",
                "net_benefit_pct": net_benefit_pct,
                "approved": net_benefit_pct >= self.min_net_benefit_pct,
            })

        any_ok = any(r["approved"] for r in rebalance_rows)
        return {
            "approved": any_ok,
            "reason": "OK" if any_ok else f"Net post-cost/tax benefit below {self.min_net_benefit_pct}%",
            "turnover_pct": round(turnover_pct, 2),
            "rebalance": rebalance_rows,
        }

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 60:
            return None
        cur = ctx.candles[-1]
        mom = (cur.close - ctx.candles[-60].close) / max(1e-6, ctx.candles[-60].close)
        atr = compute_atr(ctx.candles, 14)
        if atr is None or atr <= 0 or mom < 0.05:
            return None
        stop = round(cur.close - 2.5 * atr, 2)
        target = round(cur.close + 4.5 * atr, 2)
        return TradeSignal(
            signal_id=f"s12-{uuid.uuid4().hex[:10]}",
            symbol=ctx.symbol,
            strategy=self.name,
            side=Side.BUY,
            product=ProductType.CNC,
            entry_price=round(cur.close, 2),
            stop_loss=stop,
            target_price=target,
            confidence=0.68,
            sector=ctx.sector,
            thesis=f"Factor rotation momentum +{mom*100:.1f}%",
            invalidation=f"Monthly rebalance exit or stop ₹{stop:.2f}",
        )


class S13TrendEnsemble(BaseStrategy):
    """S13: Trend-following ensemble voting across MA crossover, Donchian breakout, and Supertrend."""

    name = "s13_trend_ensemble"
    allowed_regimes = ("TREND",)

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 25:
            return None
        cur = ctx.candles[-1]
        closes = [c.close for c in ctx.candles]
        ema9 = compute_ema(closes, 9)
        ema21 = compute_ema(closes, 21)
        atr = compute_atr(ctx.candles, 14)
        if ema9 is None or ema21 is None or atr is None or atr <= 0:
            return None

        votes: List[str] = []
        if ema9 > ema21 and cur.close > ema9:
            votes.append("MA_CROSSOVER")
        donchian_hi = max(c.high for c in ctx.candles[-21:-1])
        if cur.close > donchian_hi:
            votes.append("DONCHIAN_20")
        mid = (cur.high + cur.low) / 2.0
        supertrend_floor = mid - 2.5 * atr
        if cur.close > supertrend_floor and cur.close > ctx.candles[-2].close:
            votes.append("SUPERTREND")

        if len(votes) >= 2:
            # Volatility-targeted stop & target
            stop = round(cur.close - 2.0 * atr, 2)
            target = round(cur.close + 3.4 * atr, 2)
            return TradeSignal(
                signal_id=f"s13-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                product=ProductType.CNC,
                entry_price=round(cur.close, 2),
                stop_loss=stop,
                target_price=target,
                confidence=round(0.60 + 0.1 * len(votes), 2),
                sector=ctx.sector,
                thesis=f"Ensemble {len(votes)}/3 agree ({', '.join(votes)}), ATR={atr:.2f}",
                invalidation=f"Close below ₹{stop:.2f}",
                metadata={"agreeing_signals": votes},
            )
        return None


class S14VcpBreakout(BaseStrategy):
    """S14 (CNC): Volatility Contraction Pattern (VCP) tight-range breakout with volume."""

    name = "s14_vcp_breakout"
    allowed_regimes = ("TREND", "RANGE")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 30 or ctx.upcoming_earnings:
            return None
        cur = ctx.candles[-1]
        closes = [c.close for c in ctx.candles]
        ema20 = compute_ema(closes, 20)
        ema50 = compute_ema(closes[:-1], 25)
        atr14 = compute_atr(ctx.candles, 14)
        atr5 = compute_atr(ctx.candles[-8:], 5)
        if ema20 is None or ema50 is None or atr14 is None or atr5 is None or atr14 <= 0:
            return None
        avg_vol = sum(c.volume for c in ctx.candles[-16:-1]) / 15.0
        prior_high = max(c.high for c in ctx.candles[-11:-1])
        # Uptrend + volatility contraction + volume-backed breakout
        if cur.close > ema20 > ema50 * 0.99 and atr5 <= atr14 * 1.05 and cur.close > prior_high and cur.volume >= avg_vol * 1.15:
            stop = round(cur.close - 1.3 * atr14, 2)
            target = round(cur.close + 2.8 * atr14, 2)
            return TradeSignal(
                signal_id=f"s14-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                product=ProductType.CNC,
                entry_price=round(cur.close, 2),
                stop_loss=stop,
                target_price=target,
                confidence=0.73,
                sector=ctx.sector,
                thesis=f"VCP breakout above ₹{prior_high:.2f} (ATR5/14={atr5/atr14:.2f}, Vol={cur.volume/max(1,avg_vol):.1f}x)",
                invalidation=f"Close below ₹{stop:.2f}",
            )
        return None


class S15EmaGoldenMomentum(BaseStrategy):
    """S15 (CNC): Dual-EMA (9/21) trend alignment with RSI sweet-spot momentum."""

    name = "s15_ema_golden_momentum"
    allowed_regimes = ("TREND", "RANGE")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 25 or ctx.upcoming_earnings:
            return None
        cur = ctx.candles[-1]
        closes = [c.close for c in ctx.candles]
        ema9 = compute_ema(closes, 9)
        ema21 = compute_ema(closes, 21)
        rsi = compute_rsi(closes, 14)
        atr = compute_atr(ctx.candles, 14)
        if ema9 is None or ema21 is None or rsi is None or atr is None or atr <= 0:
            return None
        avg_vol = sum(c.volume for c in ctx.candles[-16:-1]) / 15.0
        mom_10 = cur.close > ctx.candles[-11].close
        if ema9 > ema21 and cur.close > ema9 and mom_10 and 50.0 <= rsi <= 72.0 and cur.volume >= avg_vol * 1.0:
            stop = round(cur.close - 1.5 * atr, 2)
            target = round(cur.close + 2.7 * atr, 2)
            return TradeSignal(
                signal_id=f"s15-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                product=ProductType.CNC,
                entry_price=round(cur.close, 2),
                stop_loss=stop,
                target_price=target,
                confidence=0.72,
                sector=ctx.sector,
                thesis=f"EMA9>EMA21 ({ema9:.2f}>{ema21:.2f}), RSI={rsi:.1f}, 10-bar momentum positive",
                invalidation=f"Close below EMA21 ₹{ema21:.2f}",
            )
        return None


class S16BollingerSqueeze(BaseStrategy):
    """S16 (CNC): Bollinger Band compression squeeze breakout."""

    name = "s16_bollinger_squeeze"
    allowed_regimes = ("TREND", "RANGE")

    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        if len(ctx.candles) < 30 or ctx.upcoming_earnings:
            return None
        cur = ctx.candles[-1]
        closes = [c.close for c in ctx.candles[-20:]]
        sma20 = sum(closes) / 20.0
        std20 = math.sqrt(sum((x - sma20) ** 2 for x in closes) / 20.0)
        bb_up = sma20 + 2.0 * std20
        atr = compute_atr(ctx.candles, 14)
        if atr is None or atr <= 0 or sma20 <= 0:
            return None
        avg_vol = sum(c.volume for c in ctx.candles[-16:-1]) / 15.0
        band_width = (4.0 * std20) / sma20
        if band_width <= 0.085 and cur.close > bb_up * 0.995 and cur.volume >= avg_vol * 1.1:
            stop = round(cur.close - 1.4 * atr, 2)
            target = round(cur.close + 2.6 * atr, 2)
            return TradeSignal(
                signal_id=f"s16-{uuid.uuid4().hex[:10]}",
                symbol=ctx.symbol,
                strategy=self.name,
                side=Side.BUY,
                product=ProductType.CNC,
                entry_price=round(cur.close, 2),
                stop_loss=stop,
                target_price=target,
                confidence=0.71,
                sector=ctx.sector,
                thesis=f"BB squeeze breakout (width={band_width*100:.1f}%, close>₹{bb_up:.2f})",
                invalidation=f"Close below SMA20 ₹{sma20:.2f}",
            )
        return None
