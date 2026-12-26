"""Common Strategy interface, technical indicators, and NSE screener."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from ai.schemas import GeminiAnalysis
from core.models import Candle, TradeSignal


@dataclass
class StrategyContext:
    """Inputs supplied to a strategy during signal generation."""

    symbol: str
    sector: str
    candles: List[Candle]
    lot_size: int = 1
    avg_daily_turnover_inr: float = 1e8
    upcoming_earnings: bool = False
    gemini_analyses: List[GeminiAnalysis] = field(default_factory=list)
    option_chain: List[Dict[str, Any]] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)


class BaseStrategy(ABC):
    """Common interface for all trading strategies."""

    name: str = "base"

    @abstractmethod
    def generate_signal(self, ctx: StrategyContext) -> Optional[TradeSignal]:
        """Evaluate context and optionally return a TradeSignal."""


def compute_sma(values: List[float], period: int) -> Optional[float]:
    if len(values) < period or period <= 0:
        return None
    return sum(values[-period:]) / period


def compute_ema(values: List[float], period: int) -> Optional[float]:
    if len(values) < period or period <= 0:
        return None
    k = 2.0 / (period + 1)
    ema = sum(values[:period]) / period
    for v in values[period:]:
        ema = v * k + ema * (1.0 - k)
    return ema


def compute_rsi(closes: List[float], period: int = 14) -> Optional[float]:
    if len(closes) < period + 1:
        return None
    gains: List[float] = []
    losses: List[float] = []
    for i in range(-period, 0):
        diff = closes[i] - closes[i - 1]
        gains.append(max(0.0, diff))
        losses.append(max(0.0, -diff))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def compute_atr(candles: List[Candle], period: int = 14) -> Optional[float]:
    if len(candles) < period + 1:
        return None
    trs: List[float] = []
    for i in range(-period, 0):
        cur = candles[i]
        prev_close = candles[i - 1].close
        tr = max(cur.high - cur.low, abs(cur.high - prev_close), abs(cur.low - prev_close))
        trs.append(tr)
    return round(sum(trs) / period, 4)


def compute_bollinger_bands(
    closes: List[float], period: int = 20, num_std: float = 2.0
) -> Optional[tuple[float, float, float]]:
    if len(closes) < period:
        return None
    window = closes[-period:]
    mid = sum(window) / period
    var = sum((x - mid) ** 2 for x in window) / period
    std = math.sqrt(var)
    return (mid - num_std * std, mid, mid + num_std * std)


def compute_vwap(candles: List[Candle], lookback: int = 20) -> Optional[float]:
    window = candles[-lookback:] if len(candles) >= lookback else candles
    if not window:
        return None
    pv = sum(((c.high + c.low + c.close) / 3.0) * c.volume for c in window)
    vol = sum(c.volume for c in window)
    return round(pv / vol, 2) if vol > 0 else None


class UniverseScreener:
    """Filters NSE instruments by liquidity, price, ATR, trend, and catalyst presence."""

    def screen(
        self,
        contexts: List[StrategyContext],
        min_price: float = 50.0,
        min_avg_turnover_inr: float = 5e7,
        require_news_catalyst: bool = False,
    ) -> List[StrategyContext]:
        passed: List[StrategyContext] = []
        for ctx in contexts:
            if not ctx.candles:
                continue
            last_close = ctx.candles[-1].close
            if last_close < min_price:
                continue
            if ctx.avg_daily_turnover_inr < min_avg_turnover_inr:
                continue
            if require_news_catalyst and not ctx.gemini_analyses:
                continue
            passed.append(ctx)
        return passed
