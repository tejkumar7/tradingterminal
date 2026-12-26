"""Portfolio layer: RegimeDetector, CapitalAllocator, opposing-position guard, and Strategy Gate."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import Dict, List, Optional, Tuple

from backtesting.engine import BacktestEngine, BacktestResult
from backtesting.walk_forward import run_walk_forward
from core.models import Candle, Position, Side, TradeSignal
from core.utils import now_ist
from strategies.base import BaseStrategy, compute_ema


class MarketRegime(str, Enum):
    TREND = "TREND"
    RANGE = "RANGE"
    HIGH_VOL = "HIGH_VOL"


class RegimeDetector:
    """Classifies NIFTY / India VIX regime deterministically."""

    def detect(self, nifty_candles: List[Candle], india_vix: float = 14.0) -> MarketRegime:
        if india_vix >= 22.0:
            return MarketRegime.HIGH_VOL
        if len(nifty_candles) < 22:
            return MarketRegime.RANGE
        closes = [c.close for c in nifty_candles]
        ema9 = compute_ema(closes, 9) or closes[-1]
        ema21 = compute_ema(closes, 21) or closes[-1]
        spread_pct = abs(ema9 - ema21) / ema21 * 100.0 if ema21 > 0 else 0.0
        if spread_pct >= 0.4:
            return MarketRegime.TREND
        return MarketRegime.RANGE


class CapitalAllocator:
    """Splits risk budget across active strategies within global & per-strategy caps."""

    def allocate(
        self,
        total_capital: float,
        active_strategies: List[str],
        strategy_expectancies: Dict[str, float],
        max_strategy_pct: float = 40.0,
    ) -> Dict[str, float]:
        if not active_strategies or total_capital <= 0:
            return {}
        weights = {s: max(0.1, strategy_expectancies.get(s, 1.0)) for s in active_strategies}
        total_w = sum(weights.values())
        cap_inr = total_capital * (max_strategy_pct / 100.0)
        return {
            s: round(min(cap_inr, total_capital * (w / total_w)), 2)
            for s, w in weights.items()
        }


class PortfolioConflictGuard:
    """Prevents opposing positions in the same symbol and enforces stop-out cooldowns."""

    def __init__(self, cooldown_minutes: int = 60) -> None:
        self._cooldown = timedelta(minutes=cooldown_minutes)
        self._stopout_times: Dict[str, datetime] = {}

    def record_stopout(self, symbol: str, at: Optional[datetime] = None) -> None:
        self._stopout_times[symbol.upper()] = at or now_ist()

    def check_signal(
        self,
        signal: TradeSignal,
        open_positions: List[Position],
        trades_today: int,
        max_trades_per_day: int,
        now: Optional[datetime] = None,
    ) -> Tuple[bool, str]:
        if trades_today >= max_trades_per_day:
            return False, f"Max trades per day ({max_trades_per_day}) reached"

        sym = signal.symbol.upper()
        for pos in open_positions:
            if pos.symbol.upper() == sym and pos.side != signal.side:
                return False, f"Opposing position rule: {pos.strategy} holds {pos.side.value} in {sym}"

        last_stop = self._stopout_times.get(sym)
        if last_stop is not None:
            ref = now or now_ist()
            if (ref - last_stop) < self._cooldown:
                return False, f"Symbol {sym} is in post-stopout cooldown"

        return True, ""


@dataclass(frozen=True)
class StrategyGateResult:
    strategy: str
    passed: bool
    reason: str
    after_cost_expectancy_inr: float
    profit_factor: float
    max_drawdown_pct: float
    win_rate_pct: float
    trade_count: int
    oos_sharpe: float
    monte_carlo_p5_return_pct: float
    equity_curve: List[float] = field(default_factory=list)


def run_monte_carlo_reshuffle(
    trade_pnls: List[float],
    initial_capital: float,
    iterations: int = 200,
    seed: int = 42,
) -> float:
    """Return 5th-percentile total return % from reshuffling historical trade PnLs."""
    if not trade_pnls or initial_capital <= 0:
        return 0.0
    rng = random.Random(seed)
    returns: List[float] = []
    for _ in range(iterations):
        sample = list(trade_pnls)
        rng.shuffle(sample)
        total_ret = (sum(sample) / initial_capital) * 100.0
        returns.append(total_ret)
    returns.sort()
    idx = max(0, int(0.05 * len(returns)))
    return round(returns[idx], 2)


def evaluate_strategy_gate(
    strategy: BaseStrategy,
    symbol: str,
    candles: List[Candle],
    initial_capital: float = 500000.0,
) -> StrategyGateResult:
    """Cost-aware backtest + walk-forward OOS + Monte Carlo gate."""
    engine = BacktestEngine(initial_capital=initial_capital)
    bt: BacktestResult = engine.run(strategy, symbol, candles)
    wf = run_walk_forward(engine, strategy, symbol, candles, in_sample_bars=50, out_of_sample_bars=25)
    trades = int(bt.metrics.get("total_trades", 0))
    expectancy = round(sum(bt.trade_pnls) / trades, 2) if trades > 0 else 0.0
    mc_p5 = run_monte_carlo_reshuffle(bt.trade_pnls, initial_capital)

    reasons: List[str] = []
    if trades < 1:
        reasons.append("Insufficient trades in backtest")
    if expectancy <= 0:
        reasons.append(f"After-cost expectancy ₹{expectancy:.2f} <= 0")
    if bt.metrics.get("profit_factor", 0.0) < 1.0:
        reasons.append("Profit factor < 1.0")
    if wf.folds and wf.avg_oos_sharpe < 0:
        reasons.append(f"Walk-forward OOS Sharpe {wf.avg_oos_sharpe:.2f} < 0")
    if mc_p5 < -10.0:
        reasons.append(f"Monte Carlo 5th-percentile return {mc_p5:.2f}% < -10%")

    passed = len(reasons) == 0
    return StrategyGateResult(
        strategy=strategy.name,
        passed=passed,
        reason="PASSED" if passed else "; ".join(reasons),
        after_cost_expectancy_inr=expectancy,
        profit_factor=float(bt.metrics.get("profit_factor", 0.0)),
        max_drawdown_pct=float(bt.metrics.get("max_drawdown_pct", 0.0)),
        win_rate_pct=float(bt.metrics.get("win_rate_pct", 0.0)),
        trade_count=trades,
        oos_sharpe=wf.avg_oos_sharpe,
        monte_carlo_p5_return_pct=mc_p5,
        equity_curve=bt.equity_curve,
    )
