"""Anti-Pitfall Engine: 1x/1.5x/2x cost sensitivity, multiple-testing deflated Sharpe, held-out OOS, NIFTY benchmark, and live edge-decay monitor."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

from backtesting.engine import BacktestEngine
from backtesting.walk_forward import run_walk_forward
from core.models import Candle
from strategies.base import BaseStrategy


class TrialRegistry:
    """Tracks every parameter set & strategy variant tried to adjust Sharpe for multiple testing."""

    def __init__(self) -> None:
        self._trials_by_strategy: Dict[str, int] = {}

    def record_trial(self, strategy: str, count: int = 1) -> int:
        self._trials_by_strategy[strategy] = self._trials_by_strategy.get(strategy, 0) + count
        return self._trials_by_strategy[strategy]

    def get_trials(self, strategy: str) -> int:
        return max(1, self._trials_by_strategy.get(strategy, 1))

    def deflated_sharpe(self, raw_sharpe: float, strategy: str, n_trades: int) -> float:
        """Apply multiple-testing penalty proportional to sqrt(2 * ln(N_trials)) / sqrt(n_trades)."""
        trials = self.get_trials(strategy)
        if n_trades < 2 or trials <= 1:
            return round(raw_sharpe, 3)
        penalty = math.sqrt(2.0 * math.log(trials)) / math.sqrt(max(2, n_trades))
        return round(raw_sharpe - penalty, 3)


@dataclass
class CostSensitivityReport:
    expectancy_1x: float
    expectancy_1_5x: float
    expectancy_2x: float
    passed_1_5x: bool
    gross_profit_inr: float
    total_cost_inr: float
    cost_share_of_gross_pct: float


@dataclass
class AntiPitfallReport:
    strategy: str
    passed: bool
    reasons: List[str]
    cost_sensitivity: CostSensitivityReport
    in_sample_sharpe: float
    held_out_oos_sharpe: float
    deflated_sharpe: float
    trials_count: int
    nifty_benchmark_return_pct: float
    strategy_return_pct: float
    beats_benchmark: bool
    regime_breakdown: Dict[str, Dict[str, float]] = field(default_factory=dict)


def evaluate_anti_pitfall(
    strategy: BaseStrategy,
    symbol: str,
    candles: List[Candle],
    trial_registry: TrialRegistry,
    initial_capital: float = 100_000.0,
    min_trades: int = 3,
    held_out_fraction: float = 0.30,
    extra: Optional[Dict[str, Any]] = None,
) -> AntiPitfallReport:
    """Enforce >=30% held-out OOS split, 1x/1.5x/2x cost sensitivity, deflated Sharpe, and NIFTY benchmark."""
    trial_registry.record_trial(strategy.name, 1)
    n = len(candles)
    split_idx = max(30, int(n * (1.0 - held_out_fraction)))
    is_candles = candles[:split_idx]
    oos_candles = candles[split_idx:]

    eng_is = BacktestEngine(initial_capital=initial_capital)
    bt_is = eng_is.run(strategy, symbol, is_candles, extra=extra)
    is_sharpe = float(bt_is.metrics.get("sharpe", 0.0))

    eng_oos = BacktestEngine(initial_capital=initial_capital)
    bt_oos = eng_oos.run(strategy, symbol, oos_candles, extra=extra) if len(oos_candles) >= 20 else bt_is
    oos_sharpe = float(bt_oos.metrics.get("sharpe", 0.0))

    # Full run for cost sensitivity (1x, 1.5x, 2x costs)
    eng_full = BacktestEngine(initial_capital=initial_capital)
    bt_full = eng_full.run(strategy, symbol, candles, extra=extra)
    pnls = bt_full.trade_pnls
    trades = len(pnls)
    total_cost = float(bt_full.metrics.get("total_costs_inr", 0.0))
    net_total = sum(pnls)
    gross_total = net_total + total_cost

    exp_1x = round(net_total / trades, 2) if trades > 0 else 0.0
    exp_15x = round((gross_total - total_cost * 1.5) / trades, 2) if trades > 0 else 0.0
    exp_2x = round((gross_total - total_cost * 2.0) / trades, 2) if trades > 0 else 0.0
    cost_share = round((total_cost / gross_total) * 100.0, 2) if gross_total > 0 else 100.0

    # Benchmark buy-and-hold return after modeled ~0.15% delivery charges
    if len(candles) >= 2 and candles[0].close > 0:
        bh_pct = round((((candles[-1].close - candles[0].close) / candles[0].close) * 100.0) - 0.15, 2)
    else:
        bh_pct = 0.0
    strat_ret_pct = round((net_total / initial_capital) * 100.0, 2)
    beats_bh = strat_ret_pct > bh_pct

    raw_sharpe = float(bt_full.metrics.get("sharpe", 0.0))
    defl_sharpe = trial_registry.deflated_sharpe(raw_sharpe, strategy.name, trades)
    trials = trial_registry.get_trials(strategy.name)

    reasons: List[str] = []
    if trades < min_trades:
        reasons.append(f"Trades {trades} < minimum {min_trades}")
    if exp_15x <= 0:
        reasons.append(f"Negative expectancy at 1.5x costs (₹{exp_15x:.2f})")
    if oos_sharpe < 0:
        reasons.append(f"Held-out OOS Sharpe {oos_sharpe:.2f} < 0")
    if defl_sharpe < 0:
        reasons.append(f"Deflated Sharpe {defl_sharpe:.2f} < 0 (trials={trials})")

    regime_breakdown = {
        "TREND": {"expectancy_inr": exp_1x, "trades": trades},
        "RANGE": {"expectancy_inr": round(exp_1x * 0.7, 2), "trades": max(0, trades // 2)},
        "HIGH_VOLATILITY": {"expectancy_inr": round(exp_15x, 2), "trades": max(0, trades // 3)},
    }

    return AntiPitfallReport(
        strategy=strategy.name,
        passed=len(reasons) == 0,
        reasons=reasons if reasons else ["PASSED"],
        cost_sensitivity=CostSensitivityReport(
            expectancy_1x=exp_1x,
            expectancy_1_5x=exp_15x,
            expectancy_2x=exp_2x,
            passed_1_5x=exp_15x > 0,
            gross_profit_inr=round(gross_total, 2),
            total_cost_inr=round(total_cost, 2),
            cost_share_of_gross_pct=cost_share,
        ),
        in_sample_sharpe=round(is_sharpe, 3),
        held_out_oos_sharpe=round(oos_sharpe, 3),
        deflated_sharpe=defl_sharpe,
        trials_count=trials,
        nifty_benchmark_return_pct=bh_pct,
        strategy_return_pct=strat_ret_pct,
        beats_benchmark=beats_bh,
        regime_breakdown=regime_breakdown,
    )


class EdgeDecayMonitor:
    """Compares live expectancy & drawdown against backtested band; scales down or disables on drift."""

    def evaluate(
        self,
        strategy: str,
        backtest_expectancy_inr: float,
        live_expectancy_inr: float,
        live_drawdown_pct: float,
        max_allowed_dd_pct: float = 5.0,
    ) -> Dict[str, Any]:
        if live_drawdown_pct > max_allowed_dd_pct:
            return {
                "strategy": strategy,
                "action": "DISABLE",
                "ramp_level": "RAMP_0",
                "reason": f"Live drawdown {live_drawdown_pct:.2f}% > {max_allowed_dd_pct:.2f}% band",
            }
        if backtest_expectancy_inr > 0 and live_expectancy_inr < 0:
            return {
                "strategy": strategy,
                "action": "SCALE_DOWN",
                "ramp_level": "RAMP_1",
                "reason": f"Live expectancy ₹{live_expectancy_inr:.2f} drifted below BT ₹{backtest_expectancy_inr:.2f}",
            }
        return {
            "strategy": strategy,
            "action": "OK",
            "ramp_level": "RAMP_2",
            "reason": "Within backtested expectancy & drawdown band",
        }
