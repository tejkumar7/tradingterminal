"""Walk-forward validation separating in-sample and out-of-sample windows."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

from backtesting.engine import SIMULATION_DISCLAIMER, BacktestEngine, BacktestResult
from core.models import Candle
from strategies.base import BaseStrategy


@dataclass
class WalkForwardSummary:
    strategy: str
    symbol: str
    folds: List[BacktestResult]
    avg_oos_sharpe: float
    avg_oos_cagr_pct: float
    disclaimer: str = SIMULATION_DISCLAIMER


def run_walk_forward(
    engine: BacktestEngine,
    strategy: BaseStrategy,
    symbol: str,
    candles: List[Candle],
    in_sample_bars: int = 60,
    out_of_sample_bars: int = 30,
) -> WalkForwardSummary:
    """Evaluate out-of-sample folds sequentially without lookahead."""
    folds: List[BacktestResult] = []
    idx = in_sample_bars
    while idx + out_of_sample_bars <= len(candles):
        oos_slice = candles[idx - 25 : idx + out_of_sample_bars]
        res = engine.run(strategy, symbol, oos_slice)
        folds.append(res)
        idx += out_of_sample_bars

    avg_sharpe = round(sum(f.metrics["sharpe_ratio"] for f in folds) / len(folds), 2) if folds else 0.0
    avg_cagr = round(sum(f.metrics["cagr_pct"] for f in folds) / len(folds), 2) if folds else 0.0
    return WalkForwardSummary(
        strategy=strategy.name,
        symbol=symbol,
        folds=folds,
        avg_oos_sharpe=avg_sharpe,
        avg_oos_cagr_pct=avg_cagr,
    )
