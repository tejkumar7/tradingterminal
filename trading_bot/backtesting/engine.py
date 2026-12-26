"""Point-in-time backtest engine with conservative limit fills."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from backtesting.costs import CostConfig, calculate_trade_cost
from backtesting.metrics import compute_backtest_metrics
from core.models import Candle, Side
from risk.position_sizer import calculate_position_size
from strategies.base import BaseStrategy, StrategyContext

SIMULATION_DISCLAIMER = (
    "HISTORICAL SIMULATION ONLY: Backtest results reflect simulated historical execution "
    "with modeled costs and do NOT guarantee future live returns."
)


@dataclass
class BacktestResult:
    strategy: str
    symbol: str
    initial_capital: float
    final_capital: float
    metrics: Dict[str, float]
    equity_curve: List[float]
    trade_pnls: List[float]
    disclaimer: str = SIMULATION_DISCLAIMER
    extra: Dict[str, object] = field(default_factory=dict)


class BacktestEngine:
    """Runs a strategy bar-by-bar using only historical data up to index `i`."""

    def __init__(
        self,
        initial_capital: float = 500000.0,
        risk_per_trade_pct: float = 0.5,
        max_stock_exposure_pct: float = 15.0,
        cost_config: CostConfig | None = None,
    ) -> None:
        self._initial_capital = initial_capital
        self._risk_pct = risk_per_trade_pct
        self._max_stock_pct = max_stock_exposure_pct
        self._costs = cost_config or CostConfig()

    def run(
        self,
        strategy: BaseStrategy,
        symbol: str,
        candles: List[Candle],
        sector: str = "UNKNOWN",
        extra: Optional[Dict[str, Any]] = None,
    ) -> BacktestResult:
        equity = self._initial_capital
        equity_curve: List[float] = [equity]
        trade_pnls: List[float] = []

        open_qty = 0
        entry_price = 0.0
        stop_loss = 0.0
        target_price = 0.0

        for i in range(25, len(candles)):
            bar = candles[i]
            # Check exit on current bar if in position
            if open_qty > 0:
                exit_price = None
                if bar.low <= stop_loss:
                    exit_price = stop_loss
                elif bar.high >= target_price:
                    exit_price = target_price
                if exit_price is not None:
                    gross = (exit_price - entry_price) * open_qty
                    exit_cost = calculate_trade_cost(exit_price * open_qty, is_buy=False, cfg=self._costs)
                    net_pnl = round(gross - exit_cost, 2)
                    equity += net_pnl
                    trade_pnls.append(net_pnl)
                    open_qty = 0
                    equity_curve.append(round(equity, 2))
                    continue

            if open_qty == 0:
                # Point-in-time slice: strictly candles[: i + 1]
                ctx = StrategyContext(symbol=symbol, sector=sector, candles=candles[: i + 1], extra=dict(extra or {}))
                signal = strategy.generate_signal(ctx)
                if signal and signal.side == Side.BUY:
                    sizing = calculate_position_size(
                        account_equity=equity,
                        risk_per_trade_pct=self._risk_pct,
                        entry_price=signal.entry_price,
                        stop_loss_price=signal.stop_loss,
                        available_margin=equity,
                        max_single_stock_exposure_pct=self._max_stock_pct,
                        lot_size=signal.lot_size,
                    )
                    if sizing.quantity > 0:
                        buy_cost = calculate_trade_cost(sizing.notional_inr, is_buy=True, cfg=self._costs)
                        equity -= buy_cost
                        open_qty = sizing.quantity
                        entry_price = signal.entry_price
                        stop_loss = signal.stop_loss
                        target_price = signal.target_price

            equity_curve.append(round(equity, 2))

        metrics = compute_backtest_metrics(equity_curve, trade_pnls, max(1, len(candles) - 25))
        return BacktestResult(
            strategy=strategy.name,
            symbol=symbol,
            initial_capital=self._initial_capital,
            final_capital=round(equity, 2),
            metrics=metrics,
            equity_curve=equity_curve,
            trade_pnls=trade_pnls,
        )
