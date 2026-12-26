"""Run a deterministic paper-trading cycle across the configured watchlist."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import TradingMode
from app.main import build_container
from core.models import PortfolioSnapshot
from market_data.historical_data import generate_synthetic_candles
from strategies.base import StrategyContext
from strategies.momentum_breakout import MomentumBreakoutStrategy


def main() -> None:
    container = build_container(use_mocks=True)
    container.settings.trading_mode = TradingMode.PAPER
    strategy = MomentumBreakoutStrategy()

    candles = generate_synthetic_candles(base_price=1500.0, count=60, trend_per_bar=0.008)
    signal = strategy.generate_signal(StrategyContext(symbol="RELIANCE", sector="ENERGY", candles=candles))
    if not signal:
        print("No signal generated.")
        return

    container.repo.save_signal(signal)
    positions = container.repo.list_open_positions()
    snapshot = PortfolioSnapshot(
        account_equity=container.settings.total_capital,
        available_margin=container.settings.total_capital - sum(p.notional_value for p in positions),
        open_positions=positions,
        kill_switch_active=container.kill_switch.is_active,
        safe_mode=container.settings.safe_mode,
    )
    approval = container.risk_engine.evaluate(signal, snapshot, ignore_market_hours=True)
    if not approval.approved:
        print("Signal rejected by RiskEngine:", approval.reasons)
        return

    order = container.order_manager.submit_signal(signal, approval, mode=TradingMode.PAPER)
    print(f"Paper order executed: {order.symbol} qty={order.quantity} @ ₹{order.average_price} ({order.status.value})")


if __name__ == "__main__":
    main()
