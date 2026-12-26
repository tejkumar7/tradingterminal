"""Performance metrics for backtesting & walk-forward validation."""

from __future__ import annotations

import math
from typing import Dict, List


def compute_backtest_metrics(
    equity_curve: List[float],
    trade_pnls: List[float],
    trading_days: int,
) -> Dict[str, float]:
    """Compute CAGR, Sharpe, Sortino, Max Drawdown, Win Rate, and Profit Factor."""
    if len(equity_curve) < 2 or equity_curve[0] <= 0:
        return {
            "cagr_pct": 0.0,
            "sharpe_ratio": 0.0,
            "sortino_ratio": 0.0,
            "max_drawdown_pct": 0.0,
            "win_rate_pct": 0.0,
            "profit_factor": 0.0,
            "total_trades": float(len(trade_pnls)),
        }

    start_eq = equity_curve[0]
    end_eq = equity_curve[-1]
    years = max(trading_days / 252.0, 1.0 / 252.0)
    cagr = ((end_eq / start_eq) ** (1.0 / years) - 1.0) * 100.0 if end_eq > 0 else -100.0

    returns = [
        (equity_curve[i] - equity_curve[i - 1]) / equity_curve[i - 1]
        for i in range(1, len(equity_curve))
        if equity_curve[i - 1] > 0
    ]
    mean_ret = sum(returns) / len(returns) if returns else 0.0
    std_ret = math.sqrt(sum((r - mean_ret) ** 2 for r in returns) / len(returns)) if returns else 0.0
    downside = [r for r in returns if r < 0]
    downside_std = math.sqrt(sum(r ** 2 for r in downside) / len(downside)) if downside else 0.0

    sharpe = (mean_ret / std_ret) * math.sqrt(252.0) if std_ret > 0 else 0.0
    sortino = (mean_ret / downside_std) * math.sqrt(252.0) if downside_std > 0 else 0.0

    peak = equity_curve[0]
    max_dd = 0.0
    for eq in equity_curve:
        if eq > peak:
            peak = eq
        dd = (peak - eq) / peak * 100.0 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

    wins = [p for p in trade_pnls if p > 0]
    losses = [abs(p) for p in trade_pnls if p < 0]
    win_rate = (len(wins) / len(trade_pnls) * 100.0) if trade_pnls else 0.0
    profit_factor = (sum(wins) / sum(losses)) if losses else (float(len(wins)) if wins else 0.0)

    return {
        "cagr_pct": round(cagr, 2),
        "sharpe_ratio": round(sharpe, 2),
        "sortino_ratio": round(sortino, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": round(profit_factor, 2),
        "total_trades": float(len(trade_pnls)),
    }
