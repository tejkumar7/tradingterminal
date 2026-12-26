"""Portfolio exposure checks by stock, sector, and strategy."""

from __future__ import annotations

from typing import List, Tuple

from core.models import Position


def check_exposure_limits(
    symbol: str,
    sector: str,
    strategy: str,
    proposed_notional: float,
    account_equity: float,
    open_positions: List[Position],
    max_single_stock_pct: float,
    max_sector_pct: float,
    max_strategy_pct: float,
) -> Tuple[bool, List[str]]:
    """Verify proposed trade does not breach stock, sector, or strategy concentration limits."""
    reasons: List[str] = []
    if account_equity <= 0:
        return False, ["Account equity must be positive"]

    stock_notional = sum(p.notional_value for p in open_positions if p.symbol.upper() == symbol.upper())
    if ((stock_notional + proposed_notional) / account_equity) * 100.0 > max_single_stock_pct:
        reasons.append(f"Single-stock exposure for {symbol} exceeds {max_single_stock_pct}%")

    sector_notional = sum(p.notional_value for p in open_positions if p.sector.upper() == sector.upper())
    if ((sector_notional + proposed_notional) / account_equity) * 100.0 > max_sector_pct:
        reasons.append(f"Sector exposure for {sector} exceeds {max_sector_pct}%")

    strat_notional = sum(p.notional_value for p in open_positions if p.strategy == strategy)
    if ((strat_notional + proposed_notional) / account_equity) * 100.0 > max_strategy_pct:
        reasons.append(f"Strategy exposure for {strategy} exceeds {max_strategy_pct}%")

    return len(reasons) == 0, reasons
