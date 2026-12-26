"""Deterministic position sizing with lot-size, margin, and max-notional caps."""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class SizingResult:
    quantity: int
    risk_amount_inr: float
    notional_inr: float
    rejection_reason: str = ""


def calculate_position_size(
    account_equity: float,
    risk_per_trade_pct: float,
    entry_price: float,
    stop_loss_price: float,
    available_margin: float,
    max_single_stock_exposure_pct: float,
    lot_size: int = 1,
) -> SizingResult:
    """Compute position quantity using fixed-fractional risk and hard caps."""
    if account_equity <= 0 or entry_price <= 0:
        return SizingResult(0, 0.0, 0.0, "Invalid account equity or entry price")

    stop_distance = abs(entry_price - stop_loss_price)
    if stop_distance <= 0:
        return SizingResult(0, 0.0, 0.0, "Stop-loss distance must be > 0")

    risk_amount = account_equity * (risk_per_trade_pct / 100.0)
    raw_qty = math.floor(risk_amount / stop_distance)

    max_notional_by_stock = account_equity * (max_single_stock_exposure_pct / 100.0)
    max_notional = min(available_margin, max_notional_by_stock)
    max_qty_by_notional = math.floor(max_notional / entry_price)

    capped_qty = min(raw_qty, max_qty_by_notional)
    if capped_qty == 0 and lot_size == 1 and entry_price <= available_margin and entry_price <= max_notional_by_stock:
        # Minimum 1-share live-ramp rule for small capital accounts when affordable
        capped_qty = 1
    if lot_size > 1:
        capped_qty = (capped_qty // lot_size) * lot_size

    if capped_qty <= 0:
        return SizingResult(
            0,
            round(risk_amount, 2),
            0.0,
            "Calculated quantity is 0 after lot-size, margin, or max-stock exposure caps",
        )

    actual_risk = round(capped_qty * stop_distance, 2)
    actual_notional = round(capped_qty * entry_price, 2)
    return SizingResult(capped_qty, actual_risk, actual_notional)
