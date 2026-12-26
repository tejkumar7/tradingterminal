"""Reconciles local orders & positions against Kite orders, positions, holdings, and margins."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

from core.models import OrderStatus
from market_data.kite_client import KiteService
from storage.repositories import TradingRepository

KITE_STATUS_MAP: Dict[str, OrderStatus] = {
    "COMPLETE": OrderStatus.ORDER_EXECUTED,
    "REJECTED": OrderStatus.ORDER_REJECTED,
    "CANCELLED": OrderStatus.CANCELLED,
    "OPEN": OrderStatus.ORDER_ACCEPTED,
    "TRIGGER PENDING": OrderStatus.ORDER_ACCEPTED,
}


@dataclass
class ReconciliationReport:
    clean: bool
    order_updates: List[str] = field(default_factory=list)
    mismatches: List[str] = field(default_factory=list)
    broker_positions_count: int = 0
    broker_holdings_count: int = 0
    available_cash_inr: float = 0.0


class OrderReconciler:
    """Synchronizes local SQLite state with Kite orders, positions, holdings, and margins."""

    def __init__(self, kite: KiteService, repository: TradingRepository) -> None:
        self._kite = kite
        self._repo = repository

    def reconcile(self) -> List[str]:
        """Backward-compatible helper returning order status updates."""
        return self.reconcile_full().order_updates

    def reconcile_full(self) -> ReconciliationReport:
        updates: List[str] = []
        mismatches: List[str] = []

        broker_orders = {str(o["order_id"]): o for o in self._kite.get_orders() if o.get("order_id")}
        for local in self._repo.list_orders(limit=200):
            bid = local.get("broker_order_id")
            if not bid or bid not in broker_orders:
                continue
            remote = broker_orders[bid]
            remote_status = str(remote.get("status", "")).upper()
            filled_qty = int(remote.get("filled_quantity", 0) or 0)
            avg_price = float(remote.get("average_price", 0.0) or 0.0)

            mapped = KITE_STATUS_MAP.get(remote_status)
            if mapped == OrderStatus.ORDER_EXECUTED and 0 < filled_qty < int(local["quantity"]):
                mapped = OrderStatus.PARTIALLY_FILLED

            if mapped and mapped.value != local["status"]:
                self._repo.update_order_status(
                    local["order_id"],
                    mapped,
                    filled_quantity=filled_qty,
                    average_price=avg_price if avg_price > 0 else None,
                )
                updates.append(f"{local['order_id']}:{local['status']}->{mapped.value}")

        positions_raw = self._kite.get_positions()
        net_positions = positions_raw.get("net", []) if isinstance(positions_raw, dict) else []
        broker_open = {
            str(p.get("tradingsymbol", "")).upper(): int(p.get("quantity", 0) or 0)
            for p in net_positions
            if int(p.get("quantity", 0) or 0) != 0
        }
        local_open = {p.symbol.upper(): p.quantity for p in self._repo.list_open_positions()}

        for sym, qty in local_open.items():
            if broker_open.get(sym, 0) != qty:
                mismatches.append(
                    f"Position mismatch for {sym}: local_qty={qty}, broker_qty={broker_open.get(sym, 0)}"
                )

        holdings = self._kite.get_holdings()
        margins = self._kite.get_margins()
        cash = float(
            margins.get("equity", {}).get("available", {}).get("live_balance", 0.0)
            if isinstance(margins, dict)
            else 0.0
        )
        return ReconciliationReport(
            clean=len(mismatches) == 0,
            order_updates=updates,
            mismatches=mismatches,
            broker_positions_count=len(broker_open),
            broker_holdings_count=len(holdings),
            available_cash_inr=cash,
        )
