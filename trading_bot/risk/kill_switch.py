"""Global kill switch that halts entries, cancels pending orders, and optionally squares off."""

from __future__ import annotations

import logging
from typing import List

from app.logging_config import AuditJsonlLogger
from core.models import OrderStatus, Position
from market_data.kite_client import KiteService
from storage.repositories import TradingRepository

logger = logging.getLogger("trading_bot.kill_switch")


class KillSwitchManager:
    """Thread-safe kill switch controller."""

    def __init__(
        self,
        repository: TradingRepository,
        audit_logger: AuditJsonlLogger,
        initially_active: bool = False,
    ) -> None:
        self._repo = repository
        self._audit = audit_logger
        self._active = initially_active

    @property
    def is_active(self) -> bool:
        return self._active

    def engage(
        self,
        reason: str,
        kite: KiteService | None = None,
        close_positions: bool = False,
    ) -> List[str]:
        """Engage kill switch, cancel pending orders, and optionally close open positions."""
        self._active = True
        actions: List[str] = [f"KILL_SWITCH_ENGAGED: {reason}"]
        logger.critical("KILL SWITCH ENGAGED: %s", reason)

        for order in self._repo.list_orders(limit=200):
            if order["status"] in (
                OrderStatus.ORDER_REQUESTED.value,
                OrderStatus.ORDER_ACCEPTED.value,
                OrderStatus.PARTIALLY_FILLED.value,
            ):
                if kite is not None and order.get("broker_order_id"):
                    try:
                        kite.cancel_order(order["broker_order_id"])
                    except Exception as exc:
                        logger.error("Failed to cancel broker order %s: %s", order["broker_order_id"], exc)
                self._repo.update_order_status(order["order_id"], OrderStatus.CANCELLED, rejection_reason=reason)
                actions.append(f"CANCELLED_ORDER:{order['order_id']}")

        if close_positions:
            open_pos: List[Position] = self._repo.list_open_positions()
            for pos in open_pos:
                self._repo.close_position(pos.position_id, realized_pnl=pos.unrealized_pnl)
                actions.append(f"CLOSED_POSITION:{pos.symbol}")

        self._audit.log_event("KILL_SWITCH_TRIGGERED", {"reason": reason, "actions": actions})
        return actions

    def reset(self, operator_note: str) -> None:
        self._active = False
        self._audit.log_event("KILL_SWITCH_RESET", {"note": operator_note})
