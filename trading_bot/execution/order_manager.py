"""OrderManager: enforces RiskApprovalRecord, idempotency, SAFE_MODE, and PAPER/APPROVAL/LIVE."""

from __future__ import annotations

import threading
import time
import uuid
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from app.config import Settings, TradingMode
from app.logging_config import AuditJsonlLogger
from core.exceptions import DuplicateOrderError, KillSwitchActiveError, RiskVetoError, SafeModeError
from core.models import (
    OrderRecord,
    OrderRequest,
    OrderStatus,
    Position,
    RiskApprovalRecord,
    TradeSignal,
)
from core.utils import build_idempotency_key, new_correlation_id
from market_data.kite_client import KiteService
from risk.kill_switch import KillSwitchManager
from storage.repositories import TradingRepository


class OrderRateQueue:
    """Central order queue enforcing a hard orders-per-second cap (default 3 OPS)."""

    def __init__(self, max_ops: int = 3) -> None:
        self._max_ops = max(1, max_ops)
        self._timestamps: Deque[float] = deque()
        self._lock = threading.Lock()
        self.queued_waits: int = 0

    def acquire(self) -> float:
        """Wait if needed so order rate never exceeds max_ops/sec. Returns wait seconds."""
        waited = 0.0
        with self._lock:
            now = time.monotonic()
            while self._timestamps and (now - self._timestamps[0]) >= 1.0:
                self._timestamps.popleft()
            if len(self._timestamps) >= self._max_ops:
                sleep_for = 1.0 - (now - self._timestamps[0])
                if sleep_for > 0:
                    self.queued_waits += 1
                    time.sleep(sleep_for)
                    waited = sleep_for
                    now = time.monotonic()
                    while self._timestamps and (now - self._timestamps[0]) >= 1.0:
                        self._timestamps.popleft()
            self._timestamps.append(time.monotonic())
        return waited


class OrderManager:
    """Deterministic order execution coordinator."""

    def __init__(
        self,
        settings: Settings,
        repository: TradingRepository,
        audit_logger: AuditJsonlLogger,
        kill_switch: KillSwitchManager,
        kite: Optional[KiteService] = None,
        max_orders_per_sec: int = 3,
    ) -> None:
        self._settings = settings
        self._repo = repository
        self._audit = audit_logger
        self._kill_switch = kill_switch
        self._kite = kite
        self._pending_approvals: Dict[str, OrderRequest] = {}
        self.rate_queue = OrderRateQueue(max_ops=max_orders_per_sec)

    def list_pending_approvals(self) -> List[OrderRequest]:
        return list(self._pending_approvals.values())

    def submit_signal(
        self,
        signal: TradeSignal,
        approval: RiskApprovalRecord,
        mode: Optional[TradingMode] = None,
        user_confirmed: bool = False,
    ) -> OrderRecord:
        """Create and route an order only if RiskApprovalRecord is approved."""
        if self._kill_switch.is_active or self._settings.kill_switch_active:
            raise KillSwitchActiveError("Order blocked: global kill switch is active")

        if not approval.approved or approval.approved_quantity <= 0:
            raise RiskVetoError(f"Order blocked by RiskEngine: {', '.join(approval.reasons)}")

        active_mode = mode or self._settings.trading_mode
        if active_mode == TradingMode.LIVE and self._settings.safe_mode:
            raise SafeModeError("LIVE order blocked: SAFE_MODE is enabled")

        idem_key = build_idempotency_key(
            strategy=signal.strategy,
            symbol=signal.symbol,
            side=signal.side.value,
            signal_timestamp=signal.created_at,
            quantity=approval.approved_quantity,
        )
        if self._repo.has_idempotency_key(idem_key):
            raise DuplicateOrderError(f"Duplicate order blocked for idempotency_key={idem_key}")

        corr_id = new_correlation_id()
        req = OrderRequest(
            idempotency_key=idem_key,
            signal_id=signal.signal_id,
            approval_id=approval.approval_id,
            strategy=signal.strategy,
            symbol=signal.symbol,
            exchange=signal.exchange,
            segment=signal.segment,
            side=signal.side,
            quantity=approval.approved_quantity,
            price=signal.entry_price,
            stop_loss=signal.stop_loss,
            target_price=signal.target_price,
            product=signal.product,
            order_type=signal.order_type,
            correlation_id=corr_id,
        )

        record = OrderRecord(
            order_id=uuid.uuid4().hex[:16],
            idempotency_key=idem_key,
            signal_id=signal.signal_id,
            approval_id=approval.approval_id,
            strategy=signal.strategy,
            symbol=signal.symbol,
            exchange=signal.exchange,
            side=signal.side,
            quantity=req.quantity,
            price=req.price,
            stop_loss=req.stop_loss,
            product=req.product,
            order_type=req.order_type,
            status=OrderStatus.ORDER_REQUESTED,
            mode=active_mode.value,
            correlation_id=corr_id,
        )
        self._repo.save_order(record)
        self._audit.log_event("ORDER_REQUESTED", record.model_dump(mode="json"), correlation_id=corr_id)

        if active_mode == TradingMode.SEMI_AUTO and not user_confirmed:
            self._pending_approvals[record.order_id] = req
            return record

        self.rate_queue.acquire()
        if active_mode == TradingMode.SEMI_AUTO:
            return self._execute_paper(record, signal)

        return self._execute_live(record, req, signal)

    def execute_pair_legs(
        self,
        leg1_signal: TradeSignal,
        leg1_approval: RiskApprovalRecord,
        leg2_signal: TradeSignal,
        leg2_approval: RiskApprovalRecord,
        mode: TradingMode = TradingMode.FULL_AUTO,
    ) -> Tuple[OrderRecord, Optional[OrderRecord], bool]:
        """Place both pair legs together; if leg 2 fails, immediately unwind leg 1 and log it."""
        rec1 = self.submit_signal(leg1_signal, leg1_approval, mode=mode, user_confirmed=True)
        try:
            rec2 = self.submit_signal(leg2_signal, leg2_approval, mode=mode, user_confirmed=True)
            if rec2.status == OrderStatus.ORDER_REJECTED:
                raise RuntimeError("Leg 2 rejected by broker")
            return rec1, rec2, False
        except Exception as exc:
            # Unwind leg 1 immediately
            unwind_side = "SELL" if leg1_signal.side.value == "BUY" else "BUY"
            self._audit.log_event(
                "PAIR_LEG2_FAILED_UNWIND_LEG1",
                {"leg1_symbol": leg1_signal.symbol, "leg2_symbol": leg2_signal.symbol, "unwind_side": unwind_side, "error": str(exc)},
                correlation_id=rec1.correlation_id,
            )
            if self._kite is not None:
                try:
                    from core.models import Side as ModelSide
                    unwind_req = OrderRequest(
                        idempotency_key=f"unwind-{rec1.order_id}",
                        signal_id=leg1_signal.signal_id,
                        approval_id=leg1_approval.approval_id,
                        strategy=leg1_signal.strategy,
                        symbol=leg1_signal.symbol,
                        exchange=leg1_signal.exchange,
                        segment=leg1_signal.segment,
                        side=ModelSide.SELL if unwind_side == "SELL" else ModelSide.BUY,
                        quantity=rec1.quantity,
                        price=leg1_signal.entry_price,
                        product=leg1_signal.product,
                        order_type=leg1_signal.order_type,
                        correlation_id=rec1.correlation_id,
                    )
                    self.rate_queue.acquire()
                    self._kite.place_order(unwind_req)
                except Exception:
                    pass
            return rec1, None, True

    def approve_pending_order(self, order_id: str) -> OrderRecord:
        """Manually approve an order queued in APPROVAL mode."""
        if self._kill_switch.is_active:
            raise KillSwitchActiveError("Cannot approve order: kill switch is active")
        req = self._pending_approvals.pop(order_id, None)
        if req is None:
            raise KeyError(f"No pending approval found for order_id={order_id}")
        if self._settings.safe_mode:
            raise SafeModeError("Cannot send live order while SAFE_MODE is enabled")

        rows = [o for o in self._repo.list_orders(limit=200) if o["order_id"] == order_id]
        if not rows:
            raise KeyError(f"Order {order_id} not found in repository")
        row = rows[0]
        record = OrderRecord(
            order_id=row["order_id"],
            idempotency_key=row["idempotency_key"],
            signal_id=row["signal_id"],
            approval_id=row["approval_id"],
            strategy=row["strategy"],
            symbol=row["symbol"],
            exchange=row["exchange"],
            side=row["side"],
            quantity=row["quantity"],
            price=row["price"],
            stop_loss=row["stop_loss"],
            product=row["product"],
            order_type=row["order_type"],
            status=OrderStatus(row["status"]),
            mode=TradingMode.SEMI_AUTO.value,
            correlation_id=row["correlation_id"],
        )
        return self._execute_live(record, req, signal=None)

    def _execute_paper(self, record: OrderRecord, signal: TradeSignal) -> OrderRecord:
        fill_price = record.price or signal.entry_price
        record.status = OrderStatus.ORDER_EXECUTED
        record.filled_quantity = record.quantity
        record.average_price = fill_price
        record.broker_order_id = f"PAPER_{record.order_id[:8]}"
        self._repo.update_order_status(
            record.order_id,
            OrderStatus.ORDER_EXECUTED,
            filled_quantity=record.quantity,
            average_price=fill_price,
            broker_order_id=record.broker_order_id,
        )
        pos = Position(
            position_id=uuid.uuid4().hex[:16],
            symbol=signal.symbol,
            exchange=signal.exchange,
            sector=signal.sector,
            strategy=signal.strategy,
            side=signal.side,
            quantity=record.quantity,
            entry_price=fill_price,
            current_price=fill_price,
            stop_loss=signal.stop_loss,
            target_price=signal.target_price,
            product=signal.product,
            mode=TradingMode.PAPER.value,
        )
        self._repo.save_position(pos)
        self._audit.log_event("PAPER_ORDER_EXECUTED", record.model_dump(mode="json"), correlation_id=record.correlation_id)
        return record

    def _execute_live(
        self,
        record: OrderRecord,
        req: OrderRequest,
        signal: Optional[TradeSignal],
    ) -> OrderRecord:
        if self._kite is None:
            raise RuntimeError("KiteService is required for LIVE / APPROVAL execution")
        try:
            broker_id = self._kite.place_order(req)
            record.broker_order_id = broker_id
            record.status = OrderStatus.ORDER_ACCEPTED
            self._repo.update_order_status(
                record.order_id,
                OrderStatus.ORDER_ACCEPTED,
                broker_order_id=broker_id,
            )
            self._audit.log_event("LIVE_ORDER_ACCEPTED", record.model_dump(mode="json"), correlation_id=record.correlation_id)
            return record
        except Exception as exc:
            record.status = OrderStatus.ORDER_REJECTED
            record.rejection_reason = str(exc)
            self._repo.update_order_status(
                record.order_id,
                OrderStatus.ORDER_REJECTED,
                rejection_reason=str(exc),
            )
            self._audit.log_event("LIVE_ORDER_REJECTED", record.model_dump(mode="json"), correlation_id=record.correlation_id)
            return record
