"""Repository classes for signals, risk approvals, orders, positions, and AI cache."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from core.models import OrderRecord, OrderStatus, Position, RiskApprovalRecord, TradeSignal
from core.utils import now_ist
from storage.database import DatabaseManager


class TradingRepository:
    """Data-access facade over SQLite."""

    def __init__(self, db: DatabaseManager) -> None:
        self._db = db

    def save_signal(self, signal: TradeSignal) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO signals (
                    signal_id, strategy, symbol, exchange, segment, side,
                    entry_price, stop_loss, target_price, product, order_type,
                    confidence, thesis, status, sector, metadata_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    signal.signal_id,
                    signal.strategy,
                    signal.symbol,
                    signal.exchange,
                    signal.segment.value,
                    signal.side.value,
                    signal.entry_price,
                    signal.stop_loss,
                    signal.target_price,
                    signal.product.value,
                    signal.order_type.value,
                    signal.confidence,
                    signal.thesis,
                    signal.status.value,
                    signal.sector,
                    json.dumps(signal.metadata, default=str),
                    signal.created_at.isoformat(),
                ),
            )

    def list_signals(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM signals ORDER BY created_at DESC LIMIT ?;", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def save_risk_approval(self, record: RiskApprovalRecord) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO risk_approvals (
                    approval_id, signal_id, approved, approved_quantity,
                    risk_amount_inr, position_notional_inr, reward_risk_ratio,
                    reasons_json, checks_passed_json, evaluated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.approval_id,
                    record.signal_id,
                    1 if record.approved else 0,
                    record.approved_quantity,
                    record.risk_amount_inr,
                    record.position_notional_inr,
                    record.reward_risk_ratio,
                    json.dumps(record.reasons),
                    json.dumps(record.checks_passed),
                    record.evaluated_at.isoformat(),
                ),
            )

    def has_idempotency_key(self, idempotency_key: str) -> bool:
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT 1 FROM orders WHERE idempotency_key = ? LIMIT 1;",
                (idempotency_key,),
            ).fetchone()
            return row is not None

    def save_order(self, order: OrderRecord) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO orders (
                    order_id, broker_order_id, idempotency_key, signal_id, approval_id,
                    strategy, symbol, exchange, side, quantity, filled_quantity,
                    price, average_price, stop_loss, product, order_type, status,
                    mode, rejection_reason, correlation_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.order_id,
                    order.broker_order_id,
                    order.idempotency_key,
                    order.signal_id,
                    order.approval_id,
                    order.strategy,
                    order.symbol,
                    order.exchange,
                    order.side.value,
                    order.quantity,
                    order.filled_quantity,
                    order.price,
                    order.average_price,
                    order.stop_loss,
                    order.product.value,
                    order.order_type.value,
                    order.status.value,
                    order.mode,
                    order.rejection_reason,
                    order.correlation_id,
                    order.created_at.isoformat(),
                    order.updated_at.isoformat(),
                ),
            )

    def update_order_status(
        self,
        order_id: str,
        status: OrderStatus,
        filled_quantity: Optional[int] = None,
        average_price: Optional[float] = None,
        broker_order_id: Optional[str] = None,
        rejection_reason: Optional[str] = None,
    ) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                UPDATE orders
                SET status = ?,
                    filled_quantity = COALESCE(?, filled_quantity),
                    average_price = COALESCE(?, average_price),
                    broker_order_id = COALESCE(?, broker_order_id),
                    rejection_reason = COALESCE(?, rejection_reason),
                    updated_at = ?
                WHERE order_id = ?
                """,
                (
                    status.value,
                    filled_quantity,
                    average_price,
                    broker_order_id,
                    rejection_reason,
                    now_ist().isoformat(),
                    order_id,
                ),
            )

    def list_orders(self, limit: int = 100) -> List[Dict[str, Any]]:
        with self._db.connection() as conn:
            rows = conn.execute(
                "SELECT * FROM orders ORDER BY created_at DESC LIMIT ?;", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def save_position(self, pos: Position) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO positions (
                    position_id, symbol, exchange, sector, strategy, side,
                    quantity, entry_price, current_price, stop_loss, target_price,
                    trailing_stop, product, mode, is_open, opened_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                """,
                (
                    pos.position_id,
                    pos.symbol,
                    pos.exchange,
                    pos.sector,
                    pos.strategy,
                    pos.side.value,
                    pos.quantity,
                    pos.entry_price,
                    pos.current_price,
                    pos.stop_loss,
                    pos.target_price,
                    pos.trailing_stop,
                    pos.product.value,
                    pos.mode,
                    pos.opened_at.isoformat(),
                ),
            )

    def list_open_positions(self) -> List[Position]:
        with self._db.connection() as conn:
            rows = conn.execute("SELECT * FROM positions WHERE is_open = 1;").fetchall()
            result: List[Position] = []
            for r in rows:
                d = dict(r)
                result.append(
                    Position(
                        position_id=d["position_id"],
                        symbol=d["symbol"],
                        exchange=d["exchange"],
                        sector=d["sector"],
                        strategy=d["strategy"],
                        side=d["side"],
                        quantity=d["quantity"],
                        entry_price=d["entry_price"],
                        current_price=d["current_price"],
                        stop_loss=d["stop_loss"],
                        target_price=d["target_price"],
                        trailing_stop=d["trailing_stop"],
                        product=d["product"],
                        mode=d["mode"],
                        opened_at=d["opened_at"],
                    )
                )
            return result

    def close_position(self, position_id: str, realized_pnl: float) -> None:
        with self._db.connection() as conn:
            conn.execute(
                "UPDATE positions SET is_open = 0, realized_pnl = ?, closed_at = ? WHERE position_id = ?;",
                (realized_pnl, now_ist().isoformat(), position_id),
            )

    def get_gemini_cache(self, cache_key: str) -> Optional[str]:
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT analysis_json FROM gemini_analyses WHERE cache_key = ? LIMIT 1;",
                (cache_key,),
            ).fetchone()
            return str(row["analysis_json"]) if row else None

    def save_gemini_cache(
        self,
        cache_key: str,
        news_id: str,
        prompt_version: str,
        model: str,
        analysis_json: str,
    ) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO gemini_analyses (
                    cache_key, news_id, prompt_version, model, analysis_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (cache_key, news_id, prompt_version, model, analysis_json, now_ist().isoformat()),
            )
