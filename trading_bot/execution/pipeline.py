"""Live Desk Feed Pipeline Manager: tracks candidate trades through SCAN -> SIGNAL -> SCORE -> RISK -> ACTION."""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from typing import Any, Deque, Dict, List, Optional

from core.event_bus import EventBus
from core.utils import now_ist


PIPELINE_STAGES = ("SCAN", "SIGNAL", "SCORE", "RISK", "ACTION", "SKIPPED")


def build_kite_basket_payload(
    api_key: str,
    symbol: str,
    side: str,
    quantity: int,
    product: str,
    order_type: str,
    price: float,
    trigger_price: float = 0.0,
    exchange: str = "NSE",
) -> Dict[str, Any]:
    """Build Zerodha Kite Publisher/Basket form-POST payload."""
    order_item = {
        "variety": "regular",
        "tradingsymbol": symbol.upper(),
        "exchange": exchange.upper(),
        "transaction_type": side.upper(),
        "order_type": order_type.upper(),
        "quantity": max(1, int(quantity)),
        "product": product.upper(),
        "price": round(float(price), 2),
        "trigger_price": round(float(trigger_price), 2),
    }
    copy_text = (
        f"{side.upper()} {max(1, int(quantity))} {exchange.upper()}:{symbol.upper()} "
        f"| {product.upper()} {order_type.upper()} @ ₹{price:.2f}"
        + (f" (Trigger ₹{trigger_price:.2f})" if trigger_price > 0 else "")
    )
    return {
        "basket_endpoint": "https://kite.zerodha.com/connect/basket",
        "kite_web_url": f"https://kite.zerodha.com/chart/ext/ciq/{exchange.upper()}/{symbol.upper()}",
        "api_key": api_key,
        "data_json": json.dumps([order_item]),
        "order": order_item,
        "copy_text": copy_text,
    }


@dataclass
class PipelineItem:
    id: str
    symbol: str
    strategy: str
    side: str
    product: str
    stage: str
    reason: str
    next_step: str
    created_epoch: float
    updated_epoch: float
    created_ist: str
    updated_ist: str
    entry_price: float = 0.0
    stop_loss: float = 0.0
    target_price: float = 0.0
    current_price: float = 0.0
    distance_to_trigger_pct: float = 0.0
    quantity: int = 0
    risk_inr: float = 0.0
    reward_risk: float = 0.0
    score: float = 0.0
    verdict: str = "PENDING"
    score_components: Dict[str, float] = field(default_factory=dict)
    risk_approved: bool = False
    risk_reasons: List[str] = field(default_factory=list)
    action_mode: str = "KITE_PREFILL"  # AUTO | KITE_PREFILL | FALLBACK_KITE
    action_status: str = "READY"  # READY | ORDER_SENT | FILLED | STOP_PLACED | MANAGED | EXITED | BLOCKED
    action_now: bool = False
    is_exit_prompt: bool = False
    realized_pnl: Optional[float] = None
    kite_basket: Dict[str, Any] = field(default_factory=dict)
    outcome: str = "INFO"  # PASS | BLOCK | INFO
    segment: str = "EQUITY_CASH"


class PipelineManager:
    """Thread-safe pipeline store emitting compact deltas to EventBus."""

    def __init__(self, event_bus: EventBus, kite_api_key: str = "", max_items: int = 400) -> None:
        self._bus = event_bus
        self._api_key = kite_api_key
        self._lock = threading.Lock()
        self._items: Dict[str, PipelineItem] = {}
        self._order: Deque[str] = deque(maxlen=max_items)
        self._history: Deque[Dict[str, Any]] = deque(maxlen=500)

    def upsert(self, item: PipelineItem) -> Dict[str, Any]:
        with self._lock:
            is_new = item.id not in self._items
            if is_new and len(self._order) == self._order.maxlen:
                evicted_id = self._order[0]
                evicted = self._items.pop(evicted_id, None)
                if evicted is not None:
                    self._history.appendleft(asdict(evicted))
            self._items[item.id] = item
            if not is_new:
                try:
                    self._order.remove(item.id)
                except ValueError:
                    pass
            self._order.append(item.id)
            data = asdict(item)
        self._bus.publish("pipeline", "upsert", item.id, data)
        return data

    def advance(
        self,
        item_id: str,
        *,
        stage: str,
        reason: str,
        next_step: str,
        **updates: Any,
    ) -> Optional[Dict[str, Any]]:
        with self._lock:
            cur = self._items.get(item_id)
            if cur is None:
                return None
            cur.stage = stage
            cur.reason = reason
            cur.next_step = next_step
            cur.updated_epoch = time.time()
            cur.updated_ist = now_ist().strftime("%H:%M:%S")
            for k, v in updates.items():
                if hasattr(cur, k):
                    setattr(cur, k, v)
            try:
                self._order.remove(item_id)
            except ValueError:
                pass
            self._order.append(item_id)
            data = asdict(cur)
        self._bus.publish("pipeline", "upsert", item_id, data)
        return data

    def update_live_price(self, symbol: str, ltp: float) -> List[Dict[str, Any]]:
        """Update current_price & distance_to_trigger_pct in-place for matching active items."""
        changed: List[Dict[str, Any]] = []
        sym = symbol.upper()
        with self._lock:
            for item_id in list(self._order):
                it = self._items.get(item_id)
                if it is None or it.symbol != sym or it.stage == "SKIPPED":
                    continue
                if it.stage != "ACTION" and abs(it.current_price - ltp) < 1e-4:
                    continue
                it.current_price = round(ltp, 2)
                if it.entry_price > 0:
                    it.distance_to_trigger_pct = round(((it.entry_price - ltp) / ltp) * 100.0, 2) if ltp > 0 else 0.0
                it.updated_epoch = time.time()
                it.updated_ist = now_ist().strftime("%H:%M:%S")
                changed.append(asdict(it))
        for d in changed:
            self._bus.publish("pipeline", "patch", d["id"], {
                "id": d["id"],
                "current_price": d["current_price"],
                "distance_to_trigger_pct": d["distance_to_trigger_pct"],
                "updated_epoch": d["updated_epoch"],
                "updated_ist": d["updated_ist"],
            })
        return changed

    def snapshot(
        self,
        strategy: Optional[str] = None,
        symbol: Optional[str] = None,
        outcome: Optional[str] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            items = [asdict(self._items[i]) for i in reversed(self._order) if i in self._items]
            hist = list(self._history)
        if strategy:
            items = [i for i in items if i["strategy"] == strategy]
        if symbol:
            s = symbol.upper()
            items = [i for i in items if i["symbol"] == s]
        if outcome:
            o = outcome.upper()
            items = [i for i in items if i["outcome"] == o]

        counts = {st: 0 for st in PIPELINE_STAGES}
        for it in items:
            st = it["stage"]
            counts[st] = counts.get(st, 0) + 1
        return {
            "items": items,
            "history": hist[:100],
            "counts": counts,
        }
