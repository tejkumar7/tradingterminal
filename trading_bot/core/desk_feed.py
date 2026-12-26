"""Live Decision Feed (Desk Feed) storing newest-first structured trading events."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from core.utils import now_ist


class DeskEventType(str, Enum):
    SCAN = "SCAN"
    SIGNAL = "SIGNAL"
    SCORED = "SCORED"
    RISK_PASS = "RISK PASS"
    RISK_BLOCK = "RISK BLOCK"
    SKIPPED = "SKIPPED"
    ORDER_SENT = "ORDER SENT"
    PARTIAL_FILL = "PARTIAL FILL"
    FILLED = "FILLED"
    STOP_PLACED = "STOP PLACED"
    TARGET_HIT = "TARGET HIT"
    STOP_HIT = "STOP HIT"
    TRAIL_MOVED = "TRAIL MOVED"
    TIME_EXIT = "TIME EXIT"
    EXITED = "EXITED"
    REJECTED = "REJECTED"
    SYSTEM = "SYSTEM"


@dataclass(frozen=True)
class DeskFeedEvent:
    event_id: str
    timestamp_ist: str
    event_type: DeskEventType
    symbol: str
    strategy: str
    side: str
    reason: str
    outcome: str  # PASS | BLOCK | INFO | FILL | EXIT
    scorecard: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class DeskFeedService:
    """In-memory ring buffer (newest first) for real-time Desk Feed events."""

    def __init__(self, max_events: int = 500) -> None:
        self._max_events = max_events
        self._events: List[DeskFeedEvent] = []

    def emit(
        self,
        event_type: DeskEventType,
        symbol: str,
        strategy: str,
        side: str,
        reason: str,
        outcome: str = "INFO",
        scorecard: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> DeskFeedEvent:
        ev = DeskFeedEvent(
            event_id=uuid.uuid4().hex[:12],
            timestamp_ist=now_ist().strftime("%H:%M:%S"),
            event_type=event_type,
            symbol=symbol.upper(),
            strategy=strategy,
            side=side.upper(),
            reason=reason,
            outcome=outcome.upper(),
            scorecard=scorecard,
            metadata=metadata or {},
        )
        self._events.insert(0, ev)
        if len(self._events) > self._max_events:
            self._events = self._events[: self._max_events]
        return ev

    def list_events(
        self,
        strategy: Optional[str] = None,
        symbol: Optional[str] = None,
        outcome: Optional[str] = None,
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        filtered = self._events
        if strategy:
            filtered = [e for e in filtered if e.strategy == strategy]
        if symbol:
            filtered = [e for e in filtered if e.symbol == symbol.upper()]
        if outcome:
            filtered = [e for e in filtered if e.outcome == outcome.upper()]
        return [asdict(e) for e in filtered[:limit]]
