"""Internal event bus types for decoupled communication."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict

from pydantic import BaseModel, Field

from core.utils import now_ist


class EventKind(str, Enum):
    TICK_RECEIVED = "TICK_RECEIVED"
    NEWS_INGESTED = "NEWS_INGESTED"
    GEMINI_ANALYZED = "GEMINI_ANALYZED"
    SIGNAL_GENERATED = "SIGNAL_GENERATED"
    RISK_EVALUATED = "RISK_EVALUATED"
    ORDER_UPDATED = "ORDER_UPDATED"
    KILL_SWITCH_TRIGGERED = "KILL_SWITCH_TRIGGERED"


class DomainEvent(BaseModel):
    kind: EventKind
    correlation_id: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=now_ist)
