"""Single backend event bus with monotonic sequence numbers, bounded ring buffer, and disk archival."""

from __future__ import annotations

import asyncio
import json
import threading
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set

from core.utils import now_ist


class EventBus:
    """Thread-safe delta event bus supporting WebSocket batching and sequence-based resync."""

    def __init__(
        self,
        max_events: int = 5000,
        archive_path: Optional[Path] = None,
    ) -> None:
        self._lock = threading.Lock()
        self._seq: int = 0
        self._buffer: Deque[Dict[str, Any]] = deque(maxlen=max_events)
        self._subscribers: Set[asyncio.Queue] = set()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._archive_path = archive_path
        if self._archive_path is not None:
            self._archive_path.parent.mkdir(parents=True, exist_ok=True)

    @property
    def current_seq(self) -> int:
        with self._lock:
            return self._seq

    def bind_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def publish(
        self,
        topic: str,
        op: str,
        entity_id: str,
        payload: Dict[str, Any],
    ) -> int:
        """Publish a compact delta event and return its monotonic sequence number."""
        with self._lock:
            self._seq += 1
            seq = self._seq
            evt = {
                "seq": seq,
                "ts": now_ist().isoformat(),
                "topic": topic,
                "op": op,
                "id": entity_id,
                "data": payload,
            }
            self._buffer.append(evt)
            subs = list(self._subscribers)

        if self._archive_path is not None:
            try:
                with self._archive_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(evt, default=str) + "\n")
            except Exception:
                pass

        for q in subs:
            if self._loop is not None and not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self._safe_put, q, evt)
            else:
                self._safe_put(q, evt)
        return seq

    @staticmethod
    def _safe_put(q: asyncio.Queue, evt: Dict[str, Any]) -> None:
        try:
            q.put_nowait(evt)
        except asyncio.QueueFull:
            try:
                q.get_nowait()
                q.put_nowait(evt)
            except Exception:
                pass

    def get_deltas_since(self, last_seq: int) -> Dict[str, Any]:
        """Return deltas strictly after last_seq, or flag resync_required if buffer wrapped."""
        with self._lock:
            if not self._buffer:
                return {"seq": self._seq, "resync_required": last_seq > self._seq, "events": []}
            oldest_seq = self._buffer[0]["seq"]
            if last_seq < oldest_seq - 1 or last_seq > self._seq:
                return {"seq": self._seq, "resync_required": True, "events": []}
            events = [e for e in self._buffer if e["seq"] > last_seq]
            return {"seq": self._seq, "resync_required": False, "events": events}

    def subscribe(self, maxsize: int = 1000) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=maxsize)
        with self._lock:
            self._subscribers.add(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers.discard(q)
