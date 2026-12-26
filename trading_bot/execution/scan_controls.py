"""Independent persistent scan switches (STRATEGY SCAN, GEMINI SCAN) and Gemini call/cost budget."""

from __future__ import annotations

import hashlib
import time
from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple

from app.config import Settings
from app.logging_config import AuditJsonlLogger
from core.utils import now_ist
from execution.auto_switch import AutomatedTradingSwitch, ReadinessReport, SwitchState, TurnOffChoice
from storage.database import DatabaseManager
from storage.repositories import TradingRepository


class ScanControlsManager:
    """Manages STRATEGY SCAN and GEMINI SCAN switches + Gemini budget/rate-limit/cache."""

    def __init__(
        self,
        settings: Settings,
        db: DatabaseManager,
        repo: TradingRepository,
        audit: AuditJsonlLogger,
        auto_switch: AutomatedTradingSwitch,
        gemini_daily_budget: int = 100,
        gemini_rate_limit_per_min: int = 10,
    ) -> None:
        self._settings = settings
        self._db = db
        self._repo = repo
        self._audit = audit
        self._auto_switch = auto_switch
        self._daily_budget = max(1, gemini_daily_budget)
        self._rate_limit_per_min = max(1, gemini_rate_limit_per_min)
        self._call_timestamps: Deque[float] = deque(maxlen=200)
        self._content_cache: Dict[str, Dict[str, Any]] = {}

        self._init_tables()
        # Restore persisted scan switches across restarts (auto_switch always boots OFF)
        self._strategy_scan, self._gemini_scan = self._load_persisted_switches()

    def _init_tables(self) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS scan_controls (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    strategy_scan INTEGER NOT NULL,
                    gemini_scan INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gemini_daily_usage (
                    date_ist TEXT PRIMARY KEY,
                    calls_today INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS gemini_research_cache (
                    cache_key TEXT PRIMARY KEY,
                    news_id TEXT NOT NULL,
                    model TEXT NOT NULL,
                    analysis_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )

    def _load_persisted_switches(self) -> Tuple[bool, bool]:
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT strategy_scan, gemini_scan FROM scan_controls WHERE id = 1"
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT INTO scan_controls (id, strategy_scan, gemini_scan, updated_at) VALUES (1, 1, 0, ?)",
                    (now_ist().isoformat(),),
                )
                return True, False
            return bool(row[0]), bool(row[1])

    def _persist_switches(self) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO scan_controls (id, strategy_scan, gemini_scan, updated_at)
                VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    strategy_scan = excluded.strategy_scan,
                    gemini_scan = excluded.gemini_scan,
                    updated_at = excluded.updated_at;
                """,
                (int(self._strategy_scan), int(self._gemini_scan), now_ist().isoformat()),
            )

    @property
    def strategy_scan(self) -> bool:
        return self._strategy_scan

    @property
    def gemini_scan(self) -> bool:
        return self._gemini_scan

    @property
    def daily_budget(self) -> int:
        return self._daily_budget

    def get_calls_today(self) -> int:
        today = now_ist().strftime("%Y-%m-%d")
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT calls_today FROM gemini_daily_usage WHERE date_ist = ?",
                (today,),
            ).fetchone()
            return int(row[0]) if row else 0

    def _increment_calls_today(self) -> int:
        today = now_ist().strftime("%Y-%m-%d")
        now_iso = now_ist().isoformat()
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO gemini_daily_usage (date_ist, calls_today, updated_at)
                VALUES (?, 1, ?)
                ON CONFLICT(date_ist) DO UPDATE SET
                    calls_today = gemini_daily_usage.calls_today + 1,
                    updated_at = excluded.updated_at;
                """,
                (today, now_iso),
            )
            row = conn.execute(
                "SELECT calls_today FROM gemini_daily_usage WHERE date_ist = ?",
                (today,),
            ).fetchone()
            return int(row[0]) if row else 1

    def set_strategy_scan(
        self,
        enabled: bool,
        turn_off_choice: Optional[TurnOffChoice] = None,
    ) -> Dict[str, Any]:
        """Toggle STRATEGY SCAN. Turning OFF while AUTO TRADING is ON requires open-position choice."""
        auto_result: Optional[Dict[str, Any]] = None
        if not enabled and self._auto_switch.state != SwitchState.OFF:
            if turn_off_choice is None:
                raise ValueError("AUTO TRADING is ON. Choose how to handle open positions before turning STRATEGY SCAN OFF.")
            auto_result = self._auto_switch.turn_off(
                turn_off_choice,
                reason="STRATEGY SCAN turned OFF by operator",
            )
        self._strategy_scan = bool(enabled)
        self._persist_switches()
        self._audit.log_event(
            "STRATEGY_SCAN_TOGGLED",
            {"strategy_scan": self._strategy_scan, "auto_result": auto_result},
        )
        return {
            "strategy_scan": self._strategy_scan,
            "auto_trading": self._auto_switch.state.value,
            "auto_result": auto_result,
        }

    def set_gemini_scan(self, enabled: bool) -> Dict[str, Any]:
        """Toggle GEMINI SCAN (research-only news/announcement classification)."""
        self._gemini_scan = bool(enabled)
        self._persist_switches()
        self._audit.log_event("GEMINI_SCAN_TOGGLED", {"gemini_scan": self._gemini_scan})
        return self.status()

    def turn_on_auto_trading(self, readiness: ReadinessReport, confirmed: bool) -> SwitchState:
        """Rule: AUTO TRADING can only be turned ON if STRATEGY SCAN is ON."""
        if not self._strategy_scan:
            raise PermissionError("STRATEGY SCAN must be ON before enabling AUTO TRADING.")
        return self._auto_switch.turn_on(readiness, confirmed=confirmed)

    @staticmethod
    def content_hash(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]

    def get_cached_gemini(self, chash: str) -> Optional[Dict[str, Any]]:
        if chash in self._content_cache:
            return self._content_cache[chash]
        with self._db.connection() as conn:
            row = conn.execute(
                "SELECT analysis_json FROM gemini_research_cache WHERE cache_key = ?",
                (chash,),
            ).fetchone()
        if row:
            import json

            try:
                parsed = json.loads(row[0])
                self._content_cache[chash] = parsed
                return parsed
            except Exception:
                return None
        return None

    def can_call_gemini(self, chash: str) -> Tuple[bool, str]:
        if not self._gemini_scan:
            return False, "GEMINI SCAN is OFF"
        if self.get_cached_gemini(chash) is not None:
            return True, "CACHE_HIT"
        calls_today = self.get_calls_today()
        if calls_today >= self._daily_budget:
            return False, f"Daily Gemini budget reached ({calls_today}/{self._daily_budget})"
        now_ts = time.time()
        while self._call_timestamps and (now_ts - self._call_timestamps[0]) > 60.0:
            self._call_timestamps.popleft()
        if len(self._call_timestamps) >= self._rate_limit_per_min:
            return False, f"Gemini rate limit reached ({self._rate_limit_per_min}/min)"
        return True, "OK"

    def record_gemini_call(self, chash: str, news_id: str, model: str, result_dict: Dict[str, Any]) -> int:
        import json

        self._call_timestamps.append(time.time())
        calls = self._increment_calls_today()
        self._content_cache[chash] = result_dict
        with self._db.connection() as conn:
            conn.execute(
                """
                INSERT INTO gemini_research_cache (cache_key, news_id, model, analysis_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(cache_key) DO UPDATE SET
                    analysis_json = excluded.analysis_json,
                    created_at = excluded.created_at;
                """,
                (chash, news_id, model, json.dumps(result_dict), now_ist().isoformat()),
            )
        return calls

    def status(self) -> Dict[str, Any]:
        calls_today = self.get_calls_today()
        return {
            "strategy_scan": self._strategy_scan,
            "strategy_scan_status": "Scanning enabled strategies" if self._strategy_scan else "Paused (monitoring open positions)",
            "gemini_scan": self._gemini_scan,
            "gemini_scan_status": (
                f"Research active · {calls_today}/{self._daily_budget} calls"
                if self._gemini_scan
                else f"OFF · {calls_today}/{self._daily_budget} calls"
            ),
            "gemini_calls_today": calls_today,
            "gemini_daily_budget": self._daily_budget,
            "gemini_rate_limit_per_min": self._rate_limit_per_min,
            "auto_trading": self._auto_switch.state.value,
        }
