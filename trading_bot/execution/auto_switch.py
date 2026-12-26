"""Automated Trading Master Switch: OFF / ARMED / ACTIVE state machine with readiness locks."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

from app.config import Settings
from app.logging_config import AuditJsonlLogger
from core.utils import now_ist
from risk.kill_switch import KillSwitchManager
from storage.database import DatabaseManager
from storage.repositories import TradingRepository


class SwitchState(str, Enum):
    OFF = "OFF"
    ARMED = "ARMED"
    ACTIVE = "ACTIVE"


class TurnOffChoice(str, Enum):
    STOP_NEW_ENTRIES = "A_STOP_NEW_ENTRIES"
    EXIT_ALL_BOT_POSITIONS = "B_EXIT_ALL_POSITIONS"
    KILL_SWITCH = "C_KILL_SWITCH"


@dataclass(frozen=True)
class ReadinessLock:
    name: str
    passed: bool
    fix_hint: str


@dataclass(frozen=True)
class ReadinessReport:
    all_passed: bool
    locks: List[ReadinessLock] = field(default_factory=list)


class AutomatedTradingSwitch:
    """Master switch governing automated execution; always boots OFF after any restart."""

    def __init__(
        self,
        settings: Settings,
        db: DatabaseManager,
        repo: TradingRepository,
        audit: AuditJsonlLogger,
        kill_switch: KillSwitchManager,
    ) -> None:
        self._settings = settings
        self._db = db
        self._repo = repo
        self._audit = audit
        self._kill_switch = kill_switch

        # Non-negotiable: after any restart, switch comes back OFF and requires explicit re-enablement.
        self._state: SwitchState = SwitchState.OFF
        self._last_off_reason: str = "System restart — operator confirmation required"
        self._strategy_caps_inr: Dict[str, float] = {
            k: round(settings.total_capital * (v.max_allocation_pct / 100.0), 2)
            for k, v in settings.strategy_configs.items()
        }
        self._persist_state("INIT_RESTART_OFF")

    @property
    def state(self) -> SwitchState:
        if self._state == SwitchState.OFF:
            return SwitchState.OFF
        open_bot_pos = self._repo.list_open_positions()
        if open_bot_pos:
            return SwitchState.ACTIVE
        return SwitchState.ARMED

    @property
    def last_off_reason(self) -> str:
        return self._last_off_reason

    def get_strategy_cap(self, strategy: str) -> float:
        return self._strategy_caps_inr.get(strategy, 0.0)

    def set_strategy_cap(self, strategy: str, cap_inr: float) -> None:
        if cap_inr < 0:
            raise ValueError("Strategy capital cap cannot be negative")
        self._strategy_caps_inr[strategy] = round(cap_inr, 2)
        self._audit.log_event("STRATEGY_CAP_UPDATED", {"strategy": strategy, "cap_inr": cap_inr})

    def _persist_state(self, reason: str) -> None:
        with self._db.connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS switch_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    state TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                INSERT INTO switch_state (id, state, reason, updated_at)
                VALUES (1, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    state = excluded.state,
                    reason = excluded.reason,
                    updated_at = excluded.updated_at;
                """,
                (self._state.value, reason, now_ist().isoformat()),
            )

    def check_readiness(
        self,
        static_ip_matched: bool,
        token_valid: bool,
        reconciliation_clean: bool,
        data_healthy: bool,
        risk_healthy: bool,
        any_strategy_gate_passed: bool,
    ) -> ReadinessReport:
        locks = [
            ReadinessLock(
                "static_ip",
                static_ip_matched,
                "Configure WHITELISTED_STATIC_IP in .env matching your public IP.",
            ),
            ReadinessLock(
                "kite_token",
                token_valid,
                "Complete daily Zerodha Kite 2FA login.",
            ),
            ReadinessLock(
                "reconciliation",
                reconciliation_clean,
                "Run Reconcile Now and resolve any local-vs-Kite mismatches.",
            ),
            ReadinessLock(
                "data_health",
                data_healthy,
                "Ensure Kite primary live feed is connected and fresh.",
            ),
            ReadinessLock(
                "risk_engine",
                risk_healthy and not self._kill_switch.is_active,
                "Clear kill switch and ensure daily/weekly loss limits are not breached.",
            ),
            ReadinessLock(
                "strategy_gate",
                any_strategy_gate_passed,
                "Pass at least one strategy through Strategy Lab backtest + walk-forward + Monte Carlo gates.",
            ),
        ]
        return ReadinessReport(all_passed=all(l.passed for l in locks), locks=locks)

    def turn_on(self, readiness: ReadinessReport, confirmed: bool) -> SwitchState:
        if not readiness.all_passed:
            failed = [f"{l.name}: {l.fix_hint}" for l in readiness.locks if not l.passed]
            raise PermissionError("Execution Readiness locks failed: " + " | ".join(failed))
        if not confirmed:
            raise PermissionError("Operator confirmation dialog is required to arm automated trading.")
        self._state = SwitchState.ARMED
        self._last_off_reason = ""
        self._persist_state("OPERATOR_ARMED")
        self._audit.log_event(
            "AUTO_SWITCH_ON",
            {
                "state": self.state.value,
                "capital_cap": self._settings.total_capital,
                "daily_loss_limit_pct": self._settings.daily_max_loss_pct,
                "max_open_positions": self._settings.max_open_positions,
            },
        )
        return self.state

    def turn_off(self, choice: TurnOffChoice, reason: str = "Operator turned OFF") -> Dict[str, Any]:
        self._state = SwitchState.OFF
        self._last_off_reason = reason
        actions: List[str] = [f"SWITCH_OFF:{choice.value}"]

        if choice == TurnOffChoice.EXIT_ALL_BOT_POSITIONS:
            for pos in self._repo.list_open_positions():
                self._repo.close_position(pos.position_id, realized_pnl=pos.unrealized_pnl)
                actions.append(f"EXITED_BOT_POSITION:{pos.symbol}")
        elif choice == TurnOffChoice.KILL_SWITCH:
            ks_actions = self._kill_switch.engage(reason=reason, close_positions=True)
            actions.extend(ks_actions)

        self._persist_state(reason)
        self._audit.log_event("AUTO_SWITCH_OFF", {"choice": choice.value, "reason": reason, "actions": actions})
        return {"state": SwitchState.OFF.value, "choice": choice.value, "actions": actions}

    def trigger_auto_off(self, trigger_name: str, detail: str) -> Dict[str, Any]:
        """Non-overridable safety auto-OFF trigger."""
        return self.turn_off(
            TurnOffChoice.STOP_NEW_ENTRIES,
            reason=f"AUTO_OFF[{trigger_name}]: {detail}",
        )
