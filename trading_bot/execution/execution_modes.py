"""Execution mode definitions and safety guards."""

from __future__ import annotations

from app.config import TradingMode
from core.exceptions import SafeModeError


def validate_execution_mode(mode: TradingMode, safe_mode: bool) -> None:
    """Prevent LIVE execution when SAFE_MODE is active."""
    if mode == TradingMode.LIVE and safe_mode:
        raise SafeModeError("Cannot execute LIVE orders while SAFE_MODE is enabled")
