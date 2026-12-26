"""Custom domain exceptions for trading_bot."""

from __future__ import annotations


class TradingBotError(Exception):
    """Base exception for all trading bot errors."""


class ConfigurationError(TradingBotError):
    """Raised when required configuration or secrets are missing or invalid."""


class KiteServiceError(TradingBotError):
    """Raised on Zerodha Kite Connect API or WebSocket failures."""


class KiteAuthError(KiteServiceError):
    """Raised when Kite session/token is expired or invalid."""


class KiteRateLimitError(KiteServiceError):
    """Raised when Kite API rate limit is exceeded."""


class GeminiServiceError(TradingBotError):
    """Raised on Google Gemini API or response schema validation failures."""


class RiskVetoError(TradingBotError):
    """Raised when the deterministic risk engine vetoes a trade proposal."""


class KillSwitchActiveError(TradingBotError):
    """Raised when an order or entry is attempted while the kill switch is engaged."""


class SafeModeError(TradingBotError):
    """Raised when live execution is attempted while SAFE MODE is enabled."""


class DuplicateOrderError(TradingBotError):
    """Raised when an idempotency key collides with an existing order."""
