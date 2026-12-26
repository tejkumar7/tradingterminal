"""Typed configuration system with India-only defaults and macOS Keychain support."""

from __future__ import annotations

import json
import subprocess
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TradingMode(str, Enum):
    SAFE_MODE = "SAFE_MODE"
    SEMI_AUTO = "SEMI_AUTO"
    FULL_AUTO = "FULL_AUTO"
    PAPER = "SEMI_AUTO"  # Backward-compatible alias
    LIVE = "FULL_AUTO"


class KiteRateLimitConfig(BaseModel):
    """Conservative Kite Connect v3 rate limits (below documented caps)."""

    orders_per_sec: float = 5.0       # Kite cap: 10/sec
    orders_per_min: int = 200         # Kite cap: 200-400/min
    orders_per_day: int = 2000        # Kite cap: 5000/day
    historical_per_sec: float = 2.5   # Kite cap: 3/sec
    quotes_per_sec: float = 1.0       # Kite cap: 1/sec
    general_per_sec: float = 8.0      # Kite cap: 10/sec


class StrategyRiskConfig(BaseModel):
    """Per-strategy risk and enablement settings."""

    enabled: bool = False
    max_allocation_pct: float = Field(default=30.0, ge=1.0, le=100.0)
    risk_per_trade_pct: float = Field(default=0.5, ge=0.05, le=2.0)
    min_reward_risk: float = Field(default=1.5, ge=1.0, le=10.0)
    allow_market_orders: bool = False
    allow_fno: bool = False


def _default_watchlist_500() -> List[str]:
    data_path = Path(__file__).resolve().parent.parent / "market_data" / "nse_500_data.json"
    if data_path.exists():
        try:
            rows = json.loads(data_path.read_text(encoding="utf-8"))
            syms = [str(r["tradingsymbol"]).upper() for r in rows if r.get("tradingsymbol")]
            if syms:
                return syms
        except Exception:
            pass
    return ["GOLDBEES", "SILVERBEES", "TATASTEEL", "IOC", "PNB", "RELIANCE", "SBIN"]


def read_keychain_secret(service: str, account: str) -> Optional[str]:
    """Read a secret from macOS Keychain via `security` CLI if available."""
    try:
        result = subprocess.run(
            ["security", "find-generic-password", "-s", service, "-a", account, "-w"],
            capture_output=True,
            text=True,
            check=False,
            timeout=3,
        )
        if result.returncode == 0:
            val = result.stdout.strip()
            return val if val else None
    except Exception:
        return None
    return None


class Settings(BaseSettings):
    """Master application configuration loaded from environment / .env."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Execution & Safety (India Cash Equity Launch Defaults)
    trading_mode: TradingMode = TradingMode.SEMI_AUTO
    safe_mode: bool = False
    kill_switch_active: bool = False
    use_macos_keychain: bool = False
    fno_enabled: bool = False
    full_auto_enabled: bool = False
    live_ramp_initial_risk_pct: float = Field(default=0.1, gt=0.0, le=1.0)
    semi_auto_mis_alert_time: str = "15:00"

    # Data-Quality & Staleness Guards
    kite_staleness_seconds: int = 15
    yahoo_staleness_seconds: int = 900
    price_divergence_pct: float = 1.0

    # Zerodha Kite Connect & Compliance
    kite_api_key: str = ""
    kite_api_secret: str = ""
    kite_access_token: str = ""
    whitelisted_static_ip: str = ""
    kite_redirect_url: str = "http://127.0.0.1:8000/auth/kite/callback"
    kite_rate_limits: KiteRateLimitConfig = Field(default_factory=KiteRateLimitConfig)

    # Google Gemini
    gemini_api_key: str = ""
    gemini_model: str = "gemini-4-hydrogen"
    gemini_fallback_models: List[str] = Field(
        default_factory=lambda: [
            "gemini-3.8-flash",
            "gemini-3.5-flash",
            "gemini-flash-latest",
        ]
    )
    gemini_prompt_version: str = "v1.0.0"
    ai_trading_enabled: bool = True

    # Capital & Hard Portfolio Risk Limits (INR)
    total_capital: float = Field(default=500000.0, gt=0.0)
    risk_per_trade_pct: float = Field(default=0.5, gt=0.0, le=5.0)
    daily_max_loss_pct: float = Field(default=1.5, gt=0.0, le=10.0)
    weekly_max_loss_pct: float = Field(default=4.0, gt=0.0, le=20.0)
    max_open_positions: int = Field(default=5, ge=1, le=50)
    max_trades_per_day: int = Field(default=10, ge=1, le=100)
    max_orders_per_sec: int = Field(default=3, ge=1, le=10)
    max_consecutive_losses: int = Field(default=3, ge=1, le=20)
    max_single_stock_exposure_pct: float = Field(default=15.0, gt=0.0, le=100.0)
    max_sector_exposure_pct: float = Field(default=30.0, gt=0.0, le=100.0)
    max_strategy_exposure_pct: float = Field(default=40.0, gt=0.0, le=100.0)
    min_reward_risk_ratio: float = Field(default=1.5, ge=1.0, le=10.0)

    # Market Segments & Products (Cash Equity Only at Launch)
    allowed_segments: str = "NSE,BSE"
    allowed_products: str = "CNC,MIS"
    allowed_order_types: str = "LIMIT,SL,SL-M"
    allow_market_orders: bool = False
    allow_amo: bool = False
    avoid_first_last_15_min: bool = True
    mis_squareoff_time: str = "15:10"

    # Cost & Tax Model
    cost_model_version: str = "2026-04-01"
    cost_config_path: Path = Path("./config/india_costs.yaml")

    # Universe & Watchlist
    universe: str = "NIFTY_500"
    watchlist: List[str] = Field(default_factory=_default_watchlist_500)

    # Trading Hours & NSE Holidays (IST)
    market_open_time: str = "09:15"
    market_close_time: str = "15:30"
    holidays: List[str] = Field(
        default_factory=lambda: [
            "2026-01-26",
            "2026-03-03",
            "2026-03-25",
            "2026-04-03",
            "2026-04-14",
            "2026-05-01",
            "2026-08-15",
            "2026-10-02",
            "2026-11-09",
            "2026-12-25",
        ]
    )
    muhurat_dates: List[str] = Field(default_factory=lambda: ["2026-11-08"])

    # Strategies
    enabled_strategies: str = "s1_orb,s4_rs_swing"
    strategy_configs: Dict[str, StrategyRiskConfig] = Field(
        default_factory=lambda: {
            "gemini_value_gap": StrategyRiskConfig(enabled=True, risk_per_trade_pct=0.5),
            "s1_orb": StrategyRiskConfig(enabled=True, risk_per_trade_pct=0.5),
            "s2_vwap_pullback": StrategyRiskConfig(enabled=False, risk_per_trade_pct=0.5),
            "s3_intraday_mr": StrategyRiskConfig(enabled=False, risk_per_trade_pct=0.4),
            "s4_rs_swing": StrategyRiskConfig(enabled=True, risk_per_trade_pct=0.5),
            "s5_donchian_breakout": StrategyRiskConfig(enabled=True, risk_per_trade_pct=0.5),
            "s6_trend_pullback": StrategyRiskConfig(enabled=False, risk_per_trade_pct=0.5),
            "s7_rsi2_mr": StrategyRiskConfig(enabled=False, risk_per_trade_pct=0.4),
            "s8_post_earnings": StrategyRiskConfig(enabled=False, risk_per_trade_pct=0.35),
            "s9_supertrend": StrategyRiskConfig(enabled=False, risk_per_trade_pct=0.5),
            "s10_pairs_rv": StrategyRiskConfig(enabled=False, risk_per_trade_pct=0.5),
            "s11_rs_rotation": StrategyRiskConfig(enabled=False, risk_per_trade_pct=0.5),
            "s12_factor_rotation": StrategyRiskConfig(enabled=False, risk_per_trade_pct=0.5),
            "s13_trend_ensemble": StrategyRiskConfig(enabled=False, risk_per_trade_pct=0.5),
            "s14_vcp_breakout": StrategyRiskConfig(enabled=False, risk_per_trade_pct=0.5),
            "s15_ema_golden_momentum": StrategyRiskConfig(enabled=False, risk_per_trade_pct=0.5),
            "s16_bollinger_squeeze": StrategyRiskConfig(enabled=False, risk_per_trade_pct=0.5),
        }
    )

    # News RSS feeds
    news_rss_feeds: List[str] = Field(
        default_factory=lambda: [
            "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms",
            "https://www.moneycontrol.com/rss/marketreports.xml",
            "https://www.livemint.com/rss/markets",
        ]
    )

    # Storage & Logging
    database_url: str = "sqlite:///./data/trading_bot.db"
    jsonl_log_dir: Path = Path("./logs")
    log_level: str = "INFO"

    # API Server
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    @field_validator("trading_mode", mode="before")
    @classmethod
    def _upper_mode(cls, v: object) -> object:
        if isinstance(v, str):
            val = v.strip().upper()
            if val in ("PAPER", "APPROVAL"):
                return TradingMode.SEMI_AUTO
            if val == "LIVE":
                return TradingMode.FULL_AUTO
            return val
        return v

    def get_allowed_segments(self) -> List[str]:
        segs = [s.strip().upper() for s in self.allowed_segments.split(",") if s.strip()]
        if not self.fno_enabled:
            segs = [s for s in segs if s != "NFO"]
        return segs

    def get_allowed_products(self) -> List[str]:
        prods = [s.strip().upper() for s in self.allowed_products.split(",") if s.strip()]
        if not self.fno_enabled:
            prods = [p for p in prods if p != "NRML"]
        return prods

    def get_allowed_order_types(self) -> List[str]:
        return [s.strip().upper() for s in self.allowed_order_types.split(",") if s.strip()]

    def get_enabled_strategies(self) -> List[str]:
        return [s.strip() for s in self.enabled_strategies.split(",") if s.strip()]

    def resolve_secrets(self) -> "Settings":
        """Optionally hydrate secrets from macOS Keychain when enabled."""
        if not self.use_macos_keychain:
            return self
        updates: Dict[str, str] = {}
        mapping = {
            "kite_api_key": ("trading_bot_kite", "api_key"),
            "kite_api_secret": ("trading_bot_kite", "api_secret"),
            "kite_access_token": ("trading_bot_kite", "access_token"),
            "gemini_api_key": ("trading_bot_gemini", "api_key"),
        }
        for field_name, (service, account) in mapping.items():
            if not getattr(self, field_name):
                secret = read_keychain_secret(service, account)
                if secret:
                    updates[field_name] = secret
        if updates:
            return self.model_copy(update=updates)
        return self


def load_settings() -> Settings:
    """Factory function to load and resolve settings without global mutable state."""
    settings = Settings()
    return settings.resolve_secrets()
