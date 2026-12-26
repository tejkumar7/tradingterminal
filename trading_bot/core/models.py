"""Pydantic v2 domain models for signals, orders, positions, risk, and news."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator

from core.utils import now_ist


class Side(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class Segment(str, Enum):
    NSE = "NSE"
    BSE = "BSE"
    NFO = "NFO"


class ProductType(str, Enum):
    CNC = "CNC"
    MIS = "MIS"
    NRML = "NRML"


class OrderType(str, Enum):
    LIMIT = "LIMIT"
    MARKET = "MARKET"
    SL = "SL"
    SL_M = "SL-M"


class Variety(str, Enum):
    REGULAR = "regular"
    AMO = "amo"


class SignalStatus(str, Enum):
    WATCHING = "WATCHING"
    SIGNAL_GENERATED = "SIGNAL_GENERATED"
    RISK_CHECK_PASSED = "RISK_CHECK_PASSED"
    AWAITING_APPROVAL = "AWAITING_APPROVAL"
    ORDER_SENT = "ORDER_SENT"
    FILLED = "FILLED"
    REJECTED = "REJECTED"
    EXITED = "EXITED"


class OrderStatus(str, Enum):
    ORDER_REQUESTED = "ORDER_REQUESTED"
    ORDER_ACCEPTED = "ORDER_ACCEPTED"
    ORDER_EXECUTED = "ORDER_EXECUTED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    ORDER_REJECTED = "ORDER_REJECTED"
    CANCELLED = "CANCELLED"


class Instrument(BaseModel):
    model_config = ConfigDict(frozen=True)

    instrument_token: int
    tradingsymbol: str
    exchange: str = "NSE"
    segment: str = "NSE"
    name: str = ""
    lot_size: int = 1
    tick_size: float = 0.05
    sector: str = "UNKNOWN"
    isin: Optional[str] = None
    expiry: Optional[str] = None
    strike: Optional[float] = None
    instrument_type: str = "EQ"


class Candle(BaseModel):
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: int
    oi: Optional[int] = None


class Tick(BaseModel):
    instrument_token: int
    tradingsymbol: str
    last_price: float
    volume: int = 0
    vwap: Optional[float] = None
    day_high: Optional[float] = None
    day_low: Optional[float] = None
    change_pct: float = 0.0
    timestamp: datetime = Field(default_factory=now_ist)


class TradeSignal(BaseModel):
    """Output of a strategy before risk sizing and approval."""

    signal_id: str
    strategy: str
    symbol: str
    exchange: str = "NSE"
    segment: Segment = Segment.NSE
    side: Side
    entry_price: float = Field(gt=0.0)
    stop_loss: float = Field(gt=0.0)
    target_price: float = Field(gt=0.0)
    product: ProductType = ProductType.CNC
    order_type: OrderType = OrderType.LIMIT
    confidence: float = Field(ge=0.0, le=1.0)
    thesis: str
    invalidation_condition: str = ""
    status: SignalStatus = SignalStatus.SIGNAL_GENERATED
    sector: str = "UNKNOWN"
    lot_size: int = 1
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=now_ist)

    @model_validator(mode="after")
    def _validate_stop_and_target(self) -> "TradeSignal":
        if self.side == Side.BUY:
            if self.stop_loss >= self.entry_price:
                raise ValueError("BUY signal stop_loss must be below entry_price")
            if self.target_price <= self.entry_price:
                raise ValueError("BUY signal target_price must be above entry_price")
        else:
            if self.stop_loss <= self.entry_price:
                raise ValueError("SELL signal stop_loss must be above entry_price")
            if self.target_price >= self.entry_price:
                raise ValueError("SELL signal target_price must be below entry_price")
        return self

    @property
    def reward_risk_ratio(self) -> float:
        risk = abs(self.entry_price - self.stop_loss)
        reward = abs(self.target_price - self.entry_price)
        return round(reward / risk, 4) if risk > 0 else 0.0


class RiskApprovalRecord(BaseModel):
    """Immutable deterministic risk-engine decision required before any order."""

    approval_id: str
    signal_id: str
    approved: bool
    approved_quantity: int = Field(ge=0)
    risk_amount_inr: float = Field(ge=0.0)
    position_notional_inr: float = Field(ge=0.0)
    reward_risk_ratio: float = Field(ge=0.0)
    reasons: List[str] = Field(default_factory=list)
    checks_passed: List[str] = Field(default_factory=list)
    evaluated_at: datetime = Field(default_factory=now_ist)


class OrderRequest(BaseModel):
    """Order intent produced after RiskApprovalRecord passes."""

    idempotency_key: str
    signal_id: str
    approval_id: str
    strategy: str
    symbol: str
    exchange: str = "NSE"
    segment: Segment = Segment.NSE
    side: Side
    quantity: int = Field(gt=0)
    price: Optional[float] = None
    trigger_price: Optional[float] = None
    stop_loss: float = Field(gt=0.0)
    target_price: Optional[float] = None
    product: ProductType = ProductType.CNC
    order_type: OrderType = OrderType.LIMIT
    variety: Variety = Variety.REGULAR
    correlation_id: str
    created_at: datetime = Field(default_factory=now_ist)


class OrderRecord(BaseModel):
    """Tracked order lifecycle state."""

    order_id: str
    broker_order_id: Optional[str] = None
    idempotency_key: str
    signal_id: str
    approval_id: str
    strategy: str
    symbol: str
    exchange: str
    side: Side
    quantity: int
    filled_quantity: int = 0
    price: Optional[float] = None
    average_price: Optional[float] = None
    stop_loss: float
    product: ProductType
    order_type: OrderType
    status: OrderStatus = OrderStatus.ORDER_REQUESTED
    mode: str = "PAPER"
    rejection_reason: Optional[str] = None
    correlation_id: str
    created_at: datetime = Field(default_factory=now_ist)
    updated_at: datetime = Field(default_factory=now_ist)


class Position(BaseModel):
    """Active open position."""

    position_id: str
    symbol: str
    exchange: str = "NSE"
    sector: str = "UNKNOWN"
    strategy: str
    side: Side
    quantity: int = Field(gt=0)
    entry_price: float = Field(gt=0.0)
    current_price: float = Field(gt=0.0)
    stop_loss: float = Field(gt=0.0)
    target_price: Optional[float] = None
    trailing_stop: Optional[float] = None
    product: ProductType = ProductType.CNC
    mode: str = "PAPER"
    opened_at: datetime = Field(default_factory=now_ist)

    @property
    def unrealized_pnl(self) -> float:
        direction = 1 if self.side == Side.BUY else -1
        return round((self.current_price - self.entry_price) * self.quantity * direction, 2)

    @property
    def open_risk_inr(self) -> float:
        return round(abs(self.entry_price - self.stop_loss) * self.quantity, 2)

    @property
    def notional_value(self) -> float:
        return round(self.current_price * self.quantity, 2)


class PortfolioSnapshot(BaseModel):
    """Current portfolio and risk state passed into RiskEngine."""

    account_equity: float
    available_margin: float
    realized_pnl_today: float = 0.0
    unrealized_pnl_today: float = 0.0
    open_positions: List[Position] = Field(default_factory=list)
    kill_switch_active: bool = False
    safe_mode: bool = True

    @property
    def total_pnl_today(self) -> float:
        return round(self.realized_pnl_today + self.unrealized_pnl_today, 2)
