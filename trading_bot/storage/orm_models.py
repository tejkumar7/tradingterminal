"""SQLAlchemy 2.x ORM models for the 15-table SQLite WAL / PostgreSQL schema."""

from __future__ import annotations

from sqlalchemy import Boolean, Column, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Declarative base for all ORM models."""


class InstrumentORM(Base):
    __tablename__ = "instruments"

    instrument_token = Column(Integer, primary_key=True)
    tradingsymbol = Column(String(64), nullable=False, index=True)
    exchange = Column(String(16), nullable=False, default="NSE")
    isin = Column(String(32), nullable=True)
    series = Column(String(16), nullable=False, default="EQ")
    sector = Column(String(64), nullable=False, default="UNKNOWN")
    tick_size = Column(Float, nullable=False, default=0.05)
    lot_size = Column(Integer, nullable=False, default=1)
    freeze_qty = Column(Integer, nullable=False, default=100000)
    upper_circuit = Column(Float, nullable=True)
    lower_circuit = Column(Float, nullable=True)
    is_asm = Column(Boolean, nullable=False, default=False)
    is_gsm = Column(Boolean, nullable=False, default=False)
    is_t2t = Column(Boolean, nullable=False, default=False)
    is_fno_ban = Column(Boolean, nullable=False, default=False)
    avg_daily_turnover = Column(Float, nullable=False, default=0.0)
    updated_at = Column(String(64), nullable=False)


class CandleORM(Base):
    __tablename__ = "candles"

    instrument_token = Column(Integer, primary_key=True)
    interval = Column(String(16), primary_key=True)
    timestamp = Column(String(64), primary_key=True)
    open = Column(Float, nullable=False)
    high = Column(Float, nullable=False)
    low = Column(Float, nullable=False)
    close = Column(Float, nullable=False)
    volume = Column(Integer, nullable=False)
    adjusted_factor = Column(Float, nullable=False, default=1.0)


class MarketIntelORM(Base):
    __tablename__ = "market_intel_items"

    intel_id = Column(String(64), primary_key=True)
    source = Column(String(64), nullable=False)
    adapter_health = Column(String(32), nullable=False, default="HEALTHY")
    title = Column(Text, nullable=False)
    url = Column(Text, nullable=False)
    content_hash = Column(String(64), unique=True, nullable=False, index=True)
    published_at = Column(String(64), nullable=False)
    symbols_json = Column(Text, nullable=False)
    isin_list_json = Column(Text, nullable=False)
    freshness_score = Column(Float, nullable=False)
    reliability_score = Column(Float, nullable=False)
    materiality_score = Column(Float, nullable=False)
    raw_text = Column(Text, nullable=False)


class GeminiAnalysisORM(Base):
    __tablename__ = "gemini_analyses"

    analysis_id = Column(String(64), primary_key=True)
    content_hash = Column(String(64), nullable=False, index=True)
    intel_id = Column(String(64), ForeignKey("market_intel_items.intel_id"), nullable=True)
    model = Column(String(64), nullable=False)
    prompt_version = Column(String(32), nullable=False)
    event_type = Column(String(64), nullable=False)
    sentiment_score = Column(Float, nullable=False)
    confidence = Column(Float, nullable=False)
    materiality_score = Column(Float, nullable=False)
    recommended_action = Column(String(32), nullable=False)
    evidence_quotes_json = Column(Text, nullable=False)
    quotes_verified = Column(Boolean, nullable=False, default=False)
    latency_ms = Column(Integer, nullable=False, default=0)
    raw_response = Column(Text, nullable=False)
    created_at = Column(String(64), nullable=False)


class GeminiOutcomeORM(Base):
    __tablename__ = "gemini_outcome_tracking"

    id = Column(Integer, primary_key=True, autoincrement=True)
    analysis_id = Column(String(64), ForeignKey("gemini_analyses.analysis_id"), nullable=False)
    symbol = Column(String(64), nullable=False)
    fwd_1d_ret = Column(Float, nullable=True)
    fwd_5d_ret = Column(Float, nullable=True)
    fwd_20d_ret = Column(Float, nullable=True)
    evaluated_at = Column(String(64), nullable=False)


class StrategyGateORM(Base):
    __tablename__ = "strategy_gates"

    strategy_name = Column(String(64), primary_key=True)
    current_gate = Column(Integer, nullable=False, default=1)
    backtest_passed = Column(Boolean, nullable=False, default=False)
    walkforward_passed = Column(Boolean, nullable=False, default=False)
    monte_carlo_passed = Column(Boolean, nullable=False, default=False)
    live_ramp_step = Column(Integer, nullable=False, default=1)
    current_risk_pct = Column(Float, nullable=False, default=0.1)
    full_auto_enabled = Column(Boolean, nullable=False, default=False)
    expectancy_band_low = Column(Float, nullable=True)
    expectancy_band_high = Column(Float, nullable=True)
    updated_at = Column(String(64), nullable=False)


class SignalORM(Base):
    __tablename__ = "signals"

    signal_id = Column(String(64), primary_key=True)
    correlation_id = Column(String(64), nullable=False, index=True)
    strategy = Column(String(64), nullable=False)
    symbol = Column(String(64), nullable=False)
    exchange = Column(String(16), nullable=False)
    side = Column(String(8), nullable=False)
    product = Column(String(16), nullable=False)
    entry_price = Column(Float, nullable=False)
    stop_loss = Column(Float, nullable=False)
    target_price = Column(Float, nullable=False)
    regime_snapshot_json = Column(Text, nullable=False, default="{}")
    invalidation_condition = Column(Text, nullable=False, default="")
    status = Column(String(32), nullable=False)
    created_at = Column(String(64), nullable=False)


class RiskApprovalORM(Base):
    __tablename__ = "risk_approvals"

    approval_id = Column(String(64), primary_key=True)
    signal_id = Column(String(64), ForeignKey("signals.signal_id"), nullable=False)
    correlation_id = Column(String(64), nullable=False)
    passed = Column(Boolean, nullable=False)
    approved_qty = Column(Integer, nullable=False)
    risk_amount_inr = Column(Float, nullable=False)
    cost_adjusted_ev_inr = Column(Float, nullable=False, default=0.0)
    checks_json = Column(Text, nullable=False)
    block_reasons_json = Column(Text, nullable=False)
    created_at = Column(String(64), nullable=False)


class OrderORM(Base):
    __tablename__ = "orders"

    order_id = Column(String(64), primary_key=True)
    correlation_id = Column(String(64), nullable=False, index=True)
    idempotency_key = Column(String(64), unique=True, nullable=False)
    signal_id = Column(String(64), ForeignKey("signals.signal_id"), nullable=False)
    approval_id = Column(String(64), ForeignKey("risk_approvals.approval_id"), nullable=False)
    broker_order_id = Column(String(64), nullable=True)
    broker_tag = Column(String(32), nullable=True)
    symbol = Column(String(64), nullable=False)
    exchange = Column(String(16), nullable=False)
    side = Column(String(8), nullable=False)
    qty = Column(Integer, nullable=False)
    filled_qty = Column(Integer, nullable=False, default=0)
    product = Column(String(16), nullable=False)
    order_type = Column(String(16), nullable=False)
    price = Column(Float, nullable=True)
    trigger_price = Column(Float, nullable=True)
    avg_fill_price = Column(Float, nullable=True)
    status = Column(String(32), nullable=False)
    mode = Column(String(16), nullable=False)
    rejection_reason = Column(Text, nullable=True)
    created_at = Column(String(64), nullable=False)
    updated_at = Column(String(64), nullable=False)


class BrokerStopORM(Base):
    __tablename__ = "broker_stops"

    stop_id = Column(String(64), primary_key=True)
    parent_order_id = Column(String(64), ForeignKey("orders.order_id"), nullable=False)
    broker_stop_id_or_gtt_id = Column(String(64), nullable=True)
    stop_type = Column(String(16), nullable=False)
    trigger_price = Column(Float, nullable=False)
    verified = Column(Boolean, nullable=False, default=False)
    status = Column(String(32), nullable=False)
    created_at = Column(String(64), nullable=False)


class PositionORM(Base):
    __tablename__ = "positions"

    position_id = Column(String(64), primary_key=True)
    symbol = Column(String(64), nullable=False)
    exchange = Column(String(16), nullable=False)
    product = Column(String(16), nullable=False)
    strategy = Column(String(64), nullable=False)
    side = Column(String(8), nullable=False)
    qty = Column(Integer, nullable=False)
    avg_entry_price = Column(Float, nullable=False)
    stop_loss = Column(Float, nullable=False)
    target_price = Column(Float, nullable=True)
    trailing_stop = Column(Float, nullable=True)
    managed_by_bot = Column(Boolean, nullable=False, default=True)
    mode = Column(String(16), nullable=False)
    is_open = Column(Boolean, nullable=False, default=True)
    realized_pnl = Column(Float, nullable=False, default=0.0)
    opened_at = Column(String(64), nullable=False)
    closed_at = Column(String(64), nullable=True)


class TaxLotORM(Base):
    __tablename__ = "tax_lots"

    lot_id = Column(String(64), primary_key=True)
    symbol = Column(String(64), nullable=False)
    buy_date = Column(String(64), nullable=False)
    qty_remaining = Column(Integer, nullable=False)
    cost_basis_per_share = Column(Float, nullable=False)
    charges_allocated = Column(Float, nullable=False)
    product = Column(String(16), nullable=False)


class BacktestRunORM(Base):
    __tablename__ = "backtest_runs"

    run_id = Column(String(64), primary_key=True)
    strategy = Column(String(64), nullable=False)
    config_json = Column(Text, nullable=False)
    cost_model_version = Column(String(32), nullable=False)
    is_walkforward = Column(Boolean, nullable=False, default=False)
    metrics_json = Column(Text, nullable=False)
    monte_carlo_json = Column(Text, nullable=False, default="{}")
    equity_curve_json = Column(Text, nullable=False)
    created_at = Column(String(64), nullable=False)


class AuditEventORM(Base):
    __tablename__ = "audit_events"

    id = Column(Integer, primary_key=True, autoincrement=True)
    correlation_id = Column(String(64), nullable=True, index=True)
    event_type = Column(String(64), nullable=False)
    actor = Column(String(64), nullable=False, default="SYSTEM")
    payload_json = Column(Text, nullable=False)
    created_at = Column(String(64), nullable=False)


class EodReportORM(Base):
    __tablename__ = "eod_reports"

    report_date = Column(String(32), primary_key=True)
    gross_pnl = Column(Float, nullable=False)
    total_charges = Column(Float, nullable=False)
    net_pnl = Column(Float, nullable=False)
    strategy_stats_json = Column(Text, nullable=False)
    slippage_summary_json = Column(Text, nullable=False)
    risk_events_json = Column(Text, nullable=False)
    created_at = Column(String(64), nullable=False)
