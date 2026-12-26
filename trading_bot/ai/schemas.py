"""Pydantic schemas for Gemini structured output (no executable order parameters)."""

from __future__ import annotations

from enum import Enum
from typing import List

from pydantic import BaseModel, ConfigDict, Field


class RecommendedAction(str, Enum):
    IGNORE = "IGNORE"
    WATCH = "WATCH"
    RESEARCH = "RESEARCH"
    PROPOSE_TRADE = "PROPOSE_TRADE"


class NewsEventPayload(BaseModel):
    """Structured input sent to GeminiService."""

    news_id: str
    title: str
    source: str
    published_at: str
    body: str
    candidate_symbols: List[str] = Field(default_factory=list)
    language: str = "en"


class GeminiAnalysis(BaseModel):
    """Schema-constrained output from Gemini. Never includes order quantities or execution params."""

    model_config = ConfigDict(extra="forbid")

    event_type: str
    affected_symbols: List[str] = Field(default_factory=list)
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    expected_time_horizon: str
    bull_case: str
    bear_case: str
    key_risks: List[str] = Field(default_factory=list)
    materiality_score: float = Field(ge=0.0, le=1.0)
    recommended_action: RecommendedAction
    evidence_quotes: List[str] = Field(default_factory=list)
    data_gaps: List[str] = Field(default_factory=list)
    prompt_version: str = "v1.0.0"


class ValueGapOpportunity(BaseModel):
    """Structured value-gap trade idea identified by Gemini."""

    symbol: str
    action: str = "BUY"  # BUY, HOLD, AVOID
    conviction: float
    current_price: float
    estimated_fair_value: float
    value_gap_pct: float
    catalyst_or_gap_reason: str
    suggested_stop_loss_pct: float = 2.0
    suggested_target_pct: float = 4.5
    horizon: str = "SWING_2_5D"


class ValueGapScanResult(BaseModel):
    """Batch response from Gemini value-gap market scan."""

    model_used: str = ""
    market_regime_summary: str = ""
    opportunities: List[ValueGapOpportunity] = Field(default_factory=list)
