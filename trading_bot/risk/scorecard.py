"""Deterministic Trade Scorecard (0-100) with named weighted components."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List


class ScorecardVerdict(str, Enum):
    TAKE = "TAKE"
    MARGINAL = "MARGINAL"
    SKIP = "SKIP"


@dataclass(frozen=True)
class ScorecardInput:
    strategy_edge_score: float       # 0..100 (from backtest + live expectancy)
    regime_fit_score: float          # 0..100
    reward_risk_score: float         # 0..100 (after costs)
    liquidity_slippage_score: float  # 0..100
    event_risk_score: float          # 0..100 (100 = no event conflict)
    data_quality_score: float        # 0..100 (Kite/Yahoo agreement + freshness)
    correlation_score: float         # 0..100 (diversification vs open positions)
    time_of_day_score: float         # 0..100
    risk_passed: bool = True
    notes: Dict[str, str] = field(default_factory=dict)


WEIGHTS: Dict[str, float] = {
    "strategy_edge": 0.20,
    "regime_fit": 0.15,
    "reward_risk_after_costs": 0.15,
    "liquidity_slippage": 0.15,
    "event_risk": 0.10,
    "data_quality": 0.10,
    "correlation_concentration": 0.10,
    "time_of_day": 0.05,
}


@dataclass(frozen=True)
class ScorecardComponent:
    name: str
    weight: float
    raw_score: float
    weighted_score: float
    passed: bool


@dataclass(frozen=True)
class TradeScorecard:
    total_score: float
    verdict: ScorecardVerdict
    components: List[ScorecardComponent]
    failing_components: List[str]
    inputs: Dict[str, float]


def compute_trade_scorecard(
    inp: ScorecardInput,
    take_threshold: float = 70.0,
    marginal_threshold: float = 55.0,
    min_component_score: float = 40.0,
) -> TradeScorecard:
    """Compute a deterministic 0-100 scorecard from weighted inputs (no LLM opinion)."""
    raw_map: Dict[str, float] = {
        "strategy_edge": max(0.0, min(100.0, inp.strategy_edge_score)),
        "regime_fit": max(0.0, min(100.0, inp.regime_fit_score)),
        "reward_risk_after_costs": max(0.0, min(100.0, inp.reward_risk_score)),
        "liquidity_slippage": max(0.0, min(100.0, inp.liquidity_slippage_score)),
        "event_risk": max(0.0, min(100.0, inp.event_risk_score)),
        "data_quality": max(0.0, min(100.0, inp.data_quality_score)),
        "correlation_concentration": max(0.0, min(100.0, inp.correlation_score)),
        "time_of_day": max(0.0, min(100.0, inp.time_of_day_score)),
    }

    components: List[ScorecardComponent] = []
    failing: List[str] = []
    total = 0.0

    for name, weight in WEIGHTS.items():
        raw = round(raw_map[name], 2)
        weighted = round(raw * weight, 2)
        passed = raw >= min_component_score
        if not passed:
            failing.append(name)
        total += raw * weight
        components.append(
            ScorecardComponent(
                name=name,
                weight=weight,
                raw_score=raw,
                weighted_score=weighted,
                passed=passed,
            )
        )

    total_rounded = round(total, 2)
    if not inp.risk_passed or failing or total_rounded < marginal_threshold:
        verdict = ScorecardVerdict.SKIP
        if not inp.risk_passed and "risk_engine" not in failing:
            failing.append("risk_engine")
    elif total_rounded >= take_threshold:
        verdict = ScorecardVerdict.TAKE
    else:
        verdict = ScorecardVerdict.MARGINAL

    return TradeScorecard(
        total_score=total_rounded,
        verdict=verdict,
        components=components,
        failing_components=failing,
        inputs=raw_map,
    )
