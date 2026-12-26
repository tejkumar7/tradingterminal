"""Unit tests for MomentumBreakout, NewsCatalyst, and BacktestEngine."""

from __future__ import annotations

from ai.schemas import GeminiAnalysis, RecommendedAction
from backtesting.engine import BacktestEngine, SIMULATION_DISCLAIMER
from market_data.historical_data import generate_synthetic_candles
from strategies.base import StrategyContext
from strategies.momentum_breakout import MomentumBreakoutStrategy
from strategies.news_catalyst import NewsCatalystStrategy


def test_momentum_breakout_generates_buy_signal() -> None:
    candles = generate_synthetic_candles(base_price=1000.0, count=50, trend_per_bar=0.009, volatility=0.005)
    strat = MomentumBreakoutStrategy(lookback=20, volume_multiplier=0.5)
    sig = strat.generate_signal(StrategyContext(symbol="RELIANCE", sector="ENERGY", candles=candles))
    assert sig is not None
    assert sig.stop_loss < sig.entry_price < sig.target_price


def test_news_catalyst_requires_high_materiality_and_price_confirmation() -> None:
    candles = generate_synthetic_candles(base_price=500.0, count=30, trend_per_bar=0.008)
    candles[-1].volume = candles[-2].volume + 10000
    candles[-1].close = candles[-2].close * 1.02

    analysis = GeminiAnalysis(
        event_type="ORDER_WIN",
        affected_symbols=["LT"],
        sentiment_score=0.8,
        confidence=0.85,
        expected_time_horizon="1-5 days",
        bull_case="Large order win boosts revenue visibility.",
        bear_case="Execution margin risk.",
        key_risks=["Supply chain"],
        materiality_score=0.80,
        recommended_action=RecommendedAction.PROPOSE_TRADE,
        evidence_quotes=["Order win"],
        data_gaps=[],
    )
    strat = NewsCatalystStrategy()
    sig = strat.generate_signal(
        StrategyContext(symbol="LT", sector="INFRA", candles=candles, gemini_analyses=[analysis])
    )
    assert sig is not None
    assert sig.symbol == "LT"


def test_backtest_engine_includes_disclaimer_and_metrics() -> None:
    candles = generate_synthetic_candles(base_price=1000.0, count=120, trend_per_bar=0.005)
    engine = BacktestEngine(initial_capital=500000.0)
    result = engine.run(MomentumBreakoutStrategy(volume_multiplier=0.8), "RELIANCE", candles)
    assert result.disclaimer == SIMULATION_DISCLAIMER
    assert "sharpe_ratio" in result.metrics
    assert len(result.equity_curve) > 10
