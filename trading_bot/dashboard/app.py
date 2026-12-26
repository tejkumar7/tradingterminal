"""Local Streamlit trading workstation dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure trading_bot/ is on sys.path when launched via `streamlit run dashboard/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from ai.schemas import NewsEventPayload
from app.main import AppContainer, build_container
from backtesting.engine import BacktestEngine, SIMULATION_DISCLAIMER
from dashboard.components.controls import render_sidebar_controls
from market_data.historical_data import generate_synthetic_candles
from strategies.base import StrategyContext
from strategies.momentum_breakout import MomentumBreakoutStrategy
from strategies.news_catalyst import NewsCatalystStrategy

st.set_page_config(page_title="Indian Market Trading Workstation", layout="wide")


@st.cache_resource
def get_container() -> AppContainer:
    return build_container(use_mocks=True)


def main() -> None:
    container = get_container()
    render_sidebar_controls(container)

    st.title("Indian Market Trading Research & Execution Workstation")
    st.caption(
        f"Mode: **{container.settings.trading_mode.value}** | "
        f"SAFE MODE: **{'ON' if container.settings.safe_mode else 'OFF'}** | "
        f"Kill Switch: **{'ACTIVE' if container.kill_switch.is_active else 'CLEAR'}**"
    )

    positions = container.repo.list_open_positions()
    unrealized = sum(p.unrealized_pnl for p in positions)
    open_risk = sum(p.open_risk_inr for p in positions)
    margin_used = sum(p.notional_value for p in positions)
    daily_loss_limit = container.settings.total_capital * (container.settings.daily_max_loss_pct / 100.0)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Account Equity", f"₹{container.settings.total_capital:,.0f}")
    c2.metric("Unrealized P&L", f"₹{unrealized:,.2f}")
    c3.metric("Open Risk", f"₹{open_risk:,.2f}")
    c4.metric("Margin Used", f"₹{margin_used:,.0f}")
    c5.metric("Daily Loss Limit", f"₹{daily_loss_limit:,.0f}")

    tabs = st.tabs(
        [
            "Live Market & Watchlist",
            "Live Signals & Planned Trades",
            "Open Positions",
            "Orders & Reconciliation",
            "News & Gemini Triage",
            "Backtest Simulation",
        ]
    )

    with tabs[0]:
        st.subheader("Watchlist Overview")
        rows = []
        for inst in container.instruments.list_all():
            candles = generate_synthetic_candles(base_price=1200.0, count=30)
            last = candles[-1]
            prev = candles[-2]
            chg = round((last.close - prev.close) / prev.close * 100.0, 2)
            rows.append(
                {
                    "Symbol": inst.tradingsymbol,
                    "Sector": inst.sector,
                    "Last Price": last.close,
                    "Change %": chg,
                    "Day High": last.high,
                    "Day Low": last.low,
                    "Volume": last.volume,
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

    with tabs[1]:
        st.subheader("Live Signals")
        signals = container.repo.list_signals(limit=50)
        if signals:
            st.dataframe(pd.DataFrame(signals), use_container_width=True)
        else:
            st.info("No signals recorded yet. Run a paper scan below.")
        if st.button("Run Sample Momentum Scan (Paper)"):
            strat = MomentumBreakoutStrategy()
            candles = generate_synthetic_candles(base_price=1400.0, count=60, trend_per_bar=0.008)
            sig = strat.generate_signal(StrategyContext(symbol="RELIANCE", sector="ENERGY", candles=candles))
            if sig:
                container.repo.save_signal(sig)
                st.success(f"Signal generated for {sig.symbol}: Entry ₹{sig.entry_price}, SL ₹{sig.stop_loss}")
                st.rerun()
            else:
                st.warning("No breakout setup triggered on current bar.")

    with tabs[2]:
        st.subheader("Open Positions")
        if positions:
            pos_rows = [
                {
                    "Symbol": p.symbol,
                    "Strategy": p.strategy,
                    "Side": p.side.value,
                    "Qty": p.quantity,
                    "Entry": p.entry_price,
                    "Current": p.current_price,
                    "Stop Loss": p.stop_loss,
                    "Target": p.target_price,
                    "Unrealized P&L": p.unrealized_pnl,
                    "Open Risk": p.open_risk_inr,
                }
                for p in positions
            ]
            st.dataframe(pd.DataFrame(pos_rows), use_container_width=True)
        else:
            st.info("No open positions.")

    with tabs[3]:
        st.subheader("Orders & Execution")
        orders = container.repo.list_orders(limit=100)
        if orders:
            st.dataframe(pd.DataFrame(orders), use_container_width=True)
        else:
            st.info("No orders placed yet.")

    with tabs[4]:
        st.subheader("News & Gemini Structured Analysis")
        sample_headline = st.text_input(
            "Test News Headline",
            value="Reliance Industries wins major green energy order, Q3 profit beats estimates",
        )
        if st.button("Analyze with GeminiService"):
            payload = NewsEventPayload(
                news_id="demo_news_1",
                title=sample_headline,
                source="NSE_FILING",
                published_at="2026-11-25T10:30:00+05:30",
                body=sample_headline,
                candidate_symbols=["RELIANCE"],
            )
            analysis = container.gemini.analyze_news(payload)
            st.json(analysis.model_dump(mode="json"))

    with tabs[5]:
        st.subheader("Strategy Backtest (Simulated)")
        st.warning(SIMULATION_DISCLAIMER)
        if st.button("Run Momentum Breakout Backtest"):
            engine = BacktestEngine(initial_capital=container.settings.total_capital)
            candles = generate_synthetic_candles(base_price=1000.0, count=140, trend_per_bar=0.004)
            res = engine.run(MomentumBreakoutStrategy(), "RELIANCE", candles, sector="ENERGY")
            st.json(res.metrics)
            st.line_chart(res.equity_curve)


if __name__ == "__main__":
    main()
