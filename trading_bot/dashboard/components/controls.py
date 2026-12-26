"""Dashboard risk and controls sidebar component."""

from __future__ import annotations

import streamlit as st

from app.config import TradingMode
from app.main import AppContainer


def render_sidebar_controls(container: AppContainer) -> None:
    st.sidebar.header("Workstation Controls")

    mode_options = [TradingMode.PAPER.value, TradingMode.APPROVAL.value, TradingMode.LIVE.value]
    current_idx = mode_options.index(container.settings.trading_mode.value)
    selected_mode = st.sidebar.selectbox("Execution Mode", mode_options, index=current_idx)
    safe_mode = st.sidebar.toggle("SAFE MODE (Disable Live Orders)", value=container.settings.safe_mode)

    if selected_mode == TradingMode.LIVE.value and safe_mode:
        st.sidebar.warning("LIVE mode is blocked while SAFE MODE is enabled.")

    container.settings.trading_mode = TradingMode(selected_mode)
    container.settings.safe_mode = safe_mode

    st.sidebar.divider()
    st.sidebar.subheader("Strategy Toggles")
    for name, cfg in container.settings.strategy_configs.items():
        cfg.enabled = st.sidebar.checkbox(name, value=cfg.enabled)

    st.sidebar.divider()
    st.sidebar.subheader("Emergency Kill Switch")
    if container.kill_switch.is_active:
        st.sidebar.error("KILL SWITCH ACTIVE")
        if st.sidebar.button("Reset Kill Switch"):
            container.kill_switch.reset("Reset from Streamlit dashboard")
            st.rerun()
    else:
        close_all = st.sidebar.checkbox("Square off open positions on engage", value=False)
        if st.sidebar.button("ENGAGE KILL SWITCH", type="primary"):
            container.kill_switch.engage("Manual dashboard kill switch", kite=container.kite, close_positions=close_all)
            st.rerun()
