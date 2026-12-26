"""Unit tests for versioned India cost model and informational tax estimator."""

from __future__ import annotations

from pathlib import Path

from backtesting.costs import (
    calculate_india_charges,
    estimate_tax_informational,
    load_cost_config,
)


def test_load_cost_config_from_yaml() -> None:
    cfg = load_cost_config(Path("./config/india_costs.yaml"))
    assert cfg.version == "2026-04-01"
    assert cfg.stt_cnc_buy_pct == 0.1
    assert cfg.dp_charge_cnc_sell_inr == 15.34


def test_cnc_vs_mis_charge_breakdown() -> None:
    cfg = load_cost_config(Path("./config/india_costs.yaml"))
    cnc_buy = calculate_india_charges(100000.0, is_buy=True, product="CNC", exchange="NSE", cfg=cfg)
    cnc_sell = calculate_india_charges(100000.0, is_buy=False, product="CNC", exchange="NSE", cfg=cfg)
    mis_buy = calculate_india_charges(100000.0, is_buy=True, product="MIS", exchange="NSE", cfg=cfg)

    assert cnc_buy.brokerage == 0.0
    assert cnc_buy.dp_charges == 0.0
    assert cnc_sell.dp_charges == 15.34
    assert cnc_buy.stamp_duty == 15.0
    assert mis_buy.brokerage == 20.0
    assert mis_buy.stt == 0.0


def test_informational_tax_stcg_ltcg_and_mis() -> None:
    cfg = load_cost_config(Path("./config/india_costs.yaml"))
    stcg = estimate_tax_informational(50000.0, holding_days=60, product="CNC", cfg=cfg)
    assert stcg["category"] == "STCG"
    assert stcg["estimated_tax_inr"] == 10000.0

    ltcg = estimate_tax_informational(225000.0, holding_days=400, product="CNC", cfg=cfg)
    assert ltcg["category"] == "LTCG"
    assert ltcg["estimated_tax_inr"] == 12500.0

    mis = estimate_tax_informational(20000.0, holding_days=0, product="MIS", cfg=cfg)
    assert mis["category"] == "SPECULATIVE_BUSINESS_INCOME"
