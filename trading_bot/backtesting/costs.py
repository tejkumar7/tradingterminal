"""Versioned India equity cost & informational tax model loaded from YAML."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclass(frozen=True)
class CostConfig:
    version: str = "2026-04-01"
    effective_date: str = "2026-04-01"
    cnc_delivery_brokerage_pct: float = 0.0
    mis_intraday_brokerage_pct: float = 0.03
    mis_intraday_cap_inr: float = 20.0
    stt_cnc_buy_pct: float = 0.1
    stt_cnc_sell_pct: float = 0.1
    stt_mis_buy_pct: float = 0.0
    stt_mis_sell_pct: float = 0.025
    nse_txn_pct: float = 0.00297
    bse_txn_pct: float = 0.00375
    sebi_turnover_pct: float = 0.0001
    stamp_cnc_buy_pct: float = 0.015
    stamp_mis_buy_pct: float = 0.003
    gst_rate_pct: float = 18.0
    dp_charge_cnc_sell_inr: float = 15.34
    slippage_bps: float = 5.0
    stcg_rate_pct: float = 20.0
    ltcg_rate_pct: float = 12.5
    ltcg_annual_exemption_inr: float = 125000.0
    ltcg_holding_days: int = 365


@dataclass(frozen=True)
class ChargeBreakdown:
    brokerage: float
    stt: float
    exchange_txn: float
    sebi_charges: float
    stamp_duty: float
    gst: float
    dp_charges: float
    slippage: float
    total_charges: float
    cost_model_version: str


def load_cost_config(yaml_path: Optional[Path] = None) -> CostConfig:
    """Load versioned cost rates from YAML config file."""
    path = yaml_path or Path("./config/india_costs.yaml")
    if not path.exists():
        return CostConfig()
    data: Dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    brok = data.get("brokerage", {})
    stt = data.get("stt", {})
    exch = data.get("exchange_txn_charges", {})
    sebi = data.get("sebi_charges", {})
    stamp = data.get("stamp_duty", {})
    gst = data.get("gst", {})
    dp = data.get("dp_charges", {})
    slip = data.get("slippage", {})
    tax = data.get("tax_informational", {})
    return CostConfig(
        version=str(data.get("version", "2026-04-01")),
        effective_date=str(data.get("effective_date", "2026-04-01")),
        cnc_delivery_brokerage_pct=float(brok.get("cnc_delivery_pct", 0.0)),
        mis_intraday_brokerage_pct=float(brok.get("mis_intraday_pct", 0.03)),
        mis_intraday_cap_inr=float(brok.get("mis_intraday_cap_inr", 20.0)),
        stt_cnc_buy_pct=float(stt.get("cnc_buy_pct", 0.1)),
        stt_cnc_sell_pct=float(stt.get("cnc_sell_pct", 0.1)),
        stt_mis_buy_pct=float(stt.get("mis_buy_pct", 0.0)),
        stt_mis_sell_pct=float(stt.get("mis_sell_pct", 0.025)),
        nse_txn_pct=float(exch.get("NSE_pct", 0.00297)),
        bse_txn_pct=float(exch.get("BSE_pct", 0.00375)),
        sebi_turnover_pct=float(sebi.get("turnover_pct", 0.0001)),
        stamp_cnc_buy_pct=float(stamp.get("cnc_buy_pct", 0.015)),
        stamp_mis_buy_pct=float(stamp.get("mis_buy_pct", 0.003)),
        gst_rate_pct=float(gst.get("rate_pct", 18.0)),
        dp_charge_cnc_sell_inr=float(dp.get("cnc_sell_per_scrip_inr", 15.34)),
        slippage_bps=float(slip.get("default_bps", 5.0)),
        stcg_rate_pct=float(tax.get("stcg_rate_pct", 20.0)),
        ltcg_rate_pct=float(tax.get("ltcg_rate_pct", 12.5)),
        ltcg_annual_exemption_inr=float(tax.get("ltcg_annual_exemption_inr", 125000.0)),
        ltcg_holding_days=int(tax.get("ltcg_holding_days", 365)),
    )


def calculate_india_charges(
    notional_inr: float,
    is_buy: bool,
    product: str = "CNC",
    exchange: str = "NSE",
    cfg: Optional[CostConfig] = None,
) -> ChargeBreakdown:
    """Compute itemized India equity charges for CNC or MIS on NSE or BSE."""
    c = cfg or CostConfig()
    prod = product.upper()
    exch = exchange.upper()

    if prod == "CNC":
        brokerage = notional_inr * (c.cnc_delivery_brokerage_pct / 100.0)
        stt_pct = c.stt_cnc_buy_pct if is_buy else c.stt_cnc_sell_pct
        stamp_pct = c.stamp_cnc_buy_pct if is_buy else 0.0
        dp_charges = c.dp_charge_cnc_sell_inr if not is_buy else 0.0
    else:
        brokerage = min(c.mis_intraday_cap_inr, notional_inr * (c.mis_intraday_brokerage_pct / 100.0))
        stt_pct = c.stt_mis_buy_pct if is_buy else c.stt_mis_sell_pct
        stamp_pct = c.stamp_mis_buy_pct if is_buy else 0.0
        dp_charges = 0.0

    stt = notional_inr * (stt_pct / 100.0)
    exch_pct = c.bse_txn_pct if exch == "BSE" else c.nse_txn_pct
    exchange_txn = notional_inr * (exch_pct / 100.0)
    sebi_charges = notional_inr * (c.sebi_turnover_pct / 100.0)
    stamp_duty = notional_inr * (stamp_pct / 100.0)
    gst = (brokerage + exchange_txn + sebi_charges) * (c.gst_rate_pct / 100.0)
    slippage = notional_inr * (c.slippage_bps / 10000.0)

    total = brokerage + stt + exchange_txn + sebi_charges + stamp_duty + gst + dp_charges + slippage
    return ChargeBreakdown(
        brokerage=round(brokerage, 2),
        stt=round(stt, 2),
        exchange_txn=round(exchange_txn, 2),
        sebi_charges=round(sebi_charges, 2),
        stamp_duty=round(stamp_duty, 2),
        gst=round(gst, 2),
        dp_charges=round(dp_charges, 2),
        slippage=round(slippage, 2),
        total_charges=round(total, 2),
        cost_model_version=c.version,
    )


def calculate_trade_cost(
    notional_inr: float,
    is_buy: bool,
    cfg: Optional[CostConfig] = None,
    product: str = "CNC",
    exchange: str = "NSE",
) -> float:
    """Backward-compatible scalar cost helper."""
    return calculate_india_charges(notional_inr, is_buy, product, exchange, cfg).total_charges


def estimate_tax_informational(
    realized_gain_inr: float,
    holding_days: int,
    product: str = "CNC",
    cfg: Optional[CostConfig] = None,
) -> Dict[str, Any]:
    """Informational-only India equity tax estimate (not tax advice)."""
    c = cfg or CostConfig()
    if realized_gain_inr <= 0:
        return {"category": "LOSS", "estimated_tax_inr": 0.0, "disclaimer": "Informational only"}
    if product.upper() == "MIS":
        return {
            "category": "SPECULATIVE_BUSINESS_INCOME",
            "estimated_tax_inr": None,
            "note": "Taxed at applicable income slab rate",
            "disclaimer": "Informational only",
        }
    if holding_days >= c.ltcg_holding_days:
        taxable = max(0.0, realized_gain_inr - c.ltcg_annual_exemption_inr)
        return {
            "category": "LTCG",
            "rate_pct": c.ltcg_rate_pct,
            "estimated_tax_inr": round(taxable * (c.ltcg_rate_pct / 100.0), 2),
            "disclaimer": "Informational only",
        }
    return {
        "category": "STCG",
        "rate_pct": c.stcg_rate_pct,
        "estimated_tax_inr": round(realized_gain_inr * (c.stcg_rate_pct / 100.0), 2),
        "disclaimer": "Informational only",
    }


def calculate_segment_charges(
    notional_inr: float,
    is_buy: bool,
    segment: str = "EQUITY_CASH",
    product: str = "CNC",
    exchange: str = "NSE",
    is_option: bool = False,
    is_exercised: bool = False,
    cfg: Optional[CostConfig] = None,
) -> ChargeBreakdown:
    """Per-segment India cost model: Equity, ETF, F&O (futures/options/exercise STT), Commodity (CTT), Currency, Debt."""
    c = cfg or CostConfig()
    seg = segment.upper()
    if seg in ("EQUITY_CASH", "ETF", "DEBT"):
        cb = calculate_india_charges(notional_inr, is_buy=is_buy, product=product, exchange=exchange, cfg=c)
        if seg == "DEBT":
            return ChargeBreakdown(
                brokerage=0.0, stt=0.0, exchange_txn=0.0, sebi_charges=0.0,
                stamp_duty=0.0, gst=0.0, dp_charges=0.0, slippage=0.0,
                total_charges=0.0, cost_model_version=c.version,
            )
        return cb

    brokerage = min(20.0, notional_inr * 0.0003)
    if seg == "EQUITY_FNO":
        if is_option:
            stt_pct = 0.125 if is_exercised else (0.0 if is_buy else 0.10)
            exch_pct = 0.03503
        else:
            stt_pct = 0.0 if is_buy else 0.02
            exch_pct = 0.00173
        stamp_pct = 0.003 if is_buy else 0.0
    elif seg == "COMMODITY":
        # MCX non-agri CTT 0.01% on sell, MCX exchange txn ~0.0021%
        stt_pct = 0.0 if is_buy else 0.01
        exch_pct = 0.0021
        stamp_pct = 0.002 if is_buy else 0.0
    elif seg == "CURRENCY":
        # NSE CDS / BSE BCD: 0% STT/CTT, exchange txn ~0.00035%
        stt_pct = 0.0
        exch_pct = 0.00035
        stamp_pct = 0.0001 if is_buy else 0.0
    else:
        return calculate_india_charges(notional_inr, is_buy=is_buy, product=product, exchange=exchange, cfg=c)

    stt = notional_inr * (stt_pct / 100.0)
    exchange_txn = notional_inr * (exch_pct / 100.0)
    sebi_charges = notional_inr * (c.sebi_turnover_pct / 100.0)
    stamp_duty = notional_inr * (stamp_pct / 100.0)
    gst = (brokerage + exchange_txn + sebi_charges) * (c.gst_rate_pct / 100.0)
    slippage = notional_inr * (c.slippage_bps / 10000.0)
    total = brokerage + stt + exchange_txn + sebi_charges + stamp_duty + gst + slippage
    return ChargeBreakdown(
        brokerage=round(brokerage, 2),
        stt=round(stt, 2),
        exchange_txn=round(exchange_txn, 2),
        sebi_charges=round(sebi_charges, 2),
        stamp_duty=round(stamp_duty, 2),
        gst=round(gst, 2),
        dp_charges=0.0,
        slippage=round(slippage, 2),
        total_charges=round(total, 2),
        cost_model_version=c.version,
    )


def estimate_segment_tax_informational(
    realized_gain_inr: float,
    segment: str,
    holding_days: int = 1,
    product: str = "MIS",
    cfg: Optional[CostConfig] = None,
) -> Dict[str, Any]:
    """Informational-only India tax classification per segment (versioned)."""
    seg = segment.upper()
    if seg in ("EQUITY_FNO", "COMMODITY", "CURRENCY"):
        return {
            "segment": seg,
            "category": "NON_SPECULATIVE_BUSINESS_INCOME",
            "note": "F&O, Commodity, and Currency derivatives are treated as non-speculative business income (slab rate). Informational only.",
        }
    res = estimate_tax_informational(realized_gain_inr, holding_days=holding_days, product=product, cfg=cfg)
    res["segment"] = seg
    return res
