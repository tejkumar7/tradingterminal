"""Multi-segment Indian market abstraction, account-capability detection, locks, and segment clocks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, time as dt_time
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple

from core.utils import now_ist


class MarketSegment(str, Enum):
    EQUITY_CASH = "EQUITY_CASH"
    ETF = "ETF"
    EQUITY_FNO = "EQUITY_FNO"
    COMMODITY = "COMMODITY"
    CURRENCY = "CURRENCY"
    DEBT = "DEBT"


SEGMENT_RISK_WARNING = (
    "Derivatives and commodities are leveraged. Most retail F&O traders lose money. "
    "Automation does not create an edge. Verify segment rules with Zerodha / NSE / MCX / RBI."
)
SEGMENT_UNLOCK_PHRASE = "I UNDERSTAND DERIVATIVES AND COMMODITIES ARE LEVERAGED"


@dataclass(frozen=True)
class SegmentSpec:
    segment: MarketSegment
    exchanges: Tuple[str, ...]
    products: Tuple[str, ...]
    session_open: str  # HH:MM IST
    session_close: str  # HH:MM IST
    mis_squareoff: str  # HH:MM IST
    default_cap_pct: float
    locked_by_default: bool
    kite_api_tradable: bool
    tradeability_note: str
    cost_model: str
    tax_note: str


SEGMENT_SPECS: Dict[MarketSegment, SegmentSpec] = {
    MarketSegment.EQUITY_CASH: SegmentSpec(
        segment=MarketSegment.EQUITY_CASH,
        exchanges=("NSE", "BSE"),
        products=("CNC", "MIS"),
        session_open="09:15",
        session_close="15:30",
        mis_squareoff="15:10",
        default_cap_pct=100.0,
        locked_by_default=False,
        kite_api_tradable=True,
        tradeability_note="NSE/BSE cash equity orders supported via Kite Connect.",
        cost_model="equity_cash (STT 0.1% CNC / 0.025% MIS sell, exchange, SEBI, stamp, GST, DP)",
        tax_note="Informational: Delivery STCG 20% (<12m) / LTCG 12.5% (>₹1.25L); Intraday speculative business income.",
    ),
    MarketSegment.ETF: SegmentSpec(
        segment=MarketSegment.ETF,
        exchanges=("NSE", "BSE"),
        products=("CNC", "MIS"),
        session_open="09:15",
        session_close="15:30",
        mis_squareoff="15:10",
        default_cap_pct=100.0,
        locked_by_default=False,
        kite_api_tradable=True,
        tradeability_note="Exchange-traded ETFs (Equity, Gold, Liquid, Gilt) supported via Kite Connect.",
        cost_model="etf (STT 0.001% equity ETF sell / 0% debt-gold ETF, exchange, SEBI, stamp, GST)",
        tax_note="Informational: Equity ETF STCG/LTCG; Debt/Gold ETF taxed per slab or applicable Finance Act rules.",
    ),
    MarketSegment.EQUITY_FNO: SegmentSpec(
        segment=MarketSegment.EQUITY_FNO,
        exchanges=("NFO", "BFO"),
        products=("MIS", "NRML"),
        session_open="09:15",
        session_close="15:30",
        mis_squareoff="15:10",
        default_cap_pct=20.0,
        locked_by_default=True,
        kite_api_tradable=True,
        tradeability_note="NFO/BFO futures & defined-risk option spreads supported via Kite Connect (verify account F&O activation).",
        cost_model="equity_fno (Futures STT 0.02% sell; Options STT 0.1% sell / 0.125% exercise, SEBI, stamp, GST)",
        tax_note="Informational: F&O treated as non-speculative business income.",
    ),
    MarketSegment.COMMODITY: SegmentSpec(
        segment=MarketSegment.COMMODITY,
        exchanges=("MCX",),
        products=("MIS", "NRML"),
        session_open="09:00",
        session_close="23:30",
        mis_squareoff="23:10",
        default_cap_pct=10.0,
        locked_by_default=True,
        kite_api_tradable=True,
        tradeability_note="MCX commodity futures/options supported via Kite Connect (mini/micro preferred; verify session close by season).",
        cost_model="commodity (CTT 0.01% non-agri futures sell, MCX exchange txn, SEBI, stamp, GST)",
        tax_note="Informational: Commodity derivatives treated as non-speculative business income.",
    ),
    MarketSegment.CURRENCY: SegmentSpec(
        segment=MarketSegment.CURRENCY,
        exchanges=("CDS", "BCD"),
        products=("MIS", "NRML"),
        session_open="09:00",
        session_close="17:00",
        mis_squareoff="16:45",
        default_cap_pct=5.0,
        locked_by_default=True,
        kite_api_tradable=True,
        tradeability_note="CDS/BCD INR pairs only; verify RBI underlying-exposure rules before trading.",
        cost_model="currency (0% CTT/STT, exchange txn, SEBI, stamp, GST)",
        tax_note="Informational: Currency derivatives treated as non-speculative business income.",
    ),
    MarketSegment.DEBT: SegmentSpec(
        segment=MarketSegment.DEBT,
        exchanges=("NSE", "BSE"),
        products=("CNC",),
        session_open="09:15",
        session_close="15:30",
        mis_squareoff="15:10",
        default_cap_pct=100.0,
        locked_by_default=True,
        kite_api_tradable=False,
        tradeability_note="Direct G-Secs/T-Bills/SDLs/NCDs are analyzer-only in Kite Connect; place via Zerodha Coin/bond platform (Liquid/Gilt ETFs trade via ETF segment).",
        cost_model="debt (0% STT; exchange/stamp if listed ETF)",
        tax_note="Informational: Debt interest & capital gains taxed per applicable slab / holding rules.",
    ),
}


def get_segment_clock_status(segment: MarketSegment, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Return live market status for a segment using its IST exchange hours."""
    spec = SEGMENT_SPECS[segment]
    dt = now or now_ist()
    if dt.weekday() >= 5:
        return {
            "segment": segment.value,
            "is_open": False,
            "label": "CLOSED",
            "hours_ist": f"{spec.session_open}-{spec.session_close} IST",
            "mis_squareoff_ist": spec.mis_squareoff,
        }
    oh, om = map(int, spec.session_open.split(":"))
    ch, cm = map(int, spec.session_close.split(":"))
    cur_t = dt.time()
    is_open = dt_time(oh, om) <= cur_t <= dt_time(ch, cm)
    return {
        "segment": segment.value,
        "is_open": is_open,
        "label": "OPEN" if is_open else "CLOSED",
        "hours_ist": f"{spec.session_open}-{spec.session_close} IST",
        "mis_squareoff_ist": spec.mis_squareoff,
    }


def underlying_correlation_group(symbol: str) -> str:
    """Map cross-segment instruments (e.g. GOLDBEES + MCX GOLDM + SGB) to one underlying exposure group."""
    s = symbol.upper().strip()
    if any(k in s for k in ("GOLD", "SGB")):
        return "GOLD"
    if "SILVER" in s:
        return "SILVER"
    if "CRUDE" in s:
        return "CRUDE"
    if "NATGAS" in s:
        return "NATGAS"
    if "COPPER" in s:
        return "COPPER"
    if "BANKNIFTY" in s or "BANKBEES" in s or "NIFTY BANK" in s:
        return "BANKNIFTY"
    if "NIFTY" in s:
        return "NIFTY"
    if "USDINR" in s or "EURINR" in s or "GBPINR" in s or "JPYINR" in s:
        return s[:6]
    return s


@dataclass
class SegmentState:
    segment: MarketSegment
    account_enabled: bool = True
    locked: bool = True
    scan_enabled: bool = False
    auto_trading_enabled: bool = False
    gate_passed: bool = False
    capital_cap_inr: float = 0.0
    margin_used_inr: float = 0.0
    today_pnl_inr: float = 0.0
    fix_hint: str = ""


class SegmentManager:
    """Governs per-segment locks, Zerodha account capabilities, capital caps, and auto-trading toggles."""

    def __init__(self, total_capital: float = 500.0) -> None:
        self._total_capital = total_capital
        self._states: Dict[MarketSegment, SegmentState] = {}
        for seg, spec in SEGMENT_SPECS.items():
            unlocked_init = not spec.locked_by_default
            self._states[seg] = SegmentState(
                segment=seg,
                account_enabled=True,
                locked=spec.locked_by_default,
                scan_enabled=unlocked_init,
                auto_trading_enabled=False,
                gate_passed=unlocked_init,
                capital_cap_inr=round(total_capital * (spec.default_cap_pct / 100.0), 2) if unlocked_init else 0.0,
            )

    def sync_account_capabilities(self, profile: Dict[str, Any], margins: Dict[str, Any]) -> None:
        """Detect which segments/exchanges are actually activated on the Zerodha account."""
        exchanges = {str(e).upper() for e in (profile.get("exchanges") or [])}
        if not exchanges:
            return
        for seg, spec in SEGMENT_SPECS.items():
            st = self._states[seg]
            if seg == MarketSegment.DEBT:
                st.account_enabled = True
                st.fix_hint = spec.tradeability_note
                continue
            has_ex = any(ex in exchanges for ex in spec.exchanges)
            if seg == MarketSegment.COMMODITY:
                comm_m = margins.get("commodity") if isinstance(margins, dict) else None
                has_ex = has_ex and (comm_m is not None)
            st.account_enabled = has_ex
            if not has_ex:
                st.locked = True
                st.scan_enabled = False
                st.auto_trading_enabled = False
                st.capital_cap_inr = 0.0
                st.fix_hint = f"Not enabled on account ({', '.join(spec.exchanges)} missing in Kite profile). Activate in Zerodha Console."
            else:
                st.fix_hint = ""

    def get_state(self, segment: MarketSegment) -> SegmentState:
        return self._states[segment]

    def unlock_segment(
        self,
        segment: MarketSegment,
        capital_cap_inr: float,
        confirmation_phrase: str,
        gate_passed: bool = False,
    ) -> Dict[str, Any]:
        st = self._states[segment]
        spec = SEGMENT_SPECS[segment]
        if not st.account_enabled:
            raise PermissionError(f"{segment.value} is not enabled on your Zerodha account. {st.fix_hint}")
        if not gate_passed and not st.gate_passed:
            raise PermissionError(f"{segment.value} backtest gate has not passed yet.")
        if capital_cap_inr <= 0:
            raise ValueError("Segment capital cap must be > ₹0.")
        if confirmation_phrase.strip().upper() != SEGMENT_UNLOCK_PHRASE:
            raise PermissionError(f"Type exact confirmation phrase: '{SEGMENT_UNLOCK_PHRASE}'")
        st.locked = False
        st.gate_passed = True
        st.capital_cap_inr = round(min(capital_cap_inr, self._total_capital * (spec.default_cap_pct / 100.0) if spec.locked_by_default else capital_cap_inr), 2)
        if st.capital_cap_inr <= 0:
            st.capital_cap_inr = round(capital_cap_inr, 2)
        st.scan_enabled = True
        return self.segment_summary(segment)

    def lock_segment(self, segment: MarketSegment) -> Dict[str, Any]:
        st = self._states[segment]
        st.locked = True
        st.scan_enabled = False
        st.auto_trading_enabled = False
        st.capital_cap_inr = 0.0
        return self.segment_summary(segment)

    def set_scan(self, segment: MarketSegment, enabled: bool) -> Dict[str, Any]:
        st = self._states[segment]
        if enabled and not st.account_enabled:
            raise PermissionError(f"Segment {segment.value} is not enabled on your Zerodha account. {st.fix_hint}")
        st.scan_enabled = bool(enabled)
        if not st.scan_enabled:
            st.auto_trading_enabled = False
        return self.segment_summary(segment)

    def set_auto_trading(self, segment: MarketSegment, enabled: bool) -> Dict[str, Any]:
        st = self._states[segment]
        spec = SEGMENT_SPECS[segment]
        if enabled:
            if not spec.kite_api_tradable:
                raise PermissionError(f"{segment.value} is analyzer-only (not auto-tradable via Kite Connect).")
            if st.locked or not st.account_enabled or not st.scan_enabled:
                raise PermissionError(f"Segment {segment.value} must be unlocked, account-enabled, and scanning before enabling auto-trading.")
        st.auto_trading_enabled = bool(enabled)
        return self.segment_summary(segment)

    def segment_summary(self, segment: MarketSegment) -> Dict[str, Any]:
        st = self._states[segment]
        spec = SEGMENT_SPECS[segment]
        clk = get_segment_clock_status(segment)
        if not st.account_enabled:
            status_str = "Not enabled on account"
        elif st.auto_trading_enabled:
            status_str = "AUTO"
        elif st.locked and st.scan_enabled:
            status_str = "SCAN_ONLY"
        elif st.locked:
            status_str = "LOCKED"
        elif st.scan_enabled:
            status_str = "SCANNING"
        else:
            status_str = "PAUSED"
        return {
            **asdict(st),
            "segment": segment.value,
            "status": status_str,
            "exchanges": list(spec.exchanges),
            "products": list(spec.products),
            "kite_api_tradable": spec.kite_api_tradable,
            "tradeability_note": spec.tradeability_note,
            "cost_model": spec.cost_model,
            "tax_note": spec.tax_note,
            "clock": clk,
        }

    def all_summaries(self) -> Dict[str, Any]:
        return {
            "warning": SEGMENT_RISK_WARNING,
            "required_phrase": SEGMENT_UNLOCK_PHRASE,
            "segments": [self.segment_summary(s) for s in MarketSegment],
        }
