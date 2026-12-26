"""MCX Commodity contract specs, roll-adjusted series, global basis, event calendar, and regime detector."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple

from core.models import Candle
from core.utils import now_ist
from strategies.base import compute_atr, compute_ema


MCX_DST_VERIFICATION_NOTE = (
    "Verify MCX evening-session hours (shift with US DST) and live margins on Zerodha / MCX docs."
)


@dataclass(frozen=True)
class MCXContractSpec:
    underlying: str
    group: str  # PRECIOUS_METALS | ENERGY | BASE_METALS | AGRI
    lot_size: int
    tick_size: float
    session_open: str
    session_close: str
    intraday_exit_buffer_min: int = 15
    daily_limit_pct: float = 4.0
    tender_period_days: int = 5
    is_physical_delivery: bool = True
    is_mini_micro: bool = False
    preferred_for_small_capital: bool = False
    risk_scale: float = 1.0
    default_disabled: bool = False
    global_yahoo_ticker: str = ""
    global_unit_factor: float = 1.0  # converts global USD/unit to MCX quote unit before USDINR


MCX_CONTRACT_SPECS: Dict[str, MCXContractSpec] = {
    "GOLDM": MCXContractSpec(
        underlying="GOLD",
        group="PRECIOUS_METALS",
        lot_size=10,
        tick_size=1.0,
        session_open="09:00",
        session_close="23:30",
        daily_limit_pct=4.0,
        tender_period_days=5,
        is_physical_delivery=True,
        is_mini_micro=True,
        preferred_for_small_capital=True,
        global_yahoo_ticker="GC=F",
        global_unit_factor=10.0 / 31.1035,  # 10g / troy oz
    ),
    "GOLD": MCXContractSpec(
        underlying="GOLD",
        group="PRECIOUS_METALS",
        lot_size=100,
        tick_size=1.0,
        session_open="09:00",
        session_close="23:30",
        daily_limit_pct=4.0,
        tender_period_days=5,
        is_physical_delivery=True,
        is_mini_micro=False,
        global_yahoo_ticker="GC=F",
        global_unit_factor=10.0 / 31.1035,
    ),
    "SILVERM": MCXContractSpec(
        underlying="SILVER",
        group="PRECIOUS_METALS",
        lot_size=5,
        tick_size=1.0,
        session_open="09:00",
        session_close="23:30",
        daily_limit_pct=4.0,
        tender_period_days=5,
        is_physical_delivery=True,
        is_mini_micro=True,
        preferred_for_small_capital=True,
        global_yahoo_ticker="SI=F",
        global_unit_factor=32.1507,  # 1kg in troy oz
    ),
    "SILVER": MCXContractSpec(
        underlying="SILVER",
        group="PRECIOUS_METALS",
        lot_size=30,
        tick_size=1.0,
        session_open="09:00",
        session_close="23:30",
        daily_limit_pct=4.0,
        tender_period_days=5,
        is_physical_delivery=True,
        is_mini_micro=False,
        global_yahoo_ticker="SI=F",
        global_unit_factor=32.1507,
    ),
    "CRUDEOILM": MCXContractSpec(
        underlying="CRUDEOIL",
        group="ENERGY",
        lot_size=10,
        tick_size=1.0,
        session_open="09:00",
        session_close="23:30",
        daily_limit_pct=6.0,
        tender_period_days=1,
        is_physical_delivery=False,
        is_mini_micro=True,
        preferred_for_small_capital=True,
        global_yahoo_ticker="CL=F",
        global_unit_factor=1.0,
    ),
    "CRUDEOIL": MCXContractSpec(
        underlying="CRUDEOIL",
        group="ENERGY",
        lot_size=100,
        tick_size=1.0,
        session_open="09:00",
        session_close="23:30",
        daily_limit_pct=6.0,
        tender_period_days=1,
        is_physical_delivery=False,
        is_mini_micro=False,
        global_yahoo_ticker="CL=F",
        global_unit_factor=1.0,
    ),
    "NATURALGAS": MCXContractSpec(
        underlying="NATURALGAS",
        group="ENERGY",
        lot_size=1250,
        tick_size=0.1,
        session_open="09:00",
        session_close="23:30",
        daily_limit_pct=6.0,
        tender_period_days=1,
        is_physical_delivery=False,
        is_mini_micro=False,
        risk_scale=0.5,
        default_disabled=True,
        global_yahoo_ticker="NG=F",
        global_unit_factor=1.0,
    ),
    "NATGASMINI": MCXContractSpec(
        underlying="NATURALGAS",
        group="ENERGY",
        lot_size=250,
        tick_size=0.1,
        session_open="09:00",
        session_close="23:30",
        daily_limit_pct=6.0,
        tender_period_days=1,
        is_physical_delivery=False,
        is_mini_micro=True,
        preferred_for_small_capital=True,
        risk_scale=0.5,
        default_disabled=True,
        global_yahoo_ticker="NG=F",
        global_unit_factor=1.0,
    ),
    "COPPER": MCXContractSpec(
        underlying="COPPER",
        group="BASE_METALS",
        lot_size=2500,
        tick_size=0.05,
        session_open="09:00",
        session_close="23:30",
        daily_limit_pct=4.0,
        tender_period_days=5,
        is_physical_delivery=True,
        is_mini_micro=False,
        global_yahoo_ticker="HG=F",
        global_unit_factor=2.20462,  # 1kg in lbs
    ),
    "MENTHAOIL": MCXContractSpec(
        underlying="MENTHAOIL",
        group="AGRI",
        lot_size=360,
        tick_size=0.1,
        session_open="09:00",
        session_close="17:00",
        intraday_exit_buffer_min=15,
        daily_limit_pct=4.0,
        tender_period_days=5,
        is_physical_delivery=True,
        is_mini_micro=False,
    ),
}


def get_mcx_contract_spec(symbol: str) -> MCXContractSpec:
    sym = symbol.upper().strip()
    for prefix in sorted(MCX_CONTRACT_SPECS.keys(), key=len, reverse=True):
        if sym.startswith(prefix):
            return MCX_CONTRACT_SPECS[prefix]
    return MCXContractSpec(
        underlying=sym,
        group="PRECIOUS_METALS",
        lot_size=1,
        tick_size=1.0,
        session_open="09:00",
        session_close="23:30",
    )


def select_most_liquid_contract(contracts: List[Dict[str, Any]], min_oi: int = 10) -> Optional[Dict[str, Any]]:
    """Pick the most liquid non-tender contract by volume + open interest; block illiquid far months."""
    eligible = [
        c for c in contracts
        if int(c.get("days_to_expiry", 30)) > int(c.get("tender_period_days", 1))
        and (int(c.get("volume", 0)) + int(c.get("oi", 0))) >= min_oi
    ]
    if not eligible:
        return None
    eligible.sort(key=lambda c: (int(c.get("volume", 0)) + int(c.get("oi", 0))), reverse=True)
    return eligible[0]


def check_limit_locked(
    ltp: float,
    upper_circuit: Optional[float],
    lower_circuit: Optional[float],
    near_limit_buffer_pct: float = 0.5,
) -> Tuple[bool, str]:
    """Detect daily price limit lock or near-limit entry risk where exits cannot be assumed to fill."""
    if ltp <= 0:
        return True, "Invalid LTP <= 0"
    if upper_circuit and upper_circuit > 0:
        dist_up = (upper_circuit - ltp) / upper_circuit * 100.0
        if dist_up <= 0.05:
            return True, f"Contract hit UPPER circuit limit ₹{upper_circuit:.2f} (exits cannot be assumed to fill)"
        if dist_up <= near_limit_buffer_pct:
            return True, f"Contract within {dist_up:.2f}% of upper circuit ₹{upper_circuit:.2f}"
    if lower_circuit and lower_circuit > 0:
        dist_dn = (ltp - lower_circuit) / lower_circuit * 100.0
        if dist_dn <= 0.05:
            return True, f"Contract hit LOWER circuit limit ₹{lower_circuit:.2f} (exits cannot be assumed to fill)"
        if dist_dn <= near_limit_buffer_pct:
            return True, f"Contract within {dist_dn:.2f}% of lower circuit ₹{lower_circuit:.2f}"
    return False, "OK"


def build_roll_adjusted_series(
    front_candles: List[Candle],
    next_candles: List[Candle],
    roll_index: int,
) -> Tuple[List[Candle], str]:
    """Backward Panama-adjusted continuous series at roll_index (point-in-time, no lookahead)."""
    if not front_candles or not next_candles or roll_index <= 0 or roll_index >= len(front_candles):
        return list(front_candles), "NO_ROLL_APPLIED"
    spread = next_candles[roll_index].close - front_candles[roll_index].close
    adjusted: List[Candle] = []
    for i in range(roll_index):
        c = front_candles[i]
        adjusted.append(
            Candle(
                timestamp=c.timestamp,
                open=round(c.open + spread, 2),
                high=round(c.high + spread, 2),
                low=round(c.low + spread, 2),
                close=round(c.close + spread, 2),
                volume=c.volume,
                oi=c.oi,
            )
        )
    adjusted.extend(next_candles[roll_index:])
    return adjusted, f"BACKWARD_PANAMA_ADDITIVE_SPREAD({spread:+.2f})"


def compute_global_mcx_basis(
    symbol: str,
    mcx_price: float,
    global_usd_price: float,
    usdinr_rate: float,
    freshness_badge: str = "DELAYED",
    divergence_warn_pct: float = 5.0,
) -> Dict[str, Any]:
    """Convert global COMEX/WTI price to INR and compare against primary MCX Kite price (context only)."""
    spec = get_mcx_contract_spec(symbol)
    global_inr = round(global_usd_price * usdinr_rate * spec.global_unit_factor, 2)
    basis_inr = round(mcx_price - global_inr, 2)
    basis_pct = round((basis_inr / max(1.0, global_inr)) * 100.0, 2)
    warning = abs(basis_pct) > divergence_warn_pct
    return {
        "symbol": symbol,
        "global_ticker": spec.global_yahoo_ticker,
        "mcx_price_inr": round(mcx_price, 2),
        "global_usd": round(global_usd_price, 2),
        "usdinr": round(usdinr_rate, 2),
        "global_inr_equiv": global_inr,
        "basis_inr": basis_inr,
        "basis_pct": basis_pct,
        "secondary_feed_label": freshness_badge,
        "basis_warning": warning,
        "warning_text": f"MCX vs global basis divergence {basis_pct:+.2f}% (> {divergence_warn_pct:.1f}%)" if warning else "",
    }


@dataclass
class CommodityEvent:
    event_id: str
    title: str
    category: str  # EIA_PETROLEUM | EIA_GAS | OPEC | US_MACRO | RBI | MCX_EXPIRY
    scheduled_ist: datetime
    impact: str = "HIGH"  # HIGH | MEDIUM


class CommodityEventCalendar:
    """Configurable MCX & global macro event calendar with stale-data conservative fallback."""

    def __init__(self, events: Optional[List[CommodityEvent]] = None, stale_after_hours: int = 48) -> None:
        self._events = events if events is not None else self._default_events()
        self._last_updated = now_ist()
        self._stale_after_hours = stale_after_hours

    def _default_events(self) -> List[CommodityEvent]:
        now = now_ist()
        return [
            CommodityEvent("eia-oil", "EIA Weekly Petroleum Status", "EIA_PETROLEUM", now + timedelta(hours=18), "HIGH"),
            CommodityEvent("eia-gas", "EIA Natural Gas Storage", "EIA_GAS", now + timedelta(hours=42), "HIGH"),
            CommodityEvent("fomc", "US FOMC / Macro Release", "US_MACRO", now + timedelta(days=5), "HIGH"),
        ]

    def set_events(self, events: List[CommodityEvent], updated_at: Optional[datetime] = None) -> None:
        self._events = events
        self._last_updated = updated_at or now_ist()

    def is_stale(self, now: Optional[datetime] = None) -> bool:
        dt = now or now_ist()
        return (dt - self._last_updated) > timedelta(hours=self._stale_after_hours)

    def check_event_window(
        self,
        now: Optional[datetime] = None,
        pre_pause_min: int = 30,
        post_settle_min: int = 15,
    ) -> Dict[str, Any]:
        dt = now or now_ist()
        stale = self.is_stale(dt)
        if not self._events or stale:
            return {
                "entries_paused": True,
                "action": "PAUSE_NEW_ENTRIES",
                "reason": "Event calendar missing or stale — conservative fallback active",
                "stale_warning": True,
                "next_event": None,
                "countdown_minutes": None,
            }
        upcoming = sorted(self._events, key=lambda e: abs((e.scheduled_ist - dt).total_seconds()))
        nearest = upcoming[0]
        diff_min = (nearest.scheduled_ist - dt).total_seconds() / 60.0
        in_pre = 0 <= diff_min <= pre_pause_min
        in_post = -post_settle_min <= diff_min < 0
        paused = (in_pre or in_post) and nearest.impact == "HIGH"
        future = [e for e in self._events if e.scheduled_ist >= dt]
        next_ev = min(future, key=lambda e: e.scheduled_ist) if future else nearest
        countdown = max(0, int((next_ev.scheduled_ist - dt).total_seconds() // 60))
        return {
            "entries_paused": paused,
            "action": "PAUSE_NEW_ENTRIES" if paused else "NORMAL",
            "reason": f"Paused for {nearest.title} ({diff_min:+.0f}m)" if paused else "Clear",
            "stale_warning": False,
            "next_event": {
                "title": next_ev.title,
                "category": next_ev.category,
                "scheduled_ist": next_ev.scheduled_ist.isoformat(),
                "impact": next_ev.impact,
            },
            "countdown_minutes": countdown,
        }


def detect_commodity_regime(candles: List[Candle]) -> Tuple[str, Dict[str, Any]]:
    """Classify contract regime into TREND | RANGE | HIGH_VOLATILITY using ATR%, realized vol & trend."""
    if len(candles) < 25:
        return "RANGE", {"atr_pct": 0.0, "realized_vol_pct": 0.0, "adx_proxy": 0.0, "size_multiplier": 1.0}
    closes = [c.close for c in candles]
    atr = compute_atr(candles, 14) or 0.0
    cur = max(1e-6, closes[-1])
    atr_pct = (atr / cur) * 100.0
    rets = [(closes[i] - closes[i - 1]) / max(1e-6, closes[i - 1]) for i in range(max(1, len(closes) - 20), len(closes))]
    mean_r = sum(rets) / max(1, len(rets))
    var_r = sum((r - mean_r) ** 2 for r in rets) / max(1, len(rets))
    realized_vol_pct = (var_r ** 0.5) * 100.0
    ema10 = compute_ema(closes, 10) or cur
    ema20 = compute_ema(closes, 20) or cur
    adx_proxy = abs(ema10 - ema20) / max(1e-6, atr) * 15.0 if atr > 0 else 0.0

    if atr_pct >= 3.0 or realized_vol_pct >= 2.5:
        regime = "HIGH_VOLATILITY"
        mult = 0.5
    elif adx_proxy >= 20.0:
        regime = "TREND"
        mult = 1.0
    else:
        regime = "RANGE"
        mult = 1.0
    return regime, {
        "atr_pct": round(atr_pct, 2),
        "realized_vol_pct": round(realized_vol_pct, 2),
        "adx_proxy": round(adx_proxy, 2),
        "size_multiplier": mult,
    }
