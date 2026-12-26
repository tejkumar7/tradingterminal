"""Data-quality, staleness, and Kite-vs-Yahoo price divergence guard."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

from app.config import TradingMode
from market_data.yahoo_adapter import YahooQuote


@dataclass(frozen=True)
class DataHealthAssessment:
    symbol: str
    tradable: bool
    full_auto_allowed: bool
    semi_auto_allowed: bool
    primary_source: str
    divergence_pct: Optional[float]
    reasons: List[str] = field(default_factory=list)
    warning: str = ""


class DataQualityGuard:
    """Blocks untrusted data: stale ticks, missing Kite in FULL-AUTO, or Kite-vs-Yahoo divergence."""

    def __init__(
        self,
        kite_staleness_seconds: int = 15,
        yahoo_staleness_seconds: int = 900,
        max_divergence_pct: float = 1.0,
    ) -> None:
        self._kite_stale_sec = kite_staleness_seconds
        self._yahoo_stale_sec = yahoo_staleness_seconds
        self._max_div_pct = max_divergence_pct

    def assess(
        self,
        symbol: str,
        kite_price: Optional[float],
        kite_age_seconds: Optional[float],
        yahoo_quote: Optional[YahooQuote],
        mode: TradingMode = TradingMode.SEMI_AUTO,
    ) -> DataHealthAssessment:
        reasons: List[str] = []
        warning = ""
        divergence_pct: Optional[float] = None

        kite_healthy = (
            kite_price is not None
            and kite_price > 0
            and kite_age_seconds is not None
            and kite_age_seconds <= self._kite_stale_sec
        )

        if kite_price is not None and kite_age_seconds is not None and kite_age_seconds > self._kite_stale_sec:
            reasons.append(f"Kite tick is STALE ({kite_age_seconds:.1f}s > {self._kite_stale_sec}s)")

        if kite_healthy and yahoo_quote is not None and yahoo_quote.last_price > 0:
            divergence_pct = round(abs(kite_price - yahoo_quote.last_price) / kite_price * 100.0, 3)  # type: ignore[operator]
            if divergence_pct > self._max_div_pct:
                reasons.append(
                    f"Kite (₹{kite_price:.2f}) vs Yahoo (₹{yahoo_quote.last_price:.2f}) "
                    f"diverged by {divergence_pct:.2f}% > {self._max_div_pct:.2f}%"
                )

        if not kite_healthy:
            if yahoo_quote is not None and yahoo_quote.age_seconds <= self._yahoo_stale_sec:
                warning = "Kite live feed unavailable; running on delayed Yahoo Finance data (FULL-AUTO blocked)."
                if mode == TradingMode.FULL_AUTO:
                    reasons.append("FULL-AUTO blocked: Kite primary live feed is unavailable/stale")
            else:
                reasons.append("Both Kite and Yahoo feeds are unavailable or STALE")

        tradable = len(reasons) == 0
        full_auto_allowed = tradable and kite_healthy
        semi_auto_allowed = tradable or (
            not kite_healthy
            and yahoo_quote is not None
            and yahoo_quote.age_seconds <= self._yahoo_stale_sec
            and not any("diverged" in r for r in reasons)
        )

        return DataHealthAssessment(
            symbol=symbol.upper(),
            tradable=tradable,
            full_auto_allowed=full_auto_allowed,
            semi_auto_allowed=semi_auto_allowed,
            primary_source="KITE_WS" if kite_healthy else ("YAHOO_DELAYED" if yahoo_quote else "NONE"),
            divergence_pct=divergence_pct,
            reasons=reasons,
            warning=warning,
        )
