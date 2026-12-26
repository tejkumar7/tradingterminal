"""Secondary data adapter using unofficial yfinance (no HTML scraping)."""

from __future__ import annotations

import logging
import random
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from core.utils import IST, now_ist

logger = logging.getLogger("trading_bot.yahoo")

INDEX_MAP: Dict[str, str] = {
    "NIFTY 50": "^NSEI",
    "NIFTY50": "^NSEI",
    "NIFTY BANK": "^NSEBANK",
    "BANKNIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
    "INDIA VIX": "^INDIAVIX",
    "INDIAVIX": "^INDIAVIX",
}


def to_yahoo_symbol(symbol: str, exchange: str = "NSE") -> str:
    """Map NSE/BSE/Index symbols to Yahoo Finance tickers (.NS, .BO, ^NSEI, etc.)."""
    clean = symbol.strip().upper()
    if clean in INDEX_MAP:
        return INDEX_MAP[clean]
    if clean.endswith((".NS", ".BO")) or clean.startswith("^"):
        return clean
    suffix = ".BO" if exchange.upper() == "BSE" else ".NS"
    return f"{clean}{suffix}"


@dataclass(frozen=True)
class YahooQuote:
    symbol: str
    yahoo_symbol: str
    last_price: float
    prev_close: Optional[float]
    change_pct: float
    exchange_timestamp: datetime
    fetch_timestamp: datetime
    age_seconds: float
    freshness_badge: str  # OK | DELAYED | STALE
    source: str = "YAHOO_FINANCE"


class YahooFinanceAdapter:
    """Polite, cached, rate-limited yfinance wrapper (never scrapes Yahoo HTML)."""

    def __init__(
        self,
        cache_ttl_seconds: int = 30,
        delayed_threshold_seconds: int = 60,
        stale_threshold_seconds: int = 900,
        max_retries: int = 2,
        fetcher: Optional[Callable[[List[str]], Dict[str, Dict[str, Any]]]] = None,
    ) -> None:
        self._cache_ttl = cache_ttl_seconds
        self._delayed_sec = delayed_threshold_seconds
        self._stale_sec = stale_threshold_seconds
        self._max_retries = max_retries
        self._fetcher = fetcher or self._default_yfinance_fetcher
        self._cache: Dict[str, YahooQuote] = {}

    def _classify_freshness(self, age_seconds: float) -> str:
        if age_seconds > self._stale_sec:
            return "STALE"
        if age_seconds > self._delayed_sec:
            return "DELAYED"
        return "OK"

    def _default_yfinance_fetcher(self, yahoo_symbols: List[str]) -> Dict[str, Dict[str, Any]]:
        import yfinance as yf  # type: ignore

        out: Dict[str, Dict[str, Any]] = {}
        tickers = yf.Tickers(" ".join(yahoo_symbols))
        now = now_ist()
        for ysym in yahoo_symbols:
            try:
                t = tickers.tickers.get(ysym)
                if t is None:
                    continue
                hist = t.history(period="2d", interval="1d")
                if hist is None or hist.empty:
                    continue
                last_row = hist.iloc[-1]
                prev_close = float(hist.iloc[-2]["Close"]) if len(hist) >= 2 else None
                ts = hist.index[-1].to_pydatetime()
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=IST)
                else:
                    ts = ts.astimezone(IST)
                out[ysym] = {
                    "last_price": float(last_row["Close"]),
                    "prev_close": prev_close,
                    "exchange_timestamp": ts,
                    "fetch_timestamp": now,
                }
            except Exception as exc:
                logger.warning("Yahoo fetch failed for %s: %s", ysym, exc)
        return out

    def get_quotes(
        self,
        symbols: List[str],
        exchange: str = "NSE",
        now: Optional[datetime] = None,
    ) -> Dict[str, YahooQuote]:
        """Fetch batched quotes politely with caching, jitter, and exponential backoff."""
        ref_now = (now or now_ist()).astimezone(IST)
        results: Dict[str, YahooQuote] = {}
        to_fetch: Dict[str, str] = {}

        for sym in symbols:
            key = sym.upper()
            cached = self._cache.get(key)
            if cached and (ref_now - cached.fetch_timestamp).total_seconds() <= self._cache_ttl:
                results[key] = cached
            else:
                to_fetch[key] = to_yahoo_symbol(key, exchange)

        if not to_fetch:
            return results

        raw_map: Dict[str, Dict[str, Any]] = {}
        delay = 0.5
        for attempt in range(self._max_retries + 1):
            try:
                raw_map = self._fetcher(list(to_fetch.values()))
                break
            except Exception as exc:
                logger.warning("Yahoo batch attempt %d failed: %s", attempt + 1, exc)
                if attempt < self._max_retries:
                    time.sleep(delay + random.uniform(0.05, 0.25))
                    delay *= 2

        for sym, ysym in to_fetch.items():
            raw = raw_map.get(ysym)
            if not raw:
                continue
            exch_ts = raw.get("exchange_timestamp", ref_now)
            if not isinstance(exch_ts, datetime):
                exch_ts = ref_now
            fetch_ts = raw.get("fetch_timestamp", ref_now)
            age = max(0.0, (ref_now - exch_ts).total_seconds())
            last_p = float(raw["last_price"])
            prev_c = float(raw["prev_close"]) if raw.get("prev_close") else None
            chg = round(((last_p - prev_c) / prev_c) * 100.0, 2) if prev_c and prev_c > 0 else 0.0
            quote = YahooQuote(
                symbol=sym,
                yahoo_symbol=ysym,
                last_price=round(last_p, 2),
                prev_close=round(prev_c, 2) if prev_c else None,
                change_pct=chg,
                exchange_timestamp=exch_ts,
                fetch_timestamp=fetch_ts,
                age_seconds=round(age, 1),
                freshness_badge=self._classify_freshness(age),
            )
            self._cache[sym] = quote
            results[sym] = quote

        return results
