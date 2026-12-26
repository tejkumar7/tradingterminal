"""KiteService abstraction, rate-limited live client, and mock client for tests."""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Optional, TypeVar

from core.exceptions import KiteAuthError, KiteRateLimitError, KiteServiceError
from core.models import Candle, OrderRequest

T = TypeVar("T")
logger = logging.getLogger("trading_bot.kite")


class RateLimiter:
    """Thread-safe sliding-window rate limiter complying with Kite Connect v3 limits."""

    def __init__(self, max_calls: int = 10, period_seconds: float = 1.0) -> None:
        self._max_calls = max_calls
        self._period = period_seconds
        self._timestamps: Deque[float] = deque()
        self._lock = threading.Lock()

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            while self._timestamps and now - self._timestamps[0] >= self._period:
                self._timestamps.popleft()
            if len(self._timestamps) >= self._max_calls:
                sleep_for = self._period - (now - self._timestamps[0])
                if sleep_for > 0:
                    time.sleep(sleep_for)
            self._timestamps.append(time.monotonic())


class KiteService(ABC):
    """Abstract interface for Zerodha Kite Connect operations."""

    @abstractmethod
    def get_login_url(self) -> str: ...

    @abstractmethod
    def generate_session(self, request_token: str) -> Dict[str, Any]: ...

    @abstractmethod
    def set_access_token(self, access_token: str) -> None: ...

    @abstractmethod
    def get_profile(self) -> Dict[str, Any]: ...

    @abstractmethod
    def get_quote(self, instruments: List[str]) -> Dict[str, Any]: ...

    def get_instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]:
        return []

    @abstractmethod
    def get_historical_data(
        self,
        instrument_token: int,
        from_date: str,
        to_date: str,
        interval: str,
    ) -> List[Candle]: ...

    @abstractmethod
    def get_margins(self) -> Dict[str, Any]: ...

    @abstractmethod
    def get_positions(self) -> Dict[str, Any]: ...

    @abstractmethod
    def get_holdings(self) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def get_orders(self) -> List[Dict[str, Any]]: ...

    @abstractmethod
    def get_trades(self) -> List[Dict[str, Any]]: ...

    def get_order_margins(self, orders: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Optional pre-trade SPAN + exposure margin check."""
        return {"total_margin": 0.0, "orders": []}

    @abstractmethod
    def place_order(self, order: OrderRequest) -> str: ...

    @abstractmethod
    def modify_order(self, order_id: str, variety: str, **params: Any) -> str: ...

    @abstractmethod
    def cancel_order(self, order_id: str, variety: str = "regular") -> str: ...


class LiveKiteService(KiteService):
    """Production Kite Connect wrapper with rate limiting and safe read retries."""

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        access_token: str = "",
        max_retries: int = 3,
    ) -> None:
        try:
            from kiteconnect import KiteConnect  # type: ignore
            import socket
            import urllib3.util.connection as urllib3_cn  # type: ignore

            # Ensure Kite API requests use the whitelisted IPv4 interface rather than IPv6
            urllib3_cn.allowed_gai_family = lambda: socket.AF_INET
        except ImportError as exc:
            raise KiteServiceError("kiteconnect package is not installed") from exc

        self._api_key = api_key
        self._api_secret = api_secret
        self._kite = KiteConnect(api_key=api_key)
        if access_token:
            self._kite.set_access_token(access_token)
        # Kite Connect v3 documented rate limits:
        # Quote: 1 req/sec | Historical: 3 req/sec | General reads: 10 req/sec | Orders: 10 req/sec
        self._quote_limiter = RateLimiter(max_calls=1, period_seconds=1.05)
        self._historical_limiter = RateLimiter(max_calls=3, period_seconds=1.05)
        self._read_limiter = RateLimiter(max_calls=8, period_seconds=1.0)
        self._order_limiter = RateLimiter(max_calls=5, period_seconds=1.0)
        self._max_retries = max_retries
        self._ttl_cache: Dict[str, tuple[float, Any]] = {}
        self._cache_lock = threading.Lock()

    def _retry_idempotent(
        self,
        fn: Callable[[], T],
        limiter: Optional[RateLimiter] = None,
    ) -> T:
        """Retry ONLY safe, idempotent read operations with exponential backoff."""
        delay = 0.6
        last_exc: Optional[Exception] = None
        lim = limiter or self._read_limiter
        for attempt in range(self._max_retries):
            try:
                lim.acquire()
                return fn()
            except Exception as exc:
                msg = str(exc).lower()
                if "token" in msg or "session" in msg or "api_key" in msg or "403" in msg:
                    raise KiteAuthError(f"Kite session expired or invalid: {exc}") from exc
                if "429" in msg or "too many" in msg:
                    last_exc = KiteRateLimitError(str(exc))
                    delay = max(delay, 1.1)
                else:
                    last_exc = exc
                logger.warning("Kite read attempt %s failed: %s", attempt + 1, exc)
                time.sleep(delay)
                delay *= 2
        raise KiteServiceError(f"Kite read failed after {self._max_retries} attempts: {last_exc}")

    def _cached_read(self, key: str, ttl_sec: float, fn: Callable[[], T]) -> T:
        now_ts = time.monotonic()
        with self._cache_lock:
            entry = self._ttl_cache.get(key)
            if entry and (now_ts - entry[0]) < ttl_sec:
                return entry[1]
        val = self._retry_idempotent(fn, limiter=self._read_limiter)
        with self._cache_lock:
            self._ttl_cache[key] = (time.monotonic(), val)
        return val

    def get_login_url(self) -> str:
        return str(self._kite.login_url())

    def generate_session(self, request_token: str) -> Dict[str, Any]:
        data = self._kite.generate_session(request_token, api_secret=self._api_secret)
        token = data.get("access_token", "")
        if token:
            self._kite.set_access_token(token)
        return dict(data)

    def set_access_token(self, access_token: str) -> None:
        self._kite.set_access_token(access_token)
        with self._cache_lock:
            self._ttl_cache.clear()

    def get_profile(self) -> Dict[str, Any]:
        return self._cached_read("profile", 15.0, lambda: dict(self._kite.profile()))

    def get_quote(self, instruments: List[str]) -> Dict[str, Any]:
        return self._retry_idempotent(lambda: dict(self._kite.quote(instruments)), limiter=self._quote_limiter)

    def get_instruments(self, exchange: Optional[str] = None) -> List[Dict[str, Any]]:
        cache_key = f"instruments:{exchange or 'ALL'}"
        return self._cached_read(
            cache_key,
            3600.0,
            lambda: list(self._kite.instruments(exchange)) if exchange else list(self._kite.instruments()),
        )

    def get_historical_data(
        self,
        instrument_token: int,
        from_date: str,
        to_date: str,
        interval: str,
    ) -> List[Candle]:
        raw = self._retry_idempotent(
            lambda: self._kite.historical_data(instrument_token, from_date, to_date, interval),
            limiter=self._historical_limiter,
        )
        return [
            Candle(
                timestamp=item["date"],
                open=float(item["open"]),
                high=float(item["high"]),
                low=float(item["low"]),
                close=float(item["close"]),
                volume=int(item["volume"]),
                oi=int(item["oi"]) if item.get("oi") is not None else None,
            )
            for item in raw
        ]

    def get_margins(self) -> Dict[str, Any]:
        return self._cached_read("margins", 3.0, lambda: dict(self._kite.margins()))

    def get_positions(self) -> Dict[str, Any]:
        return self._cached_read("positions", 3.0, lambda: dict(self._kite.positions()))

    def get_holdings(self) -> List[Dict[str, Any]]:
        return self._cached_read("holdings", 5.0, lambda: list(self._kite.holdings()))

    def get_orders(self) -> List[Dict[str, Any]]:
        return self._cached_read("orders", 2.0, lambda: list(self._kite.orders()))

    def get_trades(self) -> List[Dict[str, Any]]:
        return self._cached_read("trades", 2.0, lambda: list(self._kite.trades()))

    def get_order_margins(self, orders: List[Dict[str, Any]]) -> Dict[str, Any]:
        try:
            res = self._retry_idempotent(lambda: self._kite.order_margins(orders))
            total = sum(float(r.get("total", 0.0) or 0.0) for r in (res or []))
            return {"total_margin": round(total, 2), "orders": res or []}
        except Exception as exc:
            return {"total_margin": 0.0, "orders": [], "error": str(exc)}

    def place_order(self, order: OrderRequest) -> str:
        """Place order WITHOUT automatic retry to prevent duplicate orders."""
        self._order_limiter.acquire()
        try:
            order_id = self._kite.place_order(
                variety=order.variety.value,
                exchange=order.exchange,
                tradingsymbol=order.symbol,
                transaction_type=order.side.value,
                quantity=order.quantity,
                product=order.product.value,
                order_type=order.order_type.value,
                price=order.price,
                trigger_price=order.trigger_price,
                tag=order.idempotency_key[:20],
            )
            return str(order_id)
        except Exception as exc:
            msg = str(exc).lower()
            if "token" in msg or "session" in msg:
                raise KiteAuthError(str(exc)) from exc
            raise KiteServiceError(f"Order placement failed: {exc}") from exc

    def modify_order(self, order_id: str, variety: str, **params: Any) -> str:
        self._order_limiter.acquire()
        return str(self._kite.modify_order(variety=variety, order_id=order_id, **params))

    def cancel_order(self, order_id: str, variety: str = "regular") -> str:
        self._order_limiter.acquire()
        return str(self._kite.cancel_order(variety=variety, order_id=order_id))


class MockKiteService(KiteService):
    """Deterministic in-memory mock KiteService for paper mode & pytest."""

    def __init__(self, initial_cash: float = 500000.0) -> None:
        self._access_token = "mock_token"
        self._cash = initial_cash
        self._orders: Dict[str, Dict[str, Any]] = {}
        self._quotes: Dict[str, Dict[str, Any]] = {}
        self._candles: Dict[int, List[Candle]] = {}
        self._counter = 1000
        self.should_fail_place_order = False

    def seed_quote(self, key: str, last_price: float, volume: int = 100000) -> None:
        self._quotes[key] = {
            "last_price": last_price,
            "volume": volume,
            "ohlc": {"open": last_price * 0.99, "high": last_price * 1.01, "low": last_price * 0.98, "close": last_price},
        }

    def seed_candles(self, instrument_token: int, candles: List[Candle]) -> None:
        self._candles[instrument_token] = candles

    def get_login_url(self) -> str:
        return "https://kite.zerodha.com/connect/login?api_key=mock"

    def generate_session(self, request_token: str) -> Dict[str, Any]:
        self._access_token = f"mock_{request_token}"
        return {"access_token": self._access_token, "user_id": "MOCKUSER"}

    def set_access_token(self, access_token: str) -> None:
        self._access_token = access_token

    def get_profile(self) -> Dict[str, Any]:
        return {"user_id": "MOCKUSER", "user_name": "Mock Trader", "email": "mock@example.com", "broker": "ZERODHA"}

    def get_quote(self, instruments: List[str]) -> Dict[str, Any]:
        return {k: self._quotes[k] for k in instruments if k in self._quotes}

    def get_historical_data(
        self, instrument_token: int, from_date: str, to_date: str, interval: str
    ) -> List[Candle]:
        return list(self._candles.get(instrument_token, []))

    def get_margins(self) -> Dict[str, Any]:
        return {"equity": {"available": {"cash": self._cash, "live_balance": self._cash}}}

    def get_positions(self) -> Dict[str, Any]:
        return {"net": [], "day": []}

    def get_holdings(self) -> List[Dict[str, Any]]:
        return []

    def get_orders(self) -> List[Dict[str, Any]]:
        return list(self._orders.values())

    def get_trades(self) -> List[Dict[str, Any]]:
        return []

    def place_order(self, order: OrderRequest) -> str:
        if self.should_fail_place_order:
            raise KiteServiceError("Simulated Kite order rejection")
        self._counter += 1
        oid = f"MOCK_ORD_{self._counter}"
        self._orders[oid] = {
            "order_id": oid,
            "tradingsymbol": order.symbol,
            "exchange": order.exchange,
            "transaction_type": order.side.value,
            "quantity": order.quantity,
            "filled_quantity": order.quantity,
            "average_price": order.price or 0.0,
            "status": "COMPLETE",
        }
        return oid

    def modify_order(self, order_id: str, variety: str, **params: Any) -> str:
        if order_id not in self._orders:
            raise KiteServiceError(f"Unknown order {order_id}")
        self._orders[order_id].update(params)
        return order_id

    def cancel_order(self, order_id: str, variety: str = "regular") -> str:
        if order_id in self._orders:
            self._orders[order_id]["status"] = "CANCELLED"
        return order_id
