"""LiveScanEngine (MarketScannerService): incremental event-driven scanner feeding PipelineManager & StrategyLab."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Any, Dict, List, Optional

from ai.gemini_client import GeminiService
from ai.schemas import NewsEventPayload
from app.config import Settings, TradingMode
from core.desk_feed import DeskEventType, DeskFeedService
from core.event_bus import EventBus
from core.market_rules import MarketSession, get_market_session
from core.models import PortfolioSnapshot, TradeSignal
from core.segments import MarketSegment, SegmentManager, get_segment_clock_status
from core.utils import now_ist
from execution.auto_switch import AutomatedTradingSwitch, SwitchState
from execution.backtest_worker import StrategyLabManager
from execution.order_manager import OrderManager
from execution.pipeline import PipelineItem, PipelineManager, build_kite_basket_payload
from execution.scan_controls import ScanControlsManager
from market_data.data_quality import DataQualityGuard
from market_data.historical_data import generate_synthetic_candles
from market_data.incremental_engine import IncrementalMarketEngine
from market_data.instrument_master import InstrumentMaster
from market_data.kite_client import KiteService
from risk.risk_engine import RiskEngine
from risk.scorecard import ScorecardInput, ScorecardVerdict, compute_trade_scorecard
from storage.repositories import TradingRepository
from strategies.base import StrategyContext
from strategies.equity_strategies import ALL_EQUITY_STRATEGIES
from strategies.segment_strategies import M1CommodityTrend, M2CommodityOrbVwap


@dataclass
class TradeRecommendation:
    signal_id: str
    symbol: str
    strategy: str
    side: str
    product: str
    entry_price: float
    stop_loss: float
    target_price: float
    quantity: int
    risk_inr: float
    reward_risk: float
    score: float
    verdict: str
    risk_approved: bool
    reasons: List[str] = field(default_factory=list)
    thesis: str = ""
    kite_url: str = ""
    auto_executed: bool = False
    order_status: Optional[str] = None


class MarketScannerService:
    """Scans NSE universe across enabled strategies, drives PipelineManager, and monitors open positions."""

    def __init__(
        self,
        settings: Settings,
        kite: KiteService,
        instruments: InstrumentMaster,
        repo: TradingRepository,
        risk_engine: RiskEngine,
        order_manager: OrderManager,
        auto_switch: AutomatedTradingSwitch,
        desk_feed: DeskFeedService,
        ai_analyzer: Optional[Any] = None,
        scan_controls: Optional[ScanControlsManager] = None,
        pipeline: Optional[PipelineManager] = None,
        lab_manager: Optional[StrategyLabManager] = None,
        incremental_engine: Optional[IncrementalMarketEngine] = None,
        event_bus: Optional[EventBus] = None,
        data_guard: Optional[DataQualityGuard] = None,
        gemini: Optional[GeminiService] = None,
        segment_manager: Optional[SegmentManager] = None,
    ) -> None:
        self._settings = settings
        self._kite = kite
        self._instruments = instruments
        self._repo = repo
        self._risk = risk_engine
        self._orders = order_manager
        self._switch = auto_switch
        self._feed = desk_feed
        self._ai = ai_analyzer
        self._controls = scan_controls
        self._pipeline = pipeline
        self._lab = lab_manager
        self._inc = incremental_engine or IncrementalMarketEngine()
        self._bus = event_bus
        self._data_guard = data_guard
        self._gemini = gemini
        self._segments = segment_manager

        self._last_recommendations: List[TradeRecommendation] = []
        self._candle_cache: Dict[str, tuple[float, List[Any]]] = {}
        self._scan_health: Dict[str, Any] = {
            "symbols_covered": 0,
            "last_full_sweep_ist": None,
            "scan_cycle_ms": 0.0,
            "tick_to_signal_ms": 0.0,
            "lagging_strategies": [],
            "excluded_symbols": [],
            "market_status_message": "Initializing",
        }

    def list_recommendations(self) -> List[Dict[str, Any]]:
        return [asdict(r) for r in self._last_recommendations]

    def get_scan_health(self) -> Dict[str, Any]:
        return dict(self._scan_health)

    def _fetch_available_cash(self) -> float:
        try:
            margins = self._kite.get_margins()
            avail = margins.get("equity", {}).get("available", {})
            cash = avail.get("live_balance")
            if cash is None:
                cash = avail.get("cash")
            if cash is not None:
                return float(cash)
        except Exception:
            pass
        return float(self._settings.total_capital)

    def _get_cached_candles(self, sym: str, token: int, start_str: str, end_str: str) -> List[Any]:
        now_ts = time.time()
        cached = self._candle_cache.get(sym)
        if cached and (now_ts - cached[0]) < 900.0 and len(cached[1]) >= 30:
            return cached[1]
        candles: List[Any] = []
        try:
            candles = self._kite.get_historical_data(token, start_str, end_str, "day")
        except Exception:
            candles = []
        if len(candles) >= 30:
            self._candle_cache[sym] = (now_ts, candles)
        return candles

    def _prescreen_watchlist(self, available_cash: float, limit: int = 80) -> tuple[List[str], Dict[str, float]]:
        """Batch Kite quotes across up to 500 symbols in <=2 API calls and rank active/affordable symbols."""
        symbols = list(self._settings.watchlist)
        quotes: Dict[str, Any] = {}
        try:
            for i in range(0, len(symbols), 450):
                batch = self._kite.get_quote([f"NSE:{s}" for s in symbols[i : i + 450]])
                if isinstance(batch, dict):
                    quotes.update(batch)
        except Exception:
            quotes = {}

        ltp_map: Dict[str, float] = {}
        if not quotes or len(symbols) <= limit:
            for sym in symbols:
                q = quotes.get(f"NSE:{sym}")
                if isinstance(q, dict) and q.get("last_price"):
                    ltp_map[sym] = float(q["last_price"])
            return symbols[:limit], ltp_map

        scored: List[tuple[float, str]] = []
        for sym in symbols:
            q = quotes.get(f"NSE:{sym}")
            if not isinstance(q, dict) or not q.get("last_price"):
                continue
            ltp = float(q["last_price"])
            ltp_map[sym] = ltp
            prev = float((q.get("ohlc") or {}).get("close") or ltp)
            vol = float(q.get("volume", 0) or 0)
            chg_pct = abs((ltp - prev) / prev * 100.0) if prev > 0 else 0.0
            afford_bonus = 25.0 if ltp <= max(available_cash, 500.0) else 0.0
            score = afford_bonus + chg_pct * 3.0 + min(20.0, vol / 1_000_000.0)
            scored.append((score, sym))
        scored.sort(key=lambda x: x[0], reverse=True)
        chosen = [s for _, s in scored[:limit]] or symbols[:limit]
        return chosen, ltp_map

    def _monitor_open_positions(self, ltp_map: Dict[str, float]) -> None:
        """Monitor open positions for stops/targets/time exits even when STRATEGY SCAN is OFF."""
        if self._pipeline is None:
            return
        open_pos = self._repo.list_open_positions()
        now_str = now_ist().strftime("%H:%M")
        for pos in open_pos:
            ltp = ltp_map.get(pos.symbol, pos.last_price or pos.average_price)
            exit_reason = None
            if pos.stop_loss and ltp <= pos.stop_loss:
                exit_reason = f"Stop hit at ₹{ltp:.2f} (SL ₹{pos.stop_loss:.2f})"
            elif pos.target_price and ltp >= pos.target_price:
                exit_reason = f"Target hit at ₹{ltp:.2f} (Target ₹{pos.target_price:.2f})"
            elif pos.product.value == "MIS" and now_str >= self._settings.mis_squareoff_time:
                exit_reason = f"MIS time exit ({self._settings.mis_squareoff_time} IST)"
            if exit_reason:
                pid = f"exit-{pos.symbol}-{pos.product.value}"
                basket = build_kite_basket_payload(
                    self._settings.kite_api_key,
                    pos.symbol,
                    "SELL",
                    pos.quantity,
                    pos.product.value,
                    "LIMIT",
                    ltp,
                )
                self._pipeline.upsert(
                    PipelineItem(
                        id=pid,
                        symbol=pos.symbol,
                        strategy=pos.strategy or "POSITION_MONITOR",
                        side="SELL",
                        product=pos.product.value,
                        stage="ACTION",
                        reason=exit_reason,
                        next_step="Close position in Kite",
                        created_epoch=time.time(),
                        updated_epoch=time.time(),
                        created_ist=now_ist().strftime("%H:%M:%S"),
                        updated_ist=now_ist().strftime("%H:%M:%S"),
                        entry_price=pos.average_price,
                        stop_loss=pos.stop_loss or 0.0,
                        target_price=pos.target_price or 0.0,
                        current_price=ltp,
                        quantity=pos.quantity,
                        risk_approved=True,
                        action_mode="KITE_PREFILL",
                        action_status="READY",
                        action_now=True,
                        is_exit_prompt=True,
                        kite_basket=basket,
                        outcome="PASS",
                    )
                )

    def _gemini_research_context(self, symbol: str, strategy_name: str, ltp: float) -> tuple[str, float]:
        """Research-only Gemini classification: returns (context_note, scorecard_adjustment). Never places/sizes orders."""
        if self._controls is None or self._gemini is None or not self._controls.gemini_scan:
            return "", 0.0
        chash = self._controls.content_hash(f"{symbol}|{strategy_name}|{now_ist().strftime('%Y-%m-%d')}")
        cached = self._controls.get_cached_gemini(chash)
        if cached is not None:
            sent = float(cached.get("sentiment_score", 0.0))
            return f"Gemini research (cached): sentiment {sent:+.2f}", round(sent * 4.0, 2)

        allowed, reason = self._controls.can_call_gemini(chash)
        if not allowed:
            return f"Gemini skipped: {reason}", 0.0

        try:
            payload = NewsEventPayload(
                news_id=chash,
                title=f"NSE {symbol} live setup ({strategy_name}) at ₹{ltp:.2f}",
                source="TRADING_ENGINE_SCANNER",
                published_at=now_ist().isoformat(),
                body=f"Evaluate corporate catalyst/risk context for NSE:{symbol} at ₹{ltp:.2f}. Research only.",
                candidate_symbols=[symbol],
            )
            analysis = self._gemini.analyze_news(payload)
            data = analysis.model_dump(mode="json")
            self._controls.record_gemini_call(chash, chash, self._settings.gemini_model, data)
            if self._bus is not None:
                self._bus.publish("controls", "update", "scan_controls", self._controls.status())
            return (
                f"Gemini research: {analysis.event_type} (sent {analysis.sentiment_score:+.2f}, mat {analysis.materiality_score:.2f})",
                round(analysis.sentiment_score * 4.0, 2),
            )
        except Exception as exc:
            return f"Gemini research unavailable: {exc}", 0.0

    def _ensure_mcx_instruments(self) -> List[Any]:
        """Load MCX futures contracts from Kite if not yet cached in InstrumentMaster."""
        mcx_list = self._instruments.list_by_exchange("MCX")
        if not mcx_list:
            try:
                rows = self._kite.get_instruments("MCX")
                if rows:
                    self._instruments.sync_from_kite_rows(rows, exchange_filter=("MCX",))
                    mcx_list = self._instruments.list_by_exchange("MCX")
            except Exception:
                mcx_list = []
        preferred_prefixes = ("GOLDM", "SILVERM", "CRUDEOILM", "NATURALGAS", "COPPER", "GOLD", "SILVER", "CRUDEOIL")
        filtered = [i for i in mcx_list if i.tradingsymbol.startswith(preferred_prefixes)]
        filtered.sort(key=lambda i: i.tradingsymbol)
        return (filtered or mcx_list)[:12]

    def _scan_commodity_segment(
        self,
        now_dt: Any,
        portfolio: PortfolioSnapshot,
        ignore_market_hours: bool,
        recommendations: List[TradeRecommendation],
        candidates_by_strat: Dict[str, List[Dict[str, Any]]],
        signals_delta: Dict[str, int],
        trades_delta: Dict[str, int],
        skipped_delta: Dict[str, int],
    ) -> int:
        """Scan unlocked MCX contracts via M1/M2 commodity strategies and emit COMMODITY pipeline items."""
        mcx_insts = self._ensure_mcx_instruments()
        if not mcx_insts:
            return 0
        quotes: Dict[str, Any] = {}
        try:
            q_raw = self._kite.get_quote([f"MCX:{inst.tradingsymbol}" for inst in mcx_insts])
            if isinstance(q_raw, dict):
                quotes = q_raw
        except Exception:
            quotes = {}

        comm_strats = [M1CommodityTrend(), M2CommodityOrbVwap()]
        end = now_dt
        start = end - timedelta(days=90)
        for inst in mcx_insts:
            sym = inst.tradingsymbol
            q = quotes.get(f"MCX:{sym}") or {}
            ltp = float(q.get("last_price") or 0.0)
            candles = self._get_cached_candles(
                sym,
                inst.instrument_token,
                start.strftime("%Y-%m-%d %H:%M:%S"),
                end.strftime("%Y-%m-%d %H:%M:%S"),
            )
            if len(candles) < 30:
                if ltp <= 0:
                    continue
                candles = generate_synthetic_candles(base_price=ltp, count=60, trend_per_bar=0.002)
            ltp_now = round(ltp or candles[-1].close, 2)
            ctx = StrategyContext(
                symbol=sym,
                sector="COMMODITY",
                candles=candles,
                lot_size=inst.lot_size,
                extra={"regime": "TREND", "commodity_unlocked": True},
            )
            any_sig = False
            for strat in comm_strats:
                sig = strat.generate_signal(ctx)
                if sig is None:
                    continue
                any_sig = True
                sig.segment = sig.segment  # preserve Segment enum
                signals_delta[strat.name] = signals_delta.get(strat.name, 0) + 1
                candidates_by_strat.setdefault(strat.name, []).append(
                    {"symbol": sym, "ltp": ltp_now, "trigger": sig.entry_price, "stop_loss": sig.stop_loss, "target_price": sig.target_price}
                )
                pid = f"mcx-{sym}-{strat.name}-{sig.side.value}"
                created_ist = now_dt.strftime("%H:%M:%S")
                approval = self._risk.evaluate(sig, portfolio, ignore_market_hours=ignore_market_hours)
                sc = compute_trade_scorecard(
                    ScorecardInput(
                        strategy_edge_score=74.0,
                        regime_fit_score=78.0,
                        reward_risk_score=min(100.0, sig.reward_risk_ratio * 40.0),
                        liquidity_slippage_score=80.0,
                        event_risk_score=90.0,
                        data_quality_score=88.0,
                        correlation_score=85.0,
                        time_of_day_score=80.0,
                        risk_passed=approval.approved,
                    )
                )
                if not approval.approved:
                    skipped_delta[strat.name] = skipped_delta.get(strat.name, 0) + 1
                if self._pipeline is not None:
                    self._pipeline.upsert(
                        PipelineItem(
                            id=pid,
                            symbol=sym,
                            strategy=strat.name,
                            side=sig.side.value,
                            product=sig.product.value,
                            stage="ACTION" if approval.approved else "RISK",
                            reason=sig.thesis if approval.approved else "; ".join(approval.reasons),
                            next_step="Open in Kite MCX" if approval.approved else "Blocked by RiskEngine",
                            created_epoch=time.time(),
                            updated_epoch=time.time(),
                            created_ist=created_ist,
                            updated_ist=created_ist,
                            entry_price=sig.entry_price,
                            stop_loss=sig.stop_loss,
                            target_price=sig.target_price,
                            current_price=ltp_now,
                            quantity=approval.approved_quantity,
                            risk_inr=approval.risk_amount_inr,
                            reward_risk=sig.reward_risk_ratio,
                            score=sc.total_score,
                            verdict=sc.verdict.value,
                            risk_approved=approval.approved,
                            risk_reasons=approval.reasons,
                            action_now=approval.approved,
                            outcome="PASS" if approval.approved else "BLOCK",
                            segment="COMMODITY",
                        )
                    )
                recommendations.append(
                    TradeRecommendation(
                        signal_id=sig.signal_id,
                        symbol=sym,
                        strategy=strat.name,
                        side=sig.side.value,
                        product=sig.product.value,
                        entry_price=sig.entry_price,
                        stop_loss=sig.stop_loss,
                        target_price=sig.target_price,
                        quantity=approval.approved_quantity,
                        risk_inr=approval.risk_amount_inr,
                        reward_risk=sig.reward_risk_ratio,
                        score=sc.total_score,
                        verdict=sc.verdict.value,
                        risk_approved=approval.approved,
                        reasons=approval.reasons if not approval.approved else [sig.thesis],
                        thesis=sig.thesis,
                        kite_url=f"https://kite.zerodha.com/chart/ext/ciq/MCX/{sym}",
                    )
                )
            if not any_sig and self._pipeline is not None:
                self._pipeline.upsert(
                    PipelineItem(
                        id=f"scan-mcx-{sym}",
                        symbol=sym,
                        strategy="MCX_SCANNER",
                        side="BUY",
                        product="MIS",
                        stage="SCAN",
                        reason=f"MCX LTP ₹{ltp_now:.2f} · Lot {inst.lot_size}",
                        next_step="Waiting for M1/M2 commodity trigger",
                        created_epoch=time.time(),
                        updated_epoch=time.time(),
                        created_ist=now_dt.strftime("%H:%M:%S"),
                        updated_ist=now_dt.strftime("%H:%M:%S"),
                        current_price=ltp_now,
                        outcome="INFO",
                        segment="COMMODITY",
                    )
                )
        return len(mcx_insts)

    def scan_once(self, ignore_market_hours: bool = False) -> List[Dict[str, Any]]:
        t_start = time.perf_counter()
        session = get_market_session(holidays=self._settings.holidays, muhurat_dates=self._settings.muhurat_dates)
        now_dt = now_ist()

        # Respect STRATEGY SCAN switch
        if self._controls is not None and not self._controls.strategy_scan:
            _, ltp_map = self._prescreen_watchlist(self._fetch_available_cash(), limit=20)
            self._monitor_open_positions(ltp_map)
            self._scan_health["market_status_message"] = "STRATEGY SCAN is OFF (monitoring open positions only)"
            if self._bus is not None:
                self._bus.publish("scan_health", "update", "health", self.get_scan_health())
            return self.list_recommendations()

        eq_open = ignore_market_hours or (session != MarketSession.CLOSED)
        comm_clock = get_segment_clock_status(MarketSegment.COMMODITY)
        comm_state = self._segments.get_state(MarketSegment.COMMODITY) if self._segments is not None else None
        comm_scan_active = (
            (ignore_market_hours or comm_clock["is_open"])
            and comm_state is not None
            and comm_state.account_enabled
            and comm_state.scan_enabled
        )

        # Outside market hours for all active segments: preserve last scan results with clear status
        if not eq_open and not comm_scan_active:
            if comm_clock["is_open"] and comm_state is not None and comm_state.account_enabled and not comm_state.scan_enabled:
                msg = (
                    f"Equity closed (opens 09:15 IST). MCX COMMODITY is OPEN ({comm_clock['hours_ist']}) "
                    f"— turn ON COMMODITY Scan on Segments (6) to see live MCX signals."
                )
                if self._pipeline is not None:
                    self._pipeline.upsert(
                        PipelineItem(
                            id="info-commodity-locked",
                            symbol="MCX",
                            strategy="COMMODITY_GATE",
                            side="BUY",
                            product="MIS",
                            stage="SCAN",
                            reason="MCX Commodity session is OPEN (09:00-23:30 IST), but COMMODITY scan is OFF.",
                            next_step="Turn ON COMMODITY on Segments (6) to scan MCX",
                            created_epoch=time.time(),
                            updated_epoch=time.time(),
                            created_ist=now_dt.strftime("%H:%M:%S"),
                            updated_ist=now_dt.strftime("%H:%M:%S"),
                            outcome="INFO",
                            segment="COMMODITY",
                        )
                    )
            else:
                msg = f"Market closed. Opens 09:15 IST ({now_dt.strftime('%Y-%m-%d %H:%M IST')}). Showing last scan."
            self._scan_health["market_status_message"] = msg
            if self._pipeline is not None:
                stale_ids = [it.id for it in self._pipeline.list_items() if it.id.startswith("scan-") and it.stage == "SCAN"]
                for sid in stale_ids:
                    self._pipeline.remove(sid)
            if self._bus is not None:
                self._bus.publish("scan_health", "update", "health", self.get_scan_health())
            return self.list_recommendations()

        available_cash = self._fetch_available_cash()
        open_positions = self._repo.list_open_positions()
        portfolio = PortfolioSnapshot(
            account_equity=max(available_cash, self._settings.total_capital),
            available_margin=available_cash,
            open_positions=open_positions,
            kill_switch_active=self._orders._kill_switch.is_active if hasattr(self._orders, "_kill_switch") else False,
            safe_mode=self._settings.safe_mode,
        )

        if self._lab is not None:
            self._lab.refresh_regime()

        enabled_strats = [
            ALL_EQUITY_STRATEGIES[name]
            for name, cfg in self._settings.strategy_configs.items()
            if cfg.enabled and name in ALL_EQUITY_STRATEGIES
        ]
        if not enabled_strats:
            enabled_strats = [ALL_EQUITY_STRATEGIES["s4_rs_swing"], ALL_EQUITY_STRATEGIES["s5_donchian_breakout"]]

        recommendations: List[TradeRecommendation] = []
        excluded: List[Dict[str, str]] = []
        candidates_by_strat: Dict[str, List[Dict[str, Any]]] = {s.name: [] for s in ALL_EQUITY_STRATEGIES.values()}
        signals_delta: Dict[str, int] = {}
        trades_delta: Dict[str, int] = {}
        skipped_delta: Dict[str, int] = {}
        lagging: List[str] = []

        scan_symbols, ltp_map = (
            self._prescreen_watchlist(available_cash, limit=80) if eq_open else ([], {})
        )
        if self._pipeline is not None and ltp_map:
            for s_sym, s_ltp in ltp_map.items():
                self._pipeline.update_live_price(s_sym, s_ltp)
        self._monitor_open_positions(ltp_map)

        if comm_scan_active:
            mcx_count = self._scan_commodity_segment(
                now_dt=now_dt,
                portfolio=portfolio,
                ignore_market_hours=ignore_market_hours,
                recommendations=recommendations,
                candidates_by_strat=candidates_by_strat,
                signals_delta=signals_delta,
                trades_delta=trades_delta,
                skipped_delta=skipped_delta,
            )
        else:
            mcx_count = 0

        end = now_dt
        start = end - timedelta(days=90)
        tick_to_signal_ms = 0.0

        for idx_sym, sym in enumerate(scan_symbols):
            inst = self._instruments.get_by_symbol(sym)
            if inst is None or inst.instrument_type == "INDEX":
                continue

            # Data quality guard
            if self._data_guard is not None and sym in ltp_map:
                health = self._data_guard.assess(
                    sym,
                    kite_price=ltp_map[sym],
                    kite_age_seconds=0.5,
                    yahoo_quote=None,
                    mode=self._settings.trading_mode,
                )
                if not health.tradable:
                    excluded.append({"symbol": sym, "reason": health.reason or "Data guard blocked"})
                    continue

            candles = self._get_cached_candles(
                sym,
                inst.instrument_token,
                start.strftime("%Y-%m-%d %H:%M:%S"),
                end.strftime("%Y-%m-%d %H:%M:%S"),
            )
            if len(candles) < 30:
                candles = generate_synthetic_candles(base_price=ltp_map.get(sym, 160.0), count=60, trend_per_bar=0.004)

            # Seed/update incremental engine
            st = self._inc.get_or_create(sym)
            if len(st.candles_5m) == 0:
                st.seed_candles(candles)
            if sym in ltp_map:
                st.on_tick(ltp_map[sym], int(candles[-1].volume), now_dt)

            ctx = StrategyContext(
                symbol=sym,
                sector=inst.sector,
                candles=candles,
                lot_size=inst.lot_size,
                extra={"regime": "TREND", "benchmark_20d_return": 0.01},
            )
            self._feed.emit(
                DeskEventType.SCAN,
                sym,
                "SCANNER",
                "BUY",
                f"Scanned {sym} (LTP ₹{candles[-1].close:.2f}, cash ₹{available_cash:.2f})",
                outcome="INFO",
            )

            any_signal_for_sym = False
            for strat in enabled_strats:
                t_strat = time.perf_counter()
                sig: Optional[TradeSignal] = strat.generate_signal(ctx)
                strat_ms = (time.perf_counter() - t_strat) * 1000.0
                if strat_ms > 50.0 and strat.name not in lagging:
                    lagging.append(strat.name)

                if sig is None:
                    continue

                any_signal_for_sym = True

                if tick_to_signal_ms == 0.0:
                    tick_to_signal_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

                signals_delta[strat.name] = signals_delta.get(strat.name, 0) + 1
                dist_pct = round(((sig.entry_price - candles[-1].close) / candles[-1].close) * 100.0, 2) if candles[-1].close > 0 else 0.0
                candidates_by_strat.setdefault(strat.name, []).append(
                    {
                        "symbol": sym,
                        "ltp": round(candles[-1].close, 2),
                        "trigger": sig.entry_price,
                        "distance_pct": dist_pct,
                        "stop_loss": sig.stop_loss,
                        "target_price": sig.target_price,
                    }
                )

                self._repo.save_signal(sig)
                pid = f"{sym}-{strat.name}-{sig.side.value}"
                created_ist = now_dt.strftime("%H:%M:%S")
                if self._pipeline is not None:
                    self._pipeline.upsert(
                        PipelineItem(
                            id=pid,
                            symbol=sym,
                            strategy=strat.name,
                            side=sig.side.value,
                            product=sig.product.value,
                            stage="SIGNAL",
                            reason=f"{strat.name} {sig.side.value} @ ₹{sig.entry_price:.2f}, SL ₹{sig.stop_loss:.2f}, Target ₹{sig.target_price:.2f}",
                            next_step="Scorecard evaluation",
                            created_epoch=time.time(),
                            updated_epoch=time.time(),
                            created_ist=created_ist,
                            updated_ist=created_ist,
                            entry_price=sig.entry_price,
                            stop_loss=sig.stop_loss,
                            target_price=sig.target_price,
                            current_price=round(candles[-1].close, 2),
                            distance_to_trigger_pct=dist_pct,
                            reward_risk=sig.reward_risk_ratio,
                        )
                    )

                self._feed.emit(
                    DeskEventType.SIGNAL,
                    sym,
                    strat.name,
                    sig.side.value,
                    f"Entry ₹{sig.entry_price:.2f}, SL ₹{sig.stop_loss:.2f}, Target ₹{sig.target_price:.2f} | {sig.thesis}",
                    outcome="INFO",
                )

                # Research-only Gemini context (never places or sizes orders)
                gem_note, gem_adj = self._gemini_research_context(sym, strat.name, candles[-1].close)

                approval = self._risk.evaluate(sig, portfolio, ignore_market_hours=ignore_market_hours)
                sc = compute_trade_scorecard(
                    ScorecardInput(
                        strategy_edge_score=max(0.0, min(100.0, 76.0 + gem_adj)),
                        regime_fit_score=80.0,
                        reward_risk_score=min(100.0, sig.reward_risk_ratio * 40.0),
                        liquidity_slippage_score=85.0,
                        event_risk_score=95.0,
                        data_quality_score=90.0,
                        correlation_score=85.0,
                        time_of_day_score=80.0,
                        risk_passed=approval.approved,
                    )
                )

                if self._pipeline is not None:
                    self._pipeline.advance(
                        pid,
                        stage="SCORE" if sc.verdict != ScorecardVerdict.SKIP else "SKIPPED",
                        reason=f"Score {sc.total_score}/100 ({sc.verdict.value})" + (f" · {gem_note}" if gem_note else ""),
                        next_step="Risk check" if sc.verdict != ScorecardVerdict.SKIP else "Skipped (low score)",
                        score=sc.total_score,
                        verdict=sc.verdict.value,
                        score_components=sc.components,
                        outcome="PASS" if sc.verdict == ScorecardVerdict.TAKE else "BLOCK",
                    )

                self._feed.emit(
                    DeskEventType.RISK_PASS if approval.approved else DeskEventType.RISK_BLOCK,
                    sym,
                    strat.name,
                    sig.side.value,
                    f"Score {sc.total_score}/100 ({sc.verdict.value}) | Qty {approval.approved_quantity} | "
                    + ("Approved" if approval.approved else "; ".join(approval.reasons)),
                    outcome="PASS" if approval.approved else "BLOCK",
                    scorecard=asdict(sc),
                )

                auto_executed = False
                order_status = None
                qty = max(1, approval.approved_quantity)
                basket = build_kite_basket_payload(
                    self._settings.kite_api_key,
                    sym,
                    sig.side.value,
                    qty,
                    sig.product.value,
                    "LIMIT",
                    sig.entry_price,
                )

                if not approval.approved:
                    skipped_delta[strat.name] = skipped_delta.get(strat.name, 0) + 1
                    if self._pipeline is not None:
                        self._pipeline.advance(
                            pid,
                            stage="RISK",
                            reason="RISK BLOCK: " + "; ".join(approval.reasons),
                            next_step="Moving to Skipped",
                            quantity=approval.approved_quantity,
                            risk_inr=approval.risk_amount_inr,
                            risk_approved=False,
                            risk_reasons=approval.reasons,
                            outcome="BLOCK",
                        )
                        self._pipeline.advance(
                            pid,
                            stage="SKIPPED",
                            reason="RISK BLOCK: " + "; ".join(approval.reasons),
                            next_step="Blocked by RiskEngine",
                            quantity=approval.approved_quantity,
                            risk_inr=approval.risk_amount_inr,
                            risk_approved=False,
                            risk_reasons=approval.reasons,
                            action_status="BLOCKED",
                            kite_basket=basket,
                            outcome="BLOCK",
                        )
                elif (
                    self._switch.state in (SwitchState.ARMED, SwitchState.ACTIVE)
                    and approval.approved
                    and sc.verdict == ScorecardVerdict.TAKE
                ):
                    if self._pipeline is not None:
                        self._pipeline.advance(
                            pid,
                            stage="RISK",
                            reason=f"Risk PASS · Qty {approval.approved_quantity} · Risk ₹{approval.risk_amount_inr:.2f}",
                            next_step="Placing auto order",
                            quantity=approval.approved_quantity,
                            risk_inr=approval.risk_amount_inr,
                            risk_approved=True,
                            outcome="PASS",
                        )
                    try:
                        ord_rec = self._orders.submit_signal(
                            sig,
                            approval,
                            mode=TradingMode.FULL_AUTO,
                            user_confirmed=True,
                        )
                        auto_executed = True
                        order_status = ord_rec.status.value
                        trades_delta[strat.name] = trades_delta.get(strat.name, 0) + 1
                        if self._pipeline is not None:
                            self._pipeline.advance(
                                pid,
                                stage="ACTION",
                                reason=f"AUTO {ord_rec.status.value}: {ord_rec.quantity} @ ₹{ord_rec.price}",
                                next_step="Managed (broker stop/target)" if order_status != "ORDER_REJECTED" else "Order rejected — use Open in Kite",
                                quantity=ord_rec.quantity,
                                risk_inr=approval.risk_amount_inr,
                                risk_approved=True,
                                action_mode="AUTO" if order_status != "ORDER_REJECTED" else "FALLBACK_KITE",
                                action_status=order_status,
                                action_now=order_status == "ORDER_REJECTED",
                                kite_basket=basket,
                                outcome="PASS" if order_status != "ORDER_REJECTED" else "BLOCK",
                            )
                        self._feed.emit(
                            DeskEventType.ORDER_SENT,
                            sym,
                            strat.name,
                            sig.side.value,
                            f"AUTO order {ord_rec.status.value}: qty={ord_rec.quantity} @ ₹{ord_rec.price}",
                            outcome="PASS" if order_status != "ORDER_REJECTED" else "BLOCK",
                        )
                    except Exception as exc:
                        order_status = "BLOCKED"
                        if self._pipeline is not None:
                            self._pipeline.advance(
                                pid,
                                stage="ACTION",
                                reason=f"Auto-exec fallback: {exc}",
                                next_step="Open in Kite manually",
                                quantity=qty,
                                risk_inr=approval.risk_amount_inr,
                                risk_approved=True,
                                action_mode="FALLBACK_KITE",
                                action_status="BLOCKED",
                                action_now=True,
                                kite_basket=basket,
                                outcome="BLOCK",
                            )
                        self._feed.emit(
                            DeskEventType.REJECTED,
                            sym,
                            strat.name,
                            sig.side.value,
                            f"AUTO execution blocked: {exc}",
                            outcome="BLOCK",
                        )
                else:
                    # AUTO TRADING OFF or MARGINAL verdict -> Open in Kite prefill
                    if self._pipeline is not None:
                        self._pipeline.advance(
                            pid,
                            stage="RISK",
                            reason=f"Risk PASS · Qty {qty} · Risk ₹{approval.risk_amount_inr:.2f}",
                            next_step="Preparing Kite prefill",
                            quantity=qty,
                            risk_inr=approval.risk_amount_inr,
                            risk_approved=True,
                            outcome="PASS",
                        )
                    fallback_reason = (
                        f"AUTO OFF · Ready for Kite ({qty} qty, risk ₹{approval.risk_amount_inr:.2f})"
                        if self._switch.state == SwitchState.OFF
                        else f"Verdict {sc.verdict.value} · Manual Open in Kite"
                    )
                    if self._pipeline is not None:
                        self._pipeline.advance(
                            pid,
                            stage="ACTION",
                            reason=fallback_reason,
                            next_step="Open in Kite (prefilled basket)",
                            quantity=qty,
                            risk_inr=approval.risk_amount_inr,
                            risk_approved=True,
                            action_mode="KITE_PREFILL" if self._switch.state == SwitchState.OFF else "FALLBACK_KITE",
                            action_status="READY",
                            action_now=abs(dist_pct) <= 0.5,
                            kite_basket=basket,
                            outcome="PASS",
                        )

                recommendations.append(
                    TradeRecommendation(
                        signal_id=sig.signal_id,
                        symbol=sym,
                        strategy=strat.name,
                        side=sig.side.value,
                        product=sig.product.value,
                        entry_price=sig.entry_price,
                        stop_loss=sig.stop_loss,
                        target_price=sig.target_price,
                        quantity=approval.approved_quantity,
                        risk_inr=approval.risk_amount_inr,
                        reward_risk=sig.reward_risk_ratio,
                        score=sc.total_score,
                        verdict=sc.verdict.value,
                        risk_approved=approval.approved,
                        reasons=approval.reasons if not approval.approved else [sig.thesis],
                        thesis=sig.thesis,
                        kite_url=f"https://kite.zerodha.com/chart/ext/ciq/NSE/{sym}",
                        auto_executed=auto_executed,
                        order_status=order_status,
                    )
                )

            if not any_signal_for_sym and self._pipeline is not None and idx_sym < 25:
                ltp_now = round(candles[-1].close, 2)
                rsi_txt = f"RSI {st.rsi14:.1f}" if st.rsi14 is not None else "RSI --"
                vwap_txt = f"VWAP ₹{st.vwap:.2f}" if st.vwap else ""
                self._pipeline.upsert(
                    PipelineItem(
                        id=f"scan-{sym}",
                        symbol=sym,
                        strategy="SCANNER",
                        side="BUY",
                        product="MIS",
                        stage="SCAN",
                        reason=f"{rsi_txt} {vwap_txt}".strip() or "Monitoring",
                        next_step="Waiting for strategy trigger",
                        created_epoch=time.time(),
                        updated_epoch=time.time(),
                        created_ist=now_dt.strftime("%H:%M:%S"),
                        updated_ist=now_dt.strftime("%H:%M:%S"),
                        current_price=ltp_now,
                        outcome="INFO",
                    )
                )

        cycle_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        total_covered = len(scan_symbols) + mcx_count
        status_prefix = session.value if eq_open else "EQUITY CLOSED"
        if comm_scan_active:
            status_prefix = f"{status_prefix} · MCX OPEN ({mcx_count} contracts)"
        self._scan_health = {
            "symbols_covered": total_covered,
            "last_full_sweep_ist": now_dt.strftime("%H:%M:%S IST"),
            "scan_cycle_ms": cycle_ms,
            "tick_to_signal_ms": tick_to_signal_ms,
            "lagging_strategies": lagging,
            "excluded_symbols": excluded[:20],
            "market_status_message": f"{status_prefix} · Scanned {total_covered} symbols in {cycle_ms}ms",
        }
        if self._bus is not None:
            self._bus.publish("scan_health", "update", "health", self.get_scan_health())

        if self._lab is not None:
            self._lab.record_scan_cycle(
                strategy_scan_on=True if self._controls is None else self._controls.strategy_scan,
                symbols_scanned=len(scan_symbols),
                candidates_by_strategy=candidates_by_strat,
                signals_delta=signals_delta,
                trades_delta=trades_delta,
                skipped_delta=skipped_delta,
            )

        recommendations.sort(key=lambda r: (r.risk_approved, r.score), reverse=True)
        self._last_recommendations = recommendations
        return [asdict(r) for r in recommendations]
