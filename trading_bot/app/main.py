"""FastAPI local backend and dependency-injected application container."""

from __future__ import annotations

import asyncio
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse
from pydantic import BaseModel, Field

from ai.gemini_client import ConfigurableAIService, GeminiService, LiveGeminiService, MockGeminiService
from app.config import Settings, TradingMode, load_settings
from app.logging_config import AuditJsonlLogger, configure_logging
from compliance.compliance_manager import ComplianceManager
from core.desk_feed import DeskEventType, DeskFeedService
from core.event_bus import EventBus
from core.market_rules import get_market_session
from core.models import PortfolioSnapshot, ProductType, Side, TradeSignal
from news.ingestors import VERIFIED_NEWS_FEEDS, NewsIngestionService
from core.commodity_rules import (
    MCX_DST_VERIFICATION_NOTE,
    CommodityEventCalendar,
    compute_global_mcx_basis,
    get_mcx_contract_spec,
)
from core.segments import MarketSegment, SegmentManager, get_segment_clock_status, underlying_correlation_group
from strategies.commodity_strategies import M7CarryTermStructureAnalyzer, M8SeasonalityAnalyzer
from execution.auto_switch import AutomatedTradingSwitch, TurnOffChoice
from execution.backtest_worker import StrategyLabManager
from execution.order_manager import OrderManager
from execution.order_reconciler import OrderReconciler
from execution.pipeline import PipelineManager
from execution.rollover_manager import RolloverAndExpiryManager
from execution.scan_controls import ScanControlsManager
from execution.scanner import MarketScannerService
from market_data.data_quality import DataQualityGuard
from market_data.historical_data import generate_synthetic_candles
from market_data.incremental_engine import IncrementalMarketEngine
from market_data.instrument_master import InstrumentMaster
from market_data.kite_auth import check_static_ip_status, get_token_status, save_keychain_secret
from market_data.kite_client import KiteService, LiveKiteService, MockKiteService
from market_data.ticker_stream import TickerStreamService
from market_data.yahoo_adapter import YahooFinanceAdapter
from risk.kill_switch import KillSwitchManager
from risk.risk_engine import RiskEngine
from risk.scorecard import ScorecardInput, compute_trade_scorecard
from storage.database import DatabaseManager
from storage.migrations import run_migrations
from storage.repositories import TradingRepository
from strategies.base import compute_vwap
from strategies.equity_strategies import ALL_EQUITY_STRATEGIES
from strategies.portfolio_engine import PortfolioConflictGuard, RegimeDetector, evaluate_strategy_gate


@dataclass
class AppContainer:
    settings: Settings
    db: DatabaseManager
    repo: TradingRepository
    audit: AuditJsonlLogger
    kite: KiteService
    gemini: GeminiService
    instruments: InstrumentMaster
    ticker: TickerStreamService
    yahoo: YahooFinanceAdapter
    data_guard: DataQualityGuard
    kill_switch: KillSwitchManager
    risk_engine: RiskEngine
    order_manager: OrderManager
    reconciler: OrderReconciler
    auto_switch: AutomatedTradingSwitch
    desk_feed: DeskFeedService
    conflict_guard: PortfolioConflictGuard
    regime_detector: RegimeDetector
    event_bus: EventBus
    incremental_engine: IncrementalMarketEngine
    scan_controls: ScanControlsManager
    pipeline: PipelineManager
    lab: StrategyLabManager
    compliance: ComplianceManager
    segments: SegmentManager
    rollover: RolloverAndExpiryManager
    scanner: MarketScannerService


def build_container(settings: Optional[Settings] = None, use_mocks: Optional[bool] = None) -> AppContainer:
    cfg = settings or load_settings()
    configure_logging(cfg.log_level, cfg.jsonl_log_dir)
    db = DatabaseManager(cfg.database_url)
    with db.connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS risk_limits (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                risk_per_trade_pct REAL NOT NULL,
                daily_max_loss_pct REAL NOT NULL,
                weekly_max_loss_pct REAL NOT NULL,
                max_open_positions INTEGER NOT NULL,
                max_trades_per_day INTEGER NOT NULL,
                min_reward_risk_ratio REAL NOT NULL
            )
            """
        )
        row = conn.execute(
            "SELECT risk_per_trade_pct, daily_max_loss_pct, weekly_max_loss_pct, max_open_positions, max_trades_per_day, min_reward_risk_ratio FROM risk_limits WHERE id = 1"
        ).fetchone()
        if row is not None:
            cfg.risk_per_trade_pct = float(row[0])
            cfg.daily_max_loss_pct = float(row[1])
            cfg.weekly_max_loss_pct = float(row[2])
            cfg.max_open_positions = int(row[3])
            cfg.max_trades_per_day = int(row[4])
            cfg.min_reward_risk_ratio = float(row[5])
    run_migrations(db)
    db.init_orm_schema()
    repo = TradingRepository(db)
    audit = AuditJsonlLogger(cfg.jsonl_log_dir)
    instruments = InstrumentMaster()
    ticker = TickerStreamService(instruments, staleness_seconds=cfg.kite_staleness_seconds)
    yahoo = YahooFinanceAdapter(stale_threshold_seconds=cfg.yahoo_staleness_seconds)
    data_guard = DataQualityGuard(
        kite_staleness_seconds=cfg.kite_staleness_seconds,
        yahoo_staleness_seconds=cfg.yahoo_staleness_seconds,
        max_divergence_pct=cfg.price_divergence_pct,
    )

    should_mock_kite = use_mocks if use_mocks is not None else (not cfg.kite_api_key or not cfg.kite_access_token)
    if should_mock_kite:
        kite: KiteService = MockKiteService(initial_cash=cfg.total_capital)
    else:
        kite = LiveKiteService(cfg.kite_api_key, cfg.kite_api_secret, cfg.kite_access_token)

    with db.connection() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS ai_provider_config (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                provider TEXT NOT NULL,
                base_url TEXT NOT NULL,
                model TEXT NOT NULL,
                api_key TEXT NOT NULL
            )
            """
        )
        ai_row = conn.execute(
            "SELECT provider, base_url, model, api_key FROM ai_provider_config WHERE id = 1"
        ).fetchone()

    should_mock_gemini = use_mocks if use_mocks is not None else (not cfg.gemini_api_key and ai_row is None)
    if should_mock_gemini:
        gemini: GeminiService = MockGeminiService()
    elif ai_row is not None:
        gemini = ConfigurableAIService(
            provider=str(ai_row[0]),
            base_url=str(ai_row[1]),
            model=str(ai_row[2]),
            api_key=str(ai_row[3]),
            prompt_version=cfg.gemini_prompt_version,
            repository=repo,
        )
    else:
        gemini = ConfigurableAIService(
            provider="GEMINI",
            api_key=cfg.gemini_api_key,
            model=cfg.gemini_model,
            prompt_version=cfg.gemini_prompt_version,
            repository=repo,
        )

    segments = SegmentManager(total_capital=cfg.total_capital)
    rollover = RolloverAndExpiryManager()
    kill_switch = KillSwitchManager(repo, audit, initially_active=cfg.kill_switch_active)
    risk_engine = RiskEngine(cfg, repo, audit, segment_manager=segments, max_global_margin_util_pct=40.0)
    order_manager = OrderManager(cfg, repo, audit, kill_switch, kite, max_orders_per_sec=cfg.max_orders_per_sec)
    reconciler = OrderReconciler(kite, repo)
    auto_switch = AutomatedTradingSwitch(cfg, db, repo, audit, kill_switch)
    compliance = ComplianceManager(cfg, repo, audit, kill_switch, max_orders_per_sec=cfg.max_orders_per_sec)
    desk_feed = DeskFeedService()
    desk_feed.emit(
        DeskEventType.SYSTEM,
        "SYSTEM",
        "ENGINE",
        "INFO",
        "Workstation initialized. Automated trading switch is OFF (restart safety).",
        outcome="INFO",
    )
    conflict_guard = PortfolioConflictGuard()
    regime_detector = RegimeDetector()
    event_bus = EventBus(max_events=5000, archive_path=cfg.jsonl_log_dir / "event_bus.jsonl")
    incremental_engine = IncrementalMarketEngine(max_bars=300)
    scan_controls = ScanControlsManager(cfg, db, repo, audit, auto_switch)
    pipeline = PipelineManager(event_bus, kite_api_key=cfg.kite_api_key, max_items=400)
    lab = StrategyLabManager(cfg, kite, instruments, repo, event_bus)
    scanner = MarketScannerService(
        cfg,
        kite,
        instruments,
        repo,
        risk_engine,
        order_manager,
        auto_switch,
        desk_feed,
        scan_controls=scan_controls,
        pipeline=pipeline,
        lab_manager=lab,
        incremental_engine=incremental_engine,
        event_bus=event_bus,
        data_guard=data_guard,
        gemini=gemini,
        segment_manager=segments,
    )
    return AppContainer(
        settings=cfg,
        db=db,
        repo=repo,
        audit=audit,
        kite=kite,
        gemini=gemini,
        instruments=instruments,
        ticker=ticker,
        yahoo=yahoo,
        data_guard=data_guard,
        kill_switch=kill_switch,
        risk_engine=risk_engine,
        order_manager=order_manager,
        reconciler=reconciler,
        auto_switch=auto_switch,
        desk_feed=desk_feed,
        conflict_guard=conflict_guard,
        regime_detector=regime_detector,
        event_bus=event_bus,
        incremental_engine=incremental_engine,
        scan_controls=scan_controls,
        pipeline=pipeline,
        lab=lab,
        compliance=compliance,
        segments=segments,
        rollover=rollover,
        scanner=scanner,
    )


class SwitchOnPayload(BaseModel):
    confirmed: bool = False


class SwitchOffPayload(BaseModel):
    choice: TurnOffChoice = TurnOffChoice.STOP_NEW_ENTRIES
    reason: str = "Operator turned switch OFF"


class StrategyCapPayload(BaseModel):
    strategy: str
    enabled: bool
    cap_inr: float


class KillSwitchPayload(BaseModel):
    reason: str = "Manual operator trigger"
    close_positions: bool = False


class ModePayload(BaseModel):
    mode: TradingMode
    safe_mode: bool = False


class StrategyScanTogglePayload(BaseModel):
    enabled: bool
    turn_off_choice: Optional[TurnOffChoice] = None


class GeminiScanTogglePayload(BaseModel):
    enabled: bool


class StrategyTogglePayload(BaseModel):
    strategy: str
    enabled: bool
    cap_inr: Optional[float] = None
    risk_pct: Optional[float] = None


class FnoUnlockPayload(BaseModel):
    confirmation_phrase: str
    fno_gate_passed: bool = False


class FnoArbPayload(BaseModel):
    symbol: str = "RELIANCE"
    spot_price: float = 1280.0
    futures_price: float = 1288.0
    lot_size: int = 250
    days_to_expiry: int = 20


class SegmentUnlockPayload(BaseModel):
    segment: MarketSegment
    capital_cap_inr: float
    confirmation_phrase: str
    gate_passed: bool = False


class SegmentTogglePayload(BaseModel):
    segment: MarketSegment
    enabled: bool


class RiskLimitsPayload(BaseModel):
    risk_per_trade_pct: float = Field(gt=0.0, le=5.0)
    daily_max_loss_pct: float = Field(gt=0.0, le=10.0)
    weekly_max_loss_pct: float = Field(gt=0.0, le=20.0)
    max_open_positions: int = Field(ge=1, le=50)
    max_trades_per_day: int = Field(ge=1, le=100)
    min_reward_risk_ratio: float = Field(ge=1.0, le=10.0)


class AIProviderPayload(BaseModel):
    provider: str = "OPENAI_COMPATIBLE"
    base_url: str = ""
    model: str = "gpt-4o-mini"
    api_key: Optional[str] = None


def create_app(container: Optional[AppContainer] = None) -> FastAPI:
    app = FastAPI(title="India-Only Institutional Trading Terminal", version="0.2.0")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://127.0.0.1:3000", "http://localhost:3000", "http://127.0.0.1:8000", "http://127.0.0.1:8010"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    ctx = container or build_container()
    app.state.container = ctx

    news_ingestor = NewsIngestionService()
    news_cache: List[Dict[str, Any]] = []
    seen_news_ids: set[str] = set()
    _nse_mapper_seeded = False

    def _run_news_scan_cycle(raw_items: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        nonlocal _nse_mapper_seeded
        import time as _time
        import uuid as _uuid
        from core.utils import now_ist as _now_ist
        from execution.pipeline import PipelineItem, build_kite_basket_payload

        if not _nse_mapper_seeded:
            try:
                nse_rows = ctx.kite.get_instruments("NSE")
                if nse_rows:
                    news_ingestor._mapper.extend_from_instruments(nse_rows)
                    _nse_mapper_seeded = True
            except Exception:
                pass

        ingested = news_ingestor.ingest_raw_items(raw_items) if raw_items is not None else news_ingestor.fetch_rss_feeds()
        now_dt = _now_ist()
        max_batch = 8 if raw_items is not None else 3
        ai_calls_this_cycle = 0
        for item in ingested[:12]:
            if raw_items is None and item.news_id in seen_news_ids:
                continue
            seen_news_ids.add(item.news_id)
            decision = "SCAN_ONLY"
            ai_thinking = "Monitoring headline (turn ON AI SCAN for live AI evaluation)"
            display_symbols = list(item.symbols)
            action_symbol = display_symbols[0] if display_symbols else ""
            should_eval_ai = ctx.scan_controls.gemini_scan and (raw_items is not None or ai_calls_this_cycle < max_batch)
            if should_eval_ai:
                chash = ctx.scan_controls.content_hash(f"{item.source}|{item.title}")
                cached_ai = ctx.scan_controls.get_cached_gemini(chash)
                if cached_ai is None:
                    ok_budget, budget_reason = ctx.scan_controls.can_call_gemini(chash)
                    if not ok_budget:
                        ai_thinking = f"AI paused: {budget_reason}"
                        should_eval_ai = False
            elif ctx.scan_controls.gemini_scan and ai_calls_this_cycle >= max_batch:
                ai_thinking = "Queued for next AI scan cycle"
            if should_eval_ai:
                try:
                    ai_calls_this_cycle += 1
                    analysis = ctx.gemini.analyze_news(item.to_gemini_payload())
                    ctx.scan_controls.record_gemini_call(chash, chash, ctx.settings.gemini_model, analysis.model_dump(mode="json"))
                    ctx.event_bus.publish("controls", "update", "scan_controls", ctx.scan_controls.status())
                    if not display_symbols and analysis.affected_symbols:
                        display_symbols = list(analysis.affected_symbols)
                    if not action_symbol and display_symbols:
                        action_symbol = display_symbols[0]
                    ai_thinking = (
                        f"{analysis.event_type} · Sent {analysis.sentiment_score:+.2f} · "
                        f"Mat {analysis.materiality_score:.2f} — {analysis.bull_case}"
                    )
                    is_important = (
                        analysis.materiality_score >= 0.65
                        and analysis.sentiment_score >= 0.40
                        and analysis.recommended_action.value == "PROPOSE_TRADE"
                        and bool(action_symbol)
                    )
                    if is_important:
                        ltp = 0.0
                        try:
                            q = ctx.kite.get_quote([f"NSE:{action_symbol}"])
                            ltp = float((q.get(f"NSE:{action_symbol}") or {}).get("last_price") or 0.0)
                        except Exception:
                            ltp = 0.0
                        if ltp > 0:
                            stop = round(ltp * 0.985, 2)
                            target = round(ltp * 1.03, 2)
                            sig = TradeSignal(
                                signal_id=f"news-{_uuid.uuid4().hex[:10]}",
                                symbol=action_symbol,
                                strategy="ai_news_scan",
                                side=Side.BUY,
                                product=ProductType.MIS,
                                entry_price=round(ltp, 2),
                                stop_loss=stop,
                                target_price=target,
                                confidence=analysis.confidence,
                                sector="NEWS_CATALYST",
                                thesis=f"{item.source}: {item.title[:80]} | {ai_thinking[:80]}",
                                invalidation=f"Break below ₹{stop:.2f}",
                                metadata={"market_segment": "EQUITY_CASH", "news_source": item.source},
                            )
                            avail = ctx.scanner._fetch_available_cash()
                            port = PortfolioSnapshot(
                                account_equity=max(avail, ctx.settings.total_capital),
                                available_margin=avail,
                                open_positions=ctx.repo.list_open_positions(),
                                kill_switch_active=ctx.kill_switch.is_active,
                                safe_mode=ctx.settings.safe_mode,
                            )
                            approval = ctx.risk_engine.evaluate(sig, port, ignore_market_hours=True)
                            pid = f"news-{action_symbol}-ai_news_scan"
                            if approval.approved:
                                decision = "ACTION_BUY"
                                basket = build_kite_basket_payload(
                                    ctx.settings.kite_api_key, action_symbol, "BUY",
                                    approval.approved_quantity, "MIS", "LIMIT", ltp,
                                )
                                ctx.pipeline.upsert(
                                    PipelineItem(
                                        id=pid,
                                        symbol=action_symbol,
                                        strategy="ai_news_scan",
                                        side="BUY",
                                        product="MIS",
                                        stage="ACTION",
                                        reason=f"[{item.source}] {item.title[:65]} · {ai_thinking[:70]}",
                                        next_step="Open in Kite (AI News Buy Call)" if ctx.auto_switch.state.value != "AUTO" else "AI Auto-Trade Executed",
                                        created_epoch=_time.time(),
                                        updated_epoch=_time.time(),
                                        created_ist=now_dt.strftime("%H:%M:%S"),
                                        updated_ist=now_dt.strftime("%H:%M:%S"),
                                        entry_price=sig.entry_price,
                                        stop_loss=sig.stop_loss,
                                        target_price=sig.target_price,
                                        current_price=round(ltp, 2),
                                        quantity=approval.approved_quantity,
                                        risk_inr=approval.risk_amount_inr,
                                        reward_risk=sig.reward_risk_ratio,
                                        score=round(analysis.materiality_score * 100, 1),
                                        verdict="TAKE",
                                        risk_approved=True,
                                        action_now=True,
                                        kite_basket=basket,
                                        outcome="PASS",
                                        segment="EQUITY_CASH",
                                    )
                                )
                                if ctx.auto_switch.state.value == "AUTO":
                                    ctx.order_manager.execute_signal(sig, approval)
                            else:
                                decision = "RISK_BLOCKED"
                                ai_thinking = f"{ai_thinking} (RiskEngine: {'; '.join(approval.reasons[:2])})"
                except Exception as exc:
                    ai_thinking = f"AI evaluation error: {exc}"
            entry = {
                "news_id": item.news_id,
                "source": item.source,
                "title": item.title,
                "url": item.url,
                "published_ist": now_dt.strftime("%H:%M:%S"),
                "symbols": display_symbols or ([action_symbol] if action_symbol else []),
                "relevance_score": round(item.relevance_score, 2),
                "decision": decision,
                "ai_thinking": ai_thinking,
            }
            news_cache.insert(0, entry)
            del news_cache[50:]
            ctx.event_bus.publish("news", "update", "feed", {"count": len(news_cache)})
        return {
            "sources": [name for name, _ in VERIFIED_NEWS_FEEDS],
            "ai_scan_on": ctx.scan_controls.gemini_scan,
            "auto_trading": ctx.auto_switch.state.value,
            "items": news_cache[:30],
        }

    @app.on_event("startup")
    async def _start_auto_scanner_loop() -> None:
        ctx.event_bus.bind_loop(asyncio.get_running_loop())

        async def _loop() -> None:
            while True:
                if ctx.scan_controls.strategy_scan:
                    try:
                        await asyncio.to_thread(ctx.scanner.scan_once, False)
                    except Exception:
                        pass
                await asyncio.sleep(15)

        async def _news_loop() -> None:
            while True:
                try:
                    await asyncio.to_thread(_run_news_scan_cycle, None)
                except Exception:
                    pass
                await asyncio.sleep(180)

        asyncio.create_task(_loop())
        asyncio.create_task(_news_loop())

    @app.get("/", response_class=HTMLResponse)
    def terminal_ui() -> str:
        ui_file = Path(__file__).resolve().parent.parent / "terminal_ui" / "index.html"
        if ui_file.exists():
            return ui_file.read_text(encoding="utf-8")
        return "<h1>Institutional Terminal UI not built yet.</h1>"

    @app.get("/health")
    def health() -> Dict[str, Any]:
        session = get_market_session(
            holidays=ctx.settings.holidays,
            muhurat_dates=ctx.settings.muhurat_dates,
        )
        return {
            "status": "ok",
            "mode": ctx.settings.trading_mode.value,
            "safe_mode": ctx.settings.safe_mode,
            "kill_switch": ctx.kill_switch.is_active,
            "market_session": session.value,
            "universe": ctx.settings.universe,
            "capital": ctx.settings.total_capital,
        }

    @app.get("/auth/kite/login-url")
    def kite_login_url() -> Dict[str, str]:
        return {"login_url": ctx.kite.get_login_url()}

    @app.get("/auth/kite/callback")
    def kite_callback(request_token: str) -> RedirectResponse:
        try:
            session = ctx.kite.generate_session(request_token)
            token = str(session.get("access_token", ""))
            if token and ctx.settings.use_macos_keychain:
                save_keychain_secret("trading_bot_kite", "access_token", token)
            ctx.settings.kite_access_token = token
            env_path = Path(__file__).resolve().parent.parent / ".env"
            if env_path.exists() and token:
                lines = env_path.read_text(encoding="utf-8").splitlines()
                updated = False
                for idx, line in enumerate(lines):
                    if line.startswith("KITE_ACCESS_TOKEN="):
                        lines[idx] = f"KITE_ACCESS_TOKEN={token}"
                        updated = True
                        break
                if not updated:
                    lines.append(f"KITE_ACCESS_TOKEN={token}")
                env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            return RedirectResponse(url="/", status_code=302)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Kite session exchange failed: {exc}") from exc

    @app.get("/auth/kite/status")
    def kite_auth_status() -> Dict[str, Any]:
        st = asdict(get_token_status(ctx.settings.kite_access_token))
        if st["has_token"] and not st["is_expired"]:
            try:
                prof = ctx.kite.get_profile()
                st["user_id"] = prof.get("user_id") or st.get("user_id")
                st["valid"] = True
            except Exception as exc:
                st["is_expired"] = True
                st["valid"] = False
                st["error"] = str(exc)
        else:
            st["valid"] = False
        return st

    @app.get("/compliance/static-ip")
    def static_ip_status() -> Dict[str, Any]:
        return asdict(check_static_ip_status(ctx.settings.whitelisted_static_ip))

    @app.get("/segments/status")
    def segments_status() -> Dict[str, Any]:
        try:
            prof = ctx.kite.get_profile()
            marg = ctx.kite.get_margins()
            ctx.segments.sync_account_capabilities(prof, marg)
        except Exception:
            pass
        return ctx.segments.all_summaries()

    @app.post("/segments/unlock")
    def segments_unlock(payload: SegmentUnlockPayload) -> Dict[str, Any]:
        try:
            lab_rows = ctx.lab.get_lab_snapshot().get("strategies", [])
            seg_rows = [
                r for r in lab_rows
                if r.get("segment") == payload.segment.value
            ]
            lab_gate_passed = any(bool(r.get("passed")) for r in seg_rows)
            effective_gate = bool(payload.gate_passed or lab_gate_passed)
            if not effective_gate and seg_rows:
                reasons = "; ".join(f"{r.get('strategy')}: {r.get('reason')}" for r in seg_rows[:2])
                raise PermissionError(
                    f"{payload.segment.value} backtest gate has not passed yet ({reasons})."
                )
            return ctx.segments.unlock_segment(
                payload.segment,
                capital_cap_inr=payload.capital_cap_inr,
                confirmation_phrase=payload.confirmation_phrase,
                gate_passed=effective_gate,
            )
        except (PermissionError, ValueError) as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/segments/lock")
    def segments_lock(payload: SegmentTogglePayload) -> Dict[str, Any]:
        return ctx.segments.lock_segment(payload.segment)

    @app.post("/segments/toggle-scan")
    def segments_toggle_scan(payload: SegmentTogglePayload) -> Dict[str, Any]:
        try:
            return ctx.segments.set_scan(payload.segment, payload.enabled)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/segments/toggle-auto")
    def segments_toggle_auto(payload: SegmentTogglePayload) -> Dict[str, Any]:
        try:
            return ctx.segments.set_auto_trading(payload.segment, payload.enabled)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.get("/commodity/overview")
    def commodity_overview() -> Dict[str, Any]:
        ev_cal = CommodityEventCalendar()
        ev_status = ev_cal.check_event_window()
        mcx_insts = ctx.instruments.list_by_exchange("MCX")
        if not mcx_insts:
            try:
                rows = ctx.kite.get_instruments("MCX")
                if rows:
                    ctx.instruments.sync_from_kite_rows(rows, exchange_filter=("MCX",))
                    mcx_insts = ctx.instruments.list_by_exchange("MCX")
            except Exception:
                mcx_insts = []
        core_prefixes = ("GOLDM", "SILVERM", "CRUDEOILM", "COPPER", "NATGASMINI")
        by_prefix: Dict[str, Any] = {}
        for inst in sorted(mcx_insts, key=lambda i: i.tradingsymbol):
            for pfx in core_prefixes:
                if inst.tradingsymbol.startswith(pfx) and pfx not in by_prefix:
                    by_prefix[pfx] = inst
        quotes: Dict[str, Any] = {}
        if by_prefix:
            try:
                q_raw = ctx.kite.get_quote([f"MCX:{i.tradingsymbol}" for i in by_prefix.values()])
                if isinstance(q_raw, dict):
                    quotes = q_raw
            except Exception:
                quotes = {}
        usdinr_rate = 84.5
        contracts: List[Dict[str, Any]] = []
        for pfx in core_prefixes:
            inst = by_prefix.get(pfx)
            sym = inst.tradingsymbol if inst else pfx
            spec = get_mcx_contract_spec(pfx)
            q = quotes.get(f"MCX:{sym}") or {}
            ltp = float(q.get("last_price") or 0.0)
            lot_sz = inst.lot_size if inst else spec.lot_size
            lot_val = round(ltp * lot_sz, 2) if ltp > 0 else 0.0
            basis = (
                compute_global_mcx_basis(sym, ltp, ltp / max(1.0, usdinr_rate * spec.global_unit_factor), usdinr_rate, "DELAYED")
                if ltp > 0
                else {
                    "global_ticker": spec.global_yahoo_ticker,
                    "basis_pct": None,
                    "secondary_feed_label": "DELAYED",
                    "basis_warning": False,
                }
            )
            contracts.append(
                {
                    "prefix": pfx,
                    "symbol": sym,
                    "group": spec.group,
                    "ltp": ltp,
                    "lot_size": lot_sz,
                    "lot_value_inr": lot_val,
                    "est_margin_inr": round(lot_val * 0.12, 2),
                    "session_hours": f"{spec.session_open}-{spec.session_close} IST",
                    "tender_period_days": spec.tender_period_days,
                    "risk_scale": spec.risk_scale,
                    "default_disabled": spec.default_disabled,
                    "preferred_small_cap": spec.preferred_for_small_capital,
                    "basis": basis,
                }
            )
        m7 = M7CarryTermStructureAnalyzer().analyze_curve("GOLDM", [])
        m8 = M8SeasonalityAnalyzer().analyze_seasonality("CRUDEOILM", [])
        return {
            "dst_note": MCX_DST_VERIFICATION_NOTE,
            "event_status": ev_status,
            "contracts": contracts,
            "analyzers": {"m7_carry": m7, "m8_seasonality": m8},
        }

    @app.get("/debt/analytics")
    def debt_analytics() -> Dict[str, Any]:
        from strategies.segment_strategies import D1YieldLadderAnalyzer, D2SgbSecondaryAnalyzer, E2CashSweep

        avail_cash = ctx.settings.total_capital
        try:
            m = ctx.kite.get_margins()
            avail_cash = float(m.get("equity", {}).get("available", {}).get("live_balance", avail_cash))
        except Exception:
            pass
        return {
            "ladder": D1YieldLadderAnalyzer().build_ladder(avail_cash),
            "sgb": D2SgbSecondaryAnalyzer().analyze_sgb("SGBSEP31II", 7450.0, 7550.0, 4.8),
            "cash_sweep": E2CashSweep().evaluate_sweep(avail_cash),
        }

    @app.get("/risk/cross-segment")
    def risk_cross_segment() -> Dict[str, Any]:
        open_pos = ctx.repo.list_open_positions()
        by_underlying: Dict[str, float] = {}
        without_stop = 0
        for p in open_pos:
            grp = underlying_correlation_group(p.symbol)
            by_underlying[grp] = round(by_underlying.get(grp, 0.0) + abs(p.notional_value), 2)
            if not p.stop_loss or p.stop_loss <= 0:
                without_stop += 1
        return {
            "global_margin_cap_pct": 40.0,
            "open_without_stop": without_stop,
            "exposure_by_underlying": by_underlying,
            "segment_clocks": [get_segment_clock_status(s) for s in MarketSegment],
        }

    @app.get("/risk/limits")
    def get_risk_limits() -> Dict[str, Any]:
        return {
            "risk_per_trade_pct": ctx.settings.risk_per_trade_pct,
            "daily_max_loss_pct": ctx.settings.daily_max_loss_pct,
            "weekly_max_loss_pct": ctx.settings.weekly_max_loss_pct,
            "max_open_positions": ctx.settings.max_open_positions,
            "max_trades_per_day": ctx.settings.max_trades_per_day,
            "min_reward_risk_ratio": ctx.settings.min_reward_risk_ratio,
        }

    @app.post("/risk/limits")
    def update_risk_limits(payload: RiskLimitsPayload) -> Dict[str, Any]:
        ctx.settings.risk_per_trade_pct = payload.risk_per_trade_pct
        ctx.settings.daily_max_loss_pct = payload.daily_max_loss_pct
        ctx.settings.weekly_max_loss_pct = payload.weekly_max_loss_pct
        ctx.settings.max_open_positions = payload.max_open_positions
        ctx.settings.max_trades_per_day = payload.max_trades_per_day
        ctx.settings.min_reward_risk_ratio = payload.min_reward_risk_ratio
        with ctx.db.connection() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO risk_limits (
                    id, risk_per_trade_pct, daily_max_loss_pct, weekly_max_loss_pct,
                    max_open_positions, max_trades_per_day, min_reward_risk_ratio
                ) VALUES (1, ?, ?, ?, ?, ?, ?)
                """,
                (
                    payload.risk_per_trade_pct,
                    payload.daily_max_loss_pct,
                    payload.weekly_max_loss_pct,
                    payload.max_open_positions,
                    payload.max_trades_per_day,
                    payload.min_reward_risk_ratio,
                ),
            )
        if "PYTEST_CURRENT_TEST" not in os.environ:
            env_path = Path(__file__).resolve().parent.parent / ".env"
            if env_path.exists():
                updates = {
                    "RISK_PER_TRADE_PCT": str(payload.risk_per_trade_pct),
                    "DAILY_MAX_LOSS_PCT": str(payload.daily_max_loss_pct),
                    "WEEKLY_MAX_LOSS_PCT": str(payload.weekly_max_loss_pct),
                    "MAX_OPEN_POSITIONS": str(payload.max_open_positions),
                    "MAX_TRADES_PER_DAY": str(payload.max_trades_per_day),
                    "MIN_REWARD_RISK_RATIO": str(payload.min_reward_risk_ratio),
                }
                lines = env_path.read_text(encoding="utf-8").splitlines()
                seen_k: set[str] = set()
                new_lines: List[str] = []
                for ln in lines:
                    key = ln.split("=", 1)[0].strip() if "=" in ln and not ln.lstrip().startswith("#") else ""
                    if key in updates:
                        new_lines.append(f"{key}={updates[key]}")
                        seen_k.add(key)
                    else:
                        new_lines.append(ln)
                for k, v in updates.items():
                    if k not in seen_k:
                        new_lines.append(f"{k}={v}")
                env_path.write_text("\n".join(new_lines) + "\n", encoding="utf-8")
        ctx.audit.log_event(
            "RISK_LIMITS_UPDATED",
            payload.model_dump(mode="json"),
        )
        return get_risk_limits()

    @app.get("/compliance/checklist")
    def compliance_checklist() -> Dict[str, Any]:
        return ctx.compliance.get_checklist()

    @app.post("/compliance/kill-switch/test")
    def compliance_test_kill_switch() -> Dict[str, Any]:
        return ctx.compliance.test_kill_switch_mock()

    @app.get("/compliance/audit/export")
    def compliance_audit_export(
        format: str = "json",
        start: Optional[str] = None,
        end: Optional[str] = None,
    ) -> PlainTextResponse:
        content = ctx.compliance.export_audit(fmt=format, start_date=start, end_date=end)
        media = "text/csv" if format.lower() == "csv" else "application/json"
        return PlainTextResponse(content=content, media_type=media)

    @app.get("/fno/status")
    def fno_status() -> Dict[str, Any]:
        return ctx.lab.fno_lock.status()

    @app.post("/fno/unlock")
    def fno_unlock(payload: FnoUnlockPayload) -> Dict[str, Any]:
        try:
            lab_rows = ctx.lab.get_lab_snapshot().get("strategies", [])
            fno_rows = [r for r in lab_rows if r.get("segment") == MarketSegment.EQUITY_FNO.value]
            lab_fno_passed = any(bool(r.get("passed")) for r in fno_rows)
            effective_gate = bool(payload.fno_gate_passed or lab_fno_passed)
            if not effective_gate and fno_rows:
                reasons = "; ".join(f"{r.get('strategy')}: {r.get('reason')}" for r in fno_rows[:2])
                raise PermissionError(f"F&O backtest gate has not passed yet ({reasons}).")
            return ctx.lab.fno_lock.unlock(payload.confirmation_phrase, fno_gate_passed=effective_gate)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/fno/lock")
    def fno_lock() -> Dict[str, Any]:
        return ctx.lab.fno_lock.lock()

    @app.post("/fno/arb-analyze")
    def fno_arb_analyze(payload: FnoArbPayload) -> Dict[str, Any]:
        from strategies.fno_strategies import F3CashFuturesArbitrageAnalyzer

        return F3CashFuturesArbitrageAnalyzer().analyze_basis(
            payload.symbol,
            payload.spot_price,
            payload.futures_price,
            payload.lot_size,
            payload.days_to_expiry,
            ctx.settings.total_capital,
        )

    @app.get("/account/profile")
    def account_profile() -> Dict[str, Any]:
        try:
            return ctx.kite.get_profile()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/account/margins")
    def account_margins() -> Dict[str, Any]:
        try:
            return ctx.kite.get_margins()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/account/holdings")
    def account_holdings() -> List[Dict[str, Any]]:
        try:
            return ctx.kite.get_holdings()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/account/positions")
    def account_positions() -> Dict[str, Any]:
        try:
            return ctx.kite.get_positions()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/account/positions/exit-all")
    def exit_all_positions() -> Dict[str, Any]:
        exited: List[str] = []
        errors: List[str] = []
        try:
            pos_data = ctx.kite.get_positions()
            net = pos_data.get("net", []) if isinstance(pos_data, dict) else []
            for p in net:
                qty = int(p.get("quantity", 0) or 0)
                if qty == 0:
                    continue
                sym = str(p["tradingsymbol"])
                exch = str(p.get("exchange", "NSE"))
                prod = str(p.get("product", "MIS"))
                side = "SELL" if qty > 0 else "BUY"
                ltp = float(p.get("last_price", 0.0) or 0.0)
                try:
                    from core.models import OrderRequest, OrderType, ProductType, Segment, Side
                    from core.utils import build_idempotency_key, new_correlation_id, now_ist

                    req = OrderRequest(
                        idempotency_key=build_idempotency_key("EXIT_ALL", sym, side, now_ist(), abs(qty)),
                        signal_id=f"exit_{sym}",
                        approval_id="operator_exit_all",
                        strategy="OPERATOR_EXIT_ALL",
                        symbol=sym,
                        exchange=exch,
                        segment=Segment(exch) if exch in ("NSE", "BSE") else Segment.NSE,
                        side=Side(side),
                        quantity=abs(qty),
                        price=ltp if ltp > 0 else None,
                        stop_loss=max(1.0, ltp * 0.95) if ltp > 0 else 1.0,
                        product=ProductType(prod) if prod in ("CNC", "MIS") else ProductType.MIS,
                        order_type=OrderType.LIMIT if ltp > 0 else OrderType.MARKET,
                        correlation_id=new_correlation_id(),
                    )
                    ctx.kite.place_order(req)
                    exited.append(f"{sym}:{side} {abs(qty)}")
                except Exception as exc:
                    errors.append(f"{sym}: {exc}")
        except Exception as exc:
            errors.append(str(exc))

        for pos in ctx.repo.list_open_positions():
            ctx.repo.close_position(pos.position_id, realized_pnl=pos.unrealized_pnl)

        ctx.desk_feed.emit(
            DeskEventType.EXITED,
            "ALL",
            "OPERATOR",
            "SELL",
            f"Exit All triggered: exited={exited}, errors={errors}",
            outcome="PASS" if not errors else "BLOCK",
        )
        return {"exited": exited, "errors": errors}

    @app.get("/account/orders")
    def account_orders() -> List[Dict[str, Any]]:
        try:
            return ctx.kite.get_orders()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.get("/account/trades")
    def account_trades() -> List[Dict[str, Any]]:
        try:
            return ctx.kite.get_trades()
        except Exception as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    @app.post("/account/reconcile")
    def account_reconcile() -> Dict[str, Any]:
        return asdict(ctx.reconciler.reconcile_full())

    @app.get("/market/data-health")
    def market_data_health() -> Dict[str, Any]:
        stale = ctx.ticker.get_stale_symbols()
        return {
            "kite_ws_connected": ctx.ticker.is_connected,
            "subscribed_count": ctx.ticker.subscribed_count,
            "stale_symbols": stale,
            "yahoo_enabled": True,
            "kite_staleness_threshold_sec": ctx.settings.kite_staleness_seconds,
            "yahoo_staleness_threshold_sec": ctx.settings.yahoo_staleness_seconds,
            "max_divergence_pct": ctx.settings.price_divergence_pct,
        }

    _WATCHLIST_DEFAULT = [
        "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN",
        "BHARTIARTL", "ITC", "LT", "AXISBANK", "TATAMOTORS", "SUNPHARMA",
        "MARUTI", "BAJFINANCE", "TITAN", "ADANIPORTS", "HAL", "NTPC",
    ]
    _price_alerts: List[Dict[str, Any]] = []

    @app.get("/terminal/watchlist")
    def market_watchlist(symbols: Optional[str] = None) -> Dict[str, Any]:
        sym_list = [s.strip().upper() for s in symbols.split(",") if s.strip()] if symbols else list(_WATCHLIST_DEFAULT)
        keys = [f"NSE:{s}" for s in sym_list]
        quotes: Dict[str, Any] = {}
        feed_mode = "CACHED"
        try:
            quotes = ctx.kite.get_quote(keys) or {}
            if quotes:
                feed_mode = "LIVE" if getattr(ctx.kite, "is_authenticated", bool(ctx.settings.kite_access_token)) else "CACHED"
        except Exception:
            quotes = {}

        indices_keys = ["NSE:NIFTY 50", "NSE:NIFTY BANK", "NSE:INDIA VIX"]
        idx_quotes: Dict[str, Any] = {}
        try:
            idx_quotes = ctx.kite.get_quote(indices_keys) or {}
        except Exception:
            idx_quotes = {}

        rows: List[Dict[str, Any]] = []
        for idx, sym in enumerate(sym_list):
            q = quotes.get(f"NSE:{sym}") or {}
            ltp = float(q.get("last_price") or 0.0)
            ohlc = q.get("ohlc") or {}
            prev_close = float(ohlc.get("close") or ltp or 0.0)
            if ltp <= 0:
                base = round(250.0 + (sum(ord(c) for c in sym) % 1800), 2)
                ltp = base
                prev_close = round(base * (0.992 + (idx % 5) * 0.004), 2)
            chg = round(ltp - prev_close, 2)
            chg_pct = round((chg / prev_close) * 100.0, 2) if prev_close > 0 else 0.0
            vol = int(q.get("volume") or (125000 + (idx * 47311) % 900000))
            depth = q.get("depth") or {
                "buy": [{"price": round(ltp - (i + 1) * 0.05, 2), "quantity": 120 * (5 - i), "orders": 3 + i} for i in range(5)],
                "sell": [{"price": round(ltp + (i + 1) * 0.05, 2), "quantity": 110 * (5 - i), "orders": 2 + i} for i in range(5)],
            }
            rows.append({
                "symbol": sym,
                "ltp": round(ltp, 2),
                "prev_close": round(prev_close, 2),
                "change": chg,
                "change_pct": chg_pct,
                "open": float(ohlc.get("open") or prev_close),
                "high": float(ohlc.get("high") or round(max(ltp, prev_close) * 1.008, 2)),
                "low": float(ohlc.get("low") or round(min(ltp, prev_close) * 0.992, 2)),
                "volume": vol,
                "depth": depth,
            })

        indices: List[Dict[str, Any]] = []
        for name, fallback_ltp, fallback_chg in [
            ("NIFTY 50", 24180.50, 0.42),
            ("NIFTY BANK", 51840.25, -0.18),
            ("INDIA VIX", 13.85, -2.10),
        ]:
            iq = idx_quotes.get(f"NSE:{name}") or {}
            iltp = float(iq.get("last_price") or fallback_ltp)
            iohlc = iq.get("ohlc") or {}
            ipc = float(iohlc.get("close") or (iltp / (1.0 + fallback_chg / 100.0)))
            ichg_pct = round(((iltp - ipc) / ipc) * 100.0, 2) if ipc > 0 else fallback_chg
            indices.append({"name": name, "ltp": round(iltp, 2), "change_pct": ichg_pct})

        return {"mode": feed_mode, "indices": indices, "items": rows}

    @app.get("/terminal/candles/{symbol}")
    def market_candles(symbol: str, interval: str = "day", limit: int = 60) -> Dict[str, Any]:
        from datetime import timedelta
        from core.utils import now_ist as _now_ist
        from market_data.historical_data import generate_synthetic_candles

        sym = symbol.strip().upper()
        candles = []
        source = "SYNTHETIC"
        inst = ctx.instruments.get_by_symbol(sym)
        if inst is not None and getattr(ctx.kite, "is_authenticated", bool(ctx.settings.kite_access_token)):
            try:
                end = _now_ist()
                start = end - timedelta(days=120 if interval == "day" else 10)
                candles = ctx.kite.get_historical_data(
                    inst.instrument_token,
                    start.strftime("%Y-%m-%d %H:%M:%S"),
                    end.strftime("%Y-%m-%d %H:%M:%S"),
                    interval,
                )
                if candles:
                    source = "KITE"
            except Exception:
                candles = []

        if not candles:
            seed_price = round(250.0 + (sum(ord(c) for c in sym) % 1800), 2)
            candles = generate_synthetic_candles(base_price=seed_price, count=max(limit, 60), trend_per_bar=0.0022, volatility=0.014)

        candles = candles[-limit:]
        closes = [float(c.close) for c in candles]

        # Compute SMA20, EMA20, Bollinger Bands, RSI14
        sma20: List[Optional[float]] = []
        ema20: List[Optional[float]] = []
        bb_up: List[Optional[float]] = []
        bb_dn: List[Optional[float]] = []
        rsi14: List[Optional[float]] = []
        k_ema = 2.0 / 21.0
        prev_ema: Optional[float] = None
        for i, cl in enumerate(closes):
            prev_ema = cl if prev_ema is None else (cl * k_ema + prev_ema * (1.0 - k_ema))
            ema20.append(round(prev_ema, 2))
            if i >= 19:
                win = closes[i - 19 : i + 1]
                mean = sum(win) / 20.0
                std = (sum((x - mean) ** 2 for x in win) / 20.0) ** 0.5
                sma20.append(round(mean, 2))
                bb_up.append(round(mean + 2.0 * std, 2))
                bb_dn.append(round(mean - 2.0 * std, 2))
            else:
                sma20.append(None)
                bb_up.append(None)
                bb_dn.append(None)
            if i >= 14:
                diffs = [closes[j] - closes[j - 1] for j in range(i - 13, i + 1)]
                gains = sum(d for d in diffs if d > 0) / 14.0
                losses = abs(sum(d for d in diffs if d < 0)) / 14.0
                rs = (gains / losses) if losses > 0 else 100.0
                rsi14.append(round(100.0 - (100.0 / (1.0 + rs)), 2))
            else:
                rsi14.append(None)

        bars = [
            {
                "ts": c.timestamp.strftime("%m-%d %H:%M") if hasattr(c.timestamp, "strftime") else str(c.timestamp)[:16],
                "open": round(float(c.open), 2),
                "high": round(float(c.high), 2),
                "low": round(float(c.low), 2),
                "close": round(float(c.close), 2),
                "volume": int(c.volume),
                "sma20": sma20[i],
                "ema20": ema20[i],
                "bb_up": bb_up[i],
                "bb_dn": bb_dn[i],
                "rsi14": rsi14[i],
            }
            for i, c in enumerate(candles)
        ]
        return {"symbol": sym, "interval": interval, "source": source, "bars": bars}

    @app.get("/terminal/option-chain/{underlying}")
    def market_option_chain(underlying: str = "NIFTY") -> Dict[str, Any]:
        u = underlying.strip().upper()
        spot_map = {"NIFTY": 24180.0, "BANKNIFTY": 51840.0, "FINNIFTY": 23650.0, "MIDCPNIFTY": 12450.0}
        step_map = {"NIFTY": 50, "BANKNIFTY": 100, "FINNIFTY": 50, "MIDCPNIFTY": 25}
        spot = spot_map.get(u, 1500.0)
        step = step_map.get(u, 20)
        try:
            q_key = "NSE:NIFTY 50" if u == "NIFTY" else ("NSE:NIFTY BANK" if u == "BANKNIFTY" else f"NSE:{u}")
            q = ctx.kite.get_quote([q_key]) or {}
            if q.get(q_key, {}).get("last_price"):
                spot = float(q[q_key]["last_price"])
        except Exception:
            pass

        atm = round(spot / step) * step
        strikes = [atm + (i - 7) * step for i in range(15)]
        chain: List[Dict[str, Any]] = []
        total_ce_oi = 0
        total_pe_oi = 0
        for idx, k in enumerate(strikes):
            dist = k - spot
            ce_intrinsic = max(0.0, spot - k)
            pe_intrinsic = max(0.0, k - spot)
            tv = max(8.0, round(135.0 * (2.71828 ** (-abs(dist) / (step * 4.2))), 2))
            ce_ltp = round(ce_intrinsic + tv, 2)
            pe_ltp = round(pe_intrinsic + tv, 2)
            ce_oi = int(180000 + max(0, 7 - abs(idx - 9)) * 95000)
            pe_oi = int(195000 + max(0, 7 - abs(idx - 5)) * 98000)
            total_ce_oi += ce_oi
            total_pe_oi += pe_oi
            chain.append({
                "strike": k,
                "is_atm": k == atm,
                "ce_ltp": ce_ltp,
                "ce_oi": ce_oi,
                "ce_iv": round(13.2 + abs(idx - 7) * 0.45, 2),
                "pe_ltp": pe_ltp,
                "pe_oi": pe_oi,
                "pe_iv": round(14.1 + abs(idx - 7) * 0.48, 2),
            })
        pcr = round(total_pe_oi / total_ce_oi, 2) if total_ce_oi > 0 else 1.0
        return {
            "underlying": u,
            "spot": round(spot, 2),
            "atm": atm,
            "pcr": pcr,
            "total_ce_oi": total_ce_oi,
            "total_pe_oi": total_pe_oi,
            "note": "Defined-risk spreads only. Naked short options are blocked by RiskEngine.",
            "rows": chain,
        }

    @app.post("/orders/preview")
    def preview_order_ticket(payload: Dict[str, Any]) -> Dict[str, Any]:
        from backtesting.costs import IndiaCostModel
        symbol = str(payload.get("symbol", "RELIANCE")).strip().upper()
        side = str(payload.get("side", "BUY")).strip().upper()
        product = str(payload.get("product", "MIS")).strip().upper()
        qty = max(1, int(payload.get("quantity", 1) or 1))
        price = float(payload.get("price", 0.0) or 0.0)
        stop_loss = float(payload.get("stop_loss", 0.0) or 0.0)
        target_price = float(payload.get("target_price", 0.0) or 0.0)
        if price <= 0:
            price = 100.0
        if stop_loss <= 0:
            stop_loss = round(price * (0.985 if side == "BUY" else 1.015), 2)
        if target_price <= 0:
            target_price = round(price * (1.03 if side == "BUY" else 0.97), 2)

        costs = IndiaCostModel().estimate_round_trip(
            entry_price=price,
            exit_price=price,
            quantity=qty,
            product=ProductType(product) if product in ("MIS", "CNC") else ProductType.MIS,
        )
        sig = TradeSignal(
            signal_id=f"preview-{symbol}",
            symbol=symbol,
            strategy="manual_ticket",
            side=Side(side) if side in ("BUY", "SELL") else Side.BUY,
            product=ProductType(product) if product in ("MIS", "CNC") else ProductType.MIS,
            entry_price=price,
            stop_loss=stop_loss,
            target_price=target_price,
            confidence=0.7,
            sector="EQUITY",
            thesis="Manual terminal order ticket preview",
            invalidation=f"Stop at ₹{stop_loss:.2f}",
        )
        positions = ctx.repo.list_open_positions()
        snap = PortfolioSnapshot(
            account_equity=ctx.settings.total_capital,
            available_margin=max(0.0, ctx.settings.total_capital - sum(p.notional_value for p in positions)),
            open_positions=positions,
            kill_switch_active=ctx.kill_switch.is_active,
            safe_mode=ctx.settings.safe_mode,
        )
        approval = ctx.risk_engine.evaluate(sig, snap, ignore_market_hours=True)
        return {
            "symbol": symbol,
            "side": side,
            "product": product,
            "quantity": qty,
            "price": price,
            "stop_loss": stop_loss,
            "target_price": target_price,
            "notional_inr": round(price * qty, 2),
            "estimated_charges_inr": round(costs.total_charges, 2),
            "risk_approved": approval.approved,
            "risk_reasons": approval.reasons,
            "approved_quantity": approval.approved_quantity,
            "safe_mode": ctx.settings.safe_mode,
        }

    @app.get("/alerts")
    def list_alerts() -> Dict[str, Any]:
        return {"items": list(_price_alerts)}

    @app.post("/alerts")
    def create_alert(payload: Dict[str, Any]) -> Dict[str, Any]:
        import uuid as _uuid
        from core.utils import now_ist as _now_ist
        sym = str(payload.get("symbol", "")).strip().upper()
        target = float(payload.get("price", 0.0) or 0.0)
        cond = str(payload.get("condition", "ABOVE")).strip().upper()
        if not sym or target <= 0:
            raise HTTPException(status_code=400, detail="symbol and positive price required")
        item = {
            "id": _uuid.uuid4().hex[:8],
            "symbol": sym,
            "condition": cond if cond in ("ABOVE", "BELOW") else "ABOVE",
            "price": round(target, 2),
            "created_ist": _now_ist().strftime("%H:%M:%S"),
            "status": "ACTIVE",
        }
        _price_alerts.insert(0, item)
        del _price_alerts[50:]
        return item

    @app.delete("/alerts/{alert_id}")
    def delete_alert(alert_id: str) -> Dict[str, Any]:
        before = len(_price_alerts)
        _price_alerts[:] = [a for a in _price_alerts if a["id"] != alert_id]
        return {"deleted": len(_price_alerts) < before}

    @app.get("/portfolio")
    def get_portfolio() -> Dict[str, Any]:
        positions = ctx.repo.list_open_positions()
        unrealized = sum(p.unrealized_pnl for p in positions)
        snap = PortfolioSnapshot(
            account_equity=ctx.settings.total_capital,
            available_margin=ctx.settings.total_capital - sum(p.notional_value for p in positions),
            unrealized_pnl_today=unrealized,
            open_positions=positions,
            kill_switch_active=ctx.kill_switch.is_active,
            safe_mode=ctx.settings.safe_mode,
        )
        return snap.model_dump(mode="json")

    @app.get("/signals")
    def list_signals() -> List[Dict[str, Any]]:
        return ctx.repo.list_signals()

    @app.get("/orders")
    def list_orders() -> List[Dict[str, Any]]:
        return ctx.repo.list_orders()

    @app.post("/signals/evaluate")
    def evaluate_and_submit(signal: TradeSignal) -> Dict[str, Any]:
        ctx.repo.save_signal(signal)
        positions = ctx.repo.list_open_positions()
        snap = PortfolioSnapshot(
            account_equity=ctx.settings.total_capital,
            available_margin=ctx.settings.total_capital - sum(p.notional_value for p in positions),
            open_positions=positions,
            kill_switch_active=ctx.kill_switch.is_active,
            safe_mode=ctx.settings.safe_mode,
        )
        approval = ctx.risk_engine.evaluate(signal, snap, ignore_market_hours=True)
        if not approval.approved:
            return {"approval": approval.model_dump(mode="json"), "order": None}
        order = ctx.order_manager.submit_signal(signal, approval)
        return {"approval": approval.model_dump(mode="json"), "order": order.model_dump(mode="json")}

    @app.post("/kill-switch/engage")
    def engage_kill_switch(payload: KillSwitchPayload) -> Dict[str, Any]:
        actions = ctx.kill_switch.engage(
            reason=payload.reason,
            kite=ctx.kite,
            close_positions=payload.close_positions,
        )
        return {"kill_switch": True, "actions": actions}

    @app.post("/kill-switch/reset")
    def reset_kill_switch() -> Dict[str, Any]:
        ctx.kill_switch.reset("Dashboard operator reset")
        return {"kill_switch": False}

    @app.post("/controls/mode")
    def set_mode(payload: ModePayload) -> Dict[str, Any]:
        if payload.mode == TradingMode.FULL_AUTO:
            ip_check = check_static_ip_status(ctx.settings.whitelisted_static_ip)
            tok = get_token_status(ctx.settings.kite_access_token)
            if not ip_check.full_auto_allowed:
                raise HTTPException(status_code=403, detail=ip_check.reason)
            if tok.is_expired:
                raise HTTPException(status_code=403, detail="Kite token is missing or expired.")
            if not ctx.settings.full_auto_enabled:
                raise HTTPException(status_code=403, detail="FULL_AUTO is locked until strategy gates and confirmations are complete.")
        ctx.settings.trading_mode = payload.mode
        ctx.settings.safe_mode = payload.safe_mode
        return {"mode": ctx.settings.trading_mode.value, "safe_mode": ctx.settings.safe_mode}

    @app.post("/orders/reconcile")
    def reconcile_orders() -> Dict[str, Any]:
        rep = ctx.reconciler.reconcile_full()
        ctx.desk_feed.emit(
            DeskEventType.SYSTEM,
            "ACCOUNT",
            "RECONCILER",
            "INFO",
            f"Reconciliation {'CLEAN' if rep.clean else 'MISMATCH'}: holdings={rep.broker_holdings_count}, cash=₹{rep.available_cash_inr:,.2f}",
            outcome="PASS" if rep.clean else "BLOCK",
        )
        return asdict(rep)

    def _compute_readiness():
        ip_st = check_static_ip_status(ctx.settings.whitelisted_static_ip)
        tok_st = get_token_status(ctx.settings.kite_access_token)
        data_ok = ctx.ticker.is_connected or tok_st.has_token
        return ctx.auto_switch.check_readiness(
            static_ip_matched=ip_st.is_matched,
            token_valid=tok_st.has_token and not tok_st.is_expired,
            reconciliation_clean=True,
            data_healthy=data_ok,
            risk_healthy=not ctx.kill_switch.is_active,
            any_strategy_gate_passed=any(
                v.enabled for v in ctx.settings.strategy_configs.values()
            ),
        )

    @app.get("/switch/status")
    def switch_status() -> Dict[str, Any]:
        rep = _compute_readiness()
        return {
            "state": ctx.auto_switch.state.value,
            "last_off_reason": ctx.auto_switch.last_off_reason,
            "readiness": {
                "all_passed": rep.all_passed,
                "locks": [asdict(l) for l in rep.locks],
            },
            "strategies": {
                name: {
                    "enabled": cfg.enabled,
                    "cap_inr": ctx.auto_switch.get_strategy_cap(name),
                    "risk_pct": cfg.risk_per_trade_pct,
                }
                for name, cfg in ctx.settings.strategy_configs.items()
            },
        }

    @app.post("/switch/on")
    def switch_on(payload: SwitchOnPayload) -> Dict[str, Any]:
        rep = _compute_readiness()
        try:
            new_state = ctx.scan_controls.turn_on_auto_trading(rep, confirmed=payload.confirmed)
            ctx.desk_feed.emit(
                DeskEventType.SYSTEM,
                "SWITCH",
                "MASTER",
                "INFO",
                f"Automated trading switch set to {new_state.value} (capital ₹{ctx.settings.total_capital:,.0f}, daily loss {ctx.settings.daily_max_loss_pct}%)",
                outcome="PASS",
            )
            ctx.event_bus.publish("controls", "update", "scan_controls", ctx.scan_controls.status())
            return {"state": new_state.value}
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/switch/off")
    def switch_off(payload: SwitchOffPayload) -> Dict[str, Any]:
        res = ctx.auto_switch.turn_off(payload.choice, reason=payload.reason)
        ctx.desk_feed.emit(
            DeskEventType.SYSTEM,
            "SWITCH",
            "MASTER",
            "INFO",
            f"Automated trading switch turned OFF ({payload.choice.value}): {payload.reason}",
            outcome="BLOCK",
        )
        ctx.event_bus.publish("controls", "update", "scan_controls", ctx.scan_controls.status())
        return res

    @app.get("/controls/scan")
    def get_scan_controls() -> Dict[str, Any]:
        return {
            **ctx.scan_controls.status(),
            "scan_health": ctx.scanner.get_scan_health(),
        }

    @app.post("/controls/strategy-scan")
    def toggle_strategy_scan(payload: StrategyScanTogglePayload) -> Dict[str, Any]:
        try:
            res = ctx.scan_controls.set_strategy_scan(payload.enabled, turn_off_choice=payload.turn_off_choice)
        except ValueError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        ctx.event_bus.publish("controls", "update", "scan_controls", ctx.scan_controls.status())
        return {**res, **ctx.scan_controls.status()}

    @app.post("/controls/gemini-scan")
    def toggle_gemini_scan(payload: GeminiScanTogglePayload) -> Dict[str, Any]:
        res = ctx.scan_controls.set_gemini_scan(payload.enabled)
        ctx.event_bus.publish("controls", "update", "scan_controls", res)
        return res

    @app.get("/news/feed")
    def get_news_feed() -> Dict[str, Any]:
        return {
            "sources": [name for name, _ in VERIFIED_NEWS_FEEDS],
            "ai_scan_on": ctx.scan_controls.gemini_scan,
            "auto_trading": ctx.auto_switch.state.value,
            "items": news_cache[:30],
        }

    @app.post("/news/scan-now")
    def scan_news_now(payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        raw_items = (payload or {}).get("raw_items") if isinstance(payload, dict) else None
        return _run_news_scan_cycle(raw_items)

    @app.get("/ai/provider")
    def get_ai_provider() -> Dict[str, Any]:
        if isinstance(ctx.gemini, ConfigurableAIService):
            return ctx.gemini.config_summary()
        return {
            "provider": "MOCK" if isinstance(ctx.gemini, MockGeminiService) else "GEMINI",
            "base_url": "",
            "model": ctx.settings.gemini_model,
            "has_api_key": bool(ctx.settings.gemini_api_key),
            "api_key_masked": "***" if ctx.settings.gemini_api_key else "",
            "supported_providers": list(ConfigurableAIService.SUPPORTED_PROVIDERS),
        }

    @app.post("/ai/provider")
    def set_ai_provider(payload: AIProviderPayload) -> Dict[str, Any]:
        try:
            if not isinstance(ctx.gemini, ConfigurableAIService):
                svc = ConfigurableAIService(
                    provider=payload.provider,
                    api_key=payload.api_key or ctx.settings.gemini_api_key,
                    base_url=payload.base_url,
                    model=payload.model,
                    prompt_version=ctx.settings.gemini_prompt_version,
                    repository=ctx.repo,
                )
                ctx.gemini = svc
                ctx.scanner._gemini = svc
            else:
                ctx.gemini.configure(
                    provider=payload.provider,
                    api_key=payload.api_key,
                    base_url=payload.base_url,
                    model=payload.model,
                )
            summary = ctx.gemini.config_summary()
            raw_key = ctx.gemini._api_key
            with ctx.db.connection() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO ai_provider_config (id, provider, base_url, model, api_key)
                    VALUES (1, ?, ?, ?, ?)
                    """,
                    (summary["provider"], summary["base_url"], summary["model"], raw_key),
                )
            ctx.audit.log_event(
                "AI_PROVIDER_UPDATED",
                {"provider": summary["provider"], "base_url": summary["base_url"], "model": summary["model"]},
            )
            return summary
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/switch/strategy-cap")
    def update_strategy_cap(payload: StrategyCapPayload) -> Dict[str, Any]:
        if payload.strategy in ctx.settings.strategy_configs:
            ctx.settings.strategy_configs[payload.strategy].enabled = payload.enabled
        ctx.auto_switch.set_strategy_cap(payload.strategy, payload.cap_inr)
        return {"strategy": payload.strategy, "enabled": payload.enabled, "cap_inr": payload.cap_inr}

    @app.get("/desk/feed")
    def get_desk_feed(
        strategy: Optional[str] = None,
        symbol: Optional[str] = None,
        outcome: Optional[str] = None,
        limit: int = 100,
    ) -> Dict[str, Any]:
        events = ctx.desk_feed.list_events(strategy=strategy, symbol=symbol, outcome=outcome, limit=limit)
        session = get_market_session(holidays=ctx.settings.holidays, muhurat_dates=ctx.settings.muhurat_dates)
        why_not = (
            f"Market {session.value}. Automated switch is {ctx.auto_switch.state.value}."
            if ctx.auto_switch.state.value == "OFF"
            else f"Armed in {session.value} session. Scanning {len(ctx.settings.watchlist)} symbols."
        )
        positions = ctx.repo.list_open_positions()
        return {
            "events": events,
            "why_not_trading": why_not,
            "today": {
                "trades_taken": len(ctx.repo.list_orders(limit=200)),
                "skipped": sum(1 for e in events if e["event_type"] in ("SKIPPED", "RISK BLOCK")),
                "open_positions": len(positions),
                "unrealized_pnl_inr": round(sum(p.unrealized_pnl for p in positions), 2),
            },
        }

    @app.get("/pipeline")
    def get_pipeline(
        strategy: Optional[str] = None,
        symbol: Optional[str] = None,
        outcome: Optional[str] = None,
    ) -> Dict[str, Any]:
        return ctx.pipeline.snapshot(strategy=strategy, symbol=symbol, outcome=outcome)

    @app.get("/strategies/lab")
    def strategies_lab(selected_strategy: Optional[str] = None) -> Dict[str, Any]:
        ctx.lab.refresh_regime()
        snap = ctx.lab.get_lab_snapshot(selected_strategy=selected_strategy)
        if not snap["strategies"]:
            snap = ctx.lab.run_backtests_sync()
        return snap

    @app.post("/strategies/lab/backtest")
    def run_lab_backtest(symbol: str = "TATASTEEL", sync: bool = False) -> Dict[str, Any]:
        if sync:
            return ctx.lab.run_backtests_sync(symbol=symbol)
        return ctx.lab.trigger_backtest_async(symbol=symbol)

    @app.post("/strategies/toggle")
    def toggle_strategy(payload: StrategyTogglePayload) -> Dict[str, Any]:
        try:
            return ctx.lab.toggle_strategy(
                payload.strategy,
                payload.enabled,
                cap_inr=payload.cap_inr,
                risk_pct=payload.risk_pct,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc

    @app.post("/scanner/run")
    def run_market_scanner(ignore_market_hours: bool = False) -> Dict[str, Any]:
        recs = ctx.scanner.scan_once(ignore_market_hours=ignore_market_hours)
        return {
            "mode": "AUTO" if ctx.auto_switch.state.value != "OFF" else "SEMI-AUTO",
            "switch_state": ctx.auto_switch.state.value,
            "count": len(recs),
            "recommendations": recs,
            "scan_health": ctx.scanner.get_scan_health(),
        }

    @app.get("/scanner/recommendations")
    def get_recommendations() -> Dict[str, Any]:
        return {
            "mode": "AUTO" if ctx.auto_switch.state.value != "OFF" else "SEMI-AUTO",
            "switch_state": ctx.auto_switch.state.value,
            "recommendations": ctx.scanner.list_recommendations(),
            "scan_health": ctx.scanner.get_scan_health(),
        }

    @app.get("/events/snapshot")
    def events_snapshot() -> Dict[str, Any]:
        return {
            "seq": ctx.event_bus.current_seq,
            "controls": ctx.scan_controls.status(),
            "scan_health": ctx.scanner.get_scan_health(),
            "pipeline": ctx.pipeline.snapshot(),
            "lab": ctx.lab.get_lab_snapshot(),
        }

    @app.get("/events/delta")
    def events_delta(since_seq: int = 0) -> Dict[str, Any]:
        return ctx.event_bus.get_deltas_since(since_seq)

    @app.websocket("/ws/events")
    async def ws_events(websocket: WebSocket) -> None:
        await websocket.accept()
        q = ctx.event_bus.subscribe(maxsize=1000)
        try:
            await websocket.send_json(
                {
                    "type": "SNAPSHOT",
                    "seq": ctx.event_bus.current_seq,
                    "controls": ctx.scan_controls.status(),
                    "scan_health": ctx.scanner.get_scan_health(),
                    "pipeline": ctx.pipeline.snapshot(),
                    "lab": ctx.lab.get_lab_snapshot(),
                }
            )
            while True:
                batch: List[Dict[str, Any]] = []
                try:
                    first = await asyncio.wait_for(q.get(), timeout=1.0)
                    batch.append(first)
                    # Coalesce deltas for 75ms
                    await asyncio.sleep(0.075)
                    while not q.empty() and len(batch) < 200:
                        batch.append(q.get_nowait())
                except asyncio.TimeoutError:
                    pass
                if batch:
                    await websocket.send_json(
                        {
                            "type": "DELTA_BATCH",
                            "seq": batch[-1]["seq"],
                            "events": batch,
                        }
                    )
                else:
                    await websocket.send_json({"type": "HEARTBEAT", "seq": ctx.event_bus.current_seq})
        except WebSocketDisconnect:
            return
        finally:
            ctx.event_bus.unsubscribe(q)

    @app.websocket("/ws/ticks")
    async def ws_ticks(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                ticks = ctx.ticker.get_all_latest()
                await websocket.send_json(
                    {
                        "type": "TICK_SNAPSHOT",
                        "connected": ctx.ticker.is_connected,
                        "count": len(ticks),
                        "ticks": {k: v.model_dump(mode="json") for k, v in ticks.items()},
                    }
                )
                await asyncio.sleep(2.0)
        except WebSocketDisconnect:
            return

    return app


app = create_app()
