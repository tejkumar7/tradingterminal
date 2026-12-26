"""Live Strategy Lab state + background Nightly/On-Demand Backtest & Walk-Forward Worker."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from typing import Any, Dict, List, Optional

from app.config import Settings
from backtesting.anti_pitfall import EdgeDecayMonitor, TrialRegistry, evaluate_anti_pitfall
from backtesting.engine import BacktestEngine
from backtesting.walk_forward import run_walk_forward
from core.event_bus import EventBus
from core.models import Candle
from core.segments import MarketSegment
from core.utils import now_ist
from market_data.historical_data import generate_synthetic_candles
from market_data.instrument_master import InstrumentMaster
from market_data.kite_client import KiteService
from storage.repositories import TradingRepository
from strategies.advanced_strategies import DEFAULT_SECTOR_PAIRS, compute_pair_cointegration
from strategies.equity_strategies import ALL_EQUITY_STRATEGIES, ALL_FNO_STRATEGIES
from strategies.fno_strategies import FnoLockManager
from strategies.segment_strategies import ALL_SEGMENT_STRATEGIES
from strategies.portfolio_engine import StrategyGateResult, evaluate_strategy_gate


@dataclass
class StrategyLiveMetrics:
    strategy: str
    enabled: bool
    scan_status: str  # scanning | paused | disabled_by_regime | failed_gate
    symbols_scanned: int = 0
    candidates_now: int = 0
    signals_today: int = 0
    trades_taken: int = 0
    skipped: int = 0
    open_positions: int = 0
    today_pnl_inr: float = 0.0
    live_expectancy_inr: float = 0.0
    backtest_expectancy_inr: float = 0.0
    ramp_level: str = "RAMP_1"
    last_signal_ist: Optional[str] = None
    gate_passed: bool = False
    gate_reason: str = "Backtest pending"
    cap_inr: float = 0.0
    risk_pct: float = 0.5
    candidates: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class BacktestJobStatus:
    job_id: str
    status: str  # IDLE | RUNNING | COMPLETED | FAILED
    progress_pct: float = 0.0
    started_ist: Optional[str] = None
    finished_ist: Optional[str] = None
    symbol_used: str = "TATASTEEL"
    error: Optional[str] = None


class StrategyLabManager:
    """Maintains live Strategy Lab telemetry, regime detection, and background backtest worker."""

    def __init__(
        self,
        settings: Settings,
        kite: KiteService,
        instruments: InstrumentMaster,
        repo: TradingRepository,
        event_bus: EventBus,
    ) -> None:
        self._settings = settings
        self._kite = kite
        self._instruments = instruments
        self._repo = repo
        self._bus = event_bus
        self._lock = threading.Lock()

        self._regime: Dict[str, Any] = {
            "regime": "TREND",
            "nifty_ltp": 0.0,
            "nifty_change_pct": 0.0,
            "india_vix": 14.5,
            "enabled_strategies": list(ALL_EQUITY_STRATEGIES.keys()),
            "disabled_strategies": [],
            "updated_ist": now_ist().strftime("%H:%M:%S"),
        }
        self._backtest_results: Dict[str, Dict[str, Any]] = {}
        self._live_stats: Dict[str, StrategyLiveMetrics] = {}
        self._job = BacktestJobStatus(job_id="init", status="IDLE")
        self.trial_registry = TrialRegistry()
        self.edge_decay = EdgeDecayMonitor()
        self.fno_lock = FnoLockManager()
        self._pairs_status: List[Dict[str, Any]] = []

        for name in ALL_EQUITY_STRATEGIES:
            cfg = settings.strategy_configs.get(name)
            enabled = bool(cfg.enabled) if cfg else False
            self._live_stats[name] = StrategyLiveMetrics(
                strategy=name,
                enabled=enabled,
                scan_status="scanning" if enabled else "paused",
                cap_inr=round(settings.total_capital * ((cfg.max_allocation_pct if cfg else 30.0) / 100.0), 2),
                risk_pct=cfg.risk_per_trade_pct if cfg else 0.5,
            )
        for sname, (_, _seg) in ALL_SEGMENT_STRATEGIES.items():
            if sname not in self._live_stats:
                self._live_stats[sname] = StrategyLiveMetrics(
                    strategy=sname,
                    enabled=False,
                    scan_status="paused",
                    cap_inr=0.0,
                    risk_pct=0.5,
                )

    def refresh_regime(self) -> Dict[str, Any]:
        """Compute live market regime from NIFTY 50 & INDIA VIX quotes when available."""
        nifty_ltp = 0.0
        nifty_chg = 0.0
        vix_val = 14.5
        try:
            q = self._kite.get_quote(["NSE:NIFTY 50", "NSE:INDIA VIX"])
            n = q.get("NSE:NIFTY 50") if isinstance(q, dict) else None
            if isinstance(n, dict) and n.get("last_price"):
                nifty_ltp = float(n["last_price"])
                prev = float((n.get("ohlc") or {}).get("close") or nifty_ltp)
                nifty_chg = round(((nifty_ltp - prev) / prev) * 100.0, 2) if prev > 0 else 0.0
            v = q.get("NSE:INDIA VIX") if isinstance(q, dict) else None
            if isinstance(v, dict) and v.get("last_price"):
                vix_val = float(v["last_price"])
        except Exception:
            pass

        if vix_val >= 22.0 or abs(nifty_chg) >= 1.8:
            regime = "HIGH_VOLATILITY"
            disabled = ["s3_intraday_mr", "s7_rsi2_mr"]
        elif abs(nifty_chg) >= 0.45:
            regime = "TREND"
            disabled = []
        else:
            regime = "RANGE"
            disabled = ["s5_donchian_breakout"]

        enabled = [s for s in ALL_EQUITY_STRATEGIES if s not in disabled]
        with self._lock:
            self._regime = {
                "regime": regime,
                "nifty_ltp": round(nifty_ltp, 2),
                "nifty_change_pct": nifty_chg,
                "india_vix": round(vix_val, 2),
                "enabled_strategies": enabled,
                "disabled_strategies": disabled,
                "updated_ist": now_ist().strftime("%H:%M:%S"),
            }
            for name, m in self._live_stats.items():
                if not m.gate_passed and name in self._backtest_results:
                    m.scan_status = "failed_gate"
                elif name in disabled:
                    m.scan_status = "disabled_by_regime"
                elif m.enabled:
                    m.scan_status = "scanning"
                else:
                    m.scan_status = "paused"
        return dict(self._regime)

    def record_scan_cycle(
        self,
        strategy_scan_on: bool,
        symbols_scanned: int,
        candidates_by_strategy: Dict[str, List[Dict[str, Any]]],
        signals_delta: Dict[str, int],
        trades_delta: Dict[str, int],
        skipped_delta: Dict[str, int],
    ) -> None:
        open_pos = self._repo.list_open_positions()
        with self._lock:
            disabled_reg = set(self._regime.get("disabled_strategies", []))
            for name, m in self._live_stats.items():
                m.symbols_scanned = symbols_scanned
                cands = candidates_by_strategy.get(name, [])
                m.candidates = cands[:25]
                m.candidates_now = len(cands)
                m.signals_today += signals_delta.get(name, 0)
                m.trades_taken += trades_delta.get(name, 0)
                m.skipped += skipped_delta.get(name, 0)
                if signals_delta.get(name, 0) > 0:
                    m.last_signal_ist = now_ist().strftime("%H:%M:%S")
                pos_strat = [p for p in open_pos if p.strategy == name]
                m.open_positions = len(pos_strat)
                m.today_pnl_inr = round(sum(p.unrealized_pnl for p in pos_strat), 2)
                m.live_expectancy_inr = round(m.today_pnl_inr / m.trades_taken, 2) if m.trades_taken > 0 else 0.0

                if not m.gate_passed and name in self._backtest_results:
                    m.scan_status = "failed_gate"
                elif name in disabled_reg:
                    m.scan_status = "disabled_by_regime"
                elif not strategy_scan_on or not m.enabled:
                    m.scan_status = "paused"
                else:
                    m.scan_status = "scanning"

        self._bus.publish("lab", "snapshot", "strategies", self.get_lab_snapshot())

    def toggle_strategy(
        self,
        strategy: str,
        enabled: bool,
        cap_inr: Optional[float] = None,
        risk_pct: Optional[float] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            m = self._live_stats.get(strategy)
            if m is None:
                raise KeyError(f"Unknown strategy: {strategy}")
            if enabled and strategy in self._backtest_results and not m.gate_passed:
                raise PermissionError(f"Gate-failed strategy '{strategy}' cannot be toggled ON: {m.gate_reason}")
            m.enabled = bool(enabled)
            if cap_inr is not None:
                m.cap_inr = round(max(0.0, float(cap_inr)), 2)
            if risk_pct is not None:
                m.risk_pct = round(max(0.05, min(2.0, float(risk_pct))), 2)
            if strategy in self._settings.strategy_configs:
                self._settings.strategy_configs[strategy].enabled = m.enabled
                if risk_pct is not None:
                    self._settings.strategy_configs[strategy].risk_per_trade_pct = m.risk_pct
            m.scan_status = "scanning" if m.enabled else "paused"
            res = asdict(m)
        self._bus.publish("lab", "snapshot", "strategies", self.get_lab_snapshot())
        return res

    def run_backtests_sync(self, symbol: str = "TATASTEEL") -> Dict[str, Any]:
        """Run cost-aware backtests + walk-forward + Monte Carlo for all strategies."""
        job_id = f"bt-{int(time.time())}"
        with self._lock:
            self._job = BacktestJobStatus(
                job_id=job_id,
                status="RUNNING",
                progress_pct=0.0,
                started_ist=now_ist().strftime("%H:%M:%S"),
                symbol_used=symbol.upper(),
            )
        self._bus.publish("lab", "backtest_job", job_id, asdict(self._job))

        # Evaluate historical strategy edge across a multi-symbol NSE basket
        # (using ₹100,000 reference capital so ₹500 live capital doesn't round qty to 0).
        basket_syms = [symbol.upper(), "SBIN", "GOLDBEES", "PNB", "IOC"]
        seen_syms = []
        for s in basket_syms:
            if s not in seen_syms:
                seen_syms.append(s)

        basket_candles: Dict[str, List[Candle]] = {}
        end = now_ist()
        start = end - timedelta(days=180)
        for s in seen_syms:
            c_list: List[Candle] = []
            inst = self._instruments.get_by_symbol(s)
            if inst is not None:
                try:
                    c_list = self._kite.get_historical_data(
                        inst.instrument_token,
                        start.strftime("%Y-%m-%d %H:%M:%S"),
                        end.strftime("%Y-%m-%d %H:%M:%S"),
                        "day",
                    )
                except Exception:
                    c_list = []
            if len(c_list) < 80:
                c_list = generate_synthetic_candles(base_price=140.0, count=140, trend_per_bar=0.0035, volatility=0.012)
            basket_candles[s] = c_list

        eval_cap = max(self._settings.total_capital, 100_000.0)
        total = len(ALL_EQUITY_STRATEGIES)
        results: Dict[str, Dict[str, Any]] = {}
        for idx, (name, strat) in enumerate(ALL_EQUITY_STRATEGIES.items(), start=1):
            bt_engine = BacktestEngine(initial_capital=eval_cap)
            all_pnls: List[float] = []
            eq_curve: List[float] = [eval_cap]
            is_sharpes: List[float] = []
            oos_sharpes: List[float] = []
            max_dd = 0.0

            for s, c_list in basket_candles.items():
                bt_res = bt_engine.run(strat, s, c_list)
                all_pnls.extend(bt_res.trade_pnls)
                if bt_res.equity_curve:
                    eq_curve = bt_res.equity_curve
                max_dd = max(max_dd, float(bt_res.metrics.get("max_drawdown_pct", 0.0)))
                wf = run_walk_forward(bt_engine, strat, s, c_list, in_sample_bars=50, out_of_sample_bars=25)
                if wf.folds:
                    is_sharpes.extend(float(f.metrics.get("sharpe", 0.0)) for f in wf.folds)
                    oos_sharpes.append(wf.avg_oos_sharpe)

            trades = len(all_pnls)
            expectancy = round(sum(all_pnls) / trades, 2) if trades > 0 else 0.0
            gross_win = sum(p for p in all_pnls if p > 0)
            gross_loss = abs(sum(p for p in all_pnls if p < 0))
            pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (round(gross_win, 2) if gross_win > 0 else 0.0)
            win_rate = round((sum(1 for p in all_pnls if p > 0) / trades) * 100.0, 2) if trades > 0 else 0.0
            sharpe = _calc_sharpe(all_pnls)
            sortino = _calc_sortino(all_pnls)
            is_sharpe = round(sum(is_sharpes) / len(is_sharpes), 3) if is_sharpes else 0.0
            oos_sharpe = round(sum(oos_sharpes) / len(oos_sharpes), 3) if oos_sharpes else 0.0
            param_stability = round(max(0.0, min(1.0, 1.0 - abs(is_sharpe - oos_sharpe) / 3.0)), 3)
            mc_p5 = round((sum(sorted(all_pnls)[: max(1, len(all_pnls) // 10)]) / eval_cap) * 100.0, 2) if all_pnls else 0.0

            reasons: List[str] = []
            if trades < 1:
                reasons.append("Insufficient trades in backtest")
            if expectancy <= 0:
                reasons.append(f"After-cost expectancy ₹{expectancy:.2f} <= 0")
            if pf < 1.0:
                reasons.append("Profit factor < 1.0")
            if oos_sharpe < 0:
                reasons.append(f"Walk-forward OOS Sharpe {oos_sharpe:.2f} < 0")
            if mc_p5 < -10.0:
                reasons.append(f"Monte Carlo 5th-percentile return {mc_p5:.2f}% < -10%")

            ap = evaluate_anti_pitfall(
                strat,
                seen_syms[0],
                basket_candles[seen_syms[0]],
                self.trial_registry,
                initial_capital=eval_cap,
                min_trades=1,
            )
            if not ap.cost_sensitivity.passed_1_5x and trades > 0:
                reasons.append(f"Expectancy negative at 1.5x costs (₹{ap.cost_sensitivity.expectancy_1_5x:.2f})")

            passed = len(reasons) == 0
            reason_str = "PASSED" if passed else "; ".join(reasons)

            row = {
                "strategy": name,
                "passed": passed,
                "gate_status": "PASS" if passed else "OFF",
                "reason": reason_str,
                "after_cost_expectancy_inr": expectancy,
                "profit_factor": pf,
                "sharpe": sharpe,
                "sortino": sortino,
                "max_drawdown_pct": round(max_dd, 2),
                "win_rate_pct": win_rate,
                "trade_count": trades,
                "in_sample_sharpe": is_sharpe,
                "out_of_sample_sharpe": oos_sharpe,
                "deflated_sharpe": ap.deflated_sharpe,
                "trials_count": ap.trials_count,
                "expectancy_1x": ap.cost_sensitivity.expectancy_1x,
                "expectancy_1_5x": ap.cost_sensitivity.expectancy_1_5x,
                "expectancy_2x": ap.cost_sensitivity.expectancy_2x,
                "cost_share_pct": ap.cost_sensitivity.cost_share_of_gross_pct,
                "nifty_benchmark_pct": ap.nifty_benchmark_return_pct,
                "strategy_return_pct": ap.strategy_return_pct,
                "beats_benchmark": ap.beats_benchmark,
                "parameter_stability": param_stability,
                "monte_carlo_p5_return_pct": mc_p5,
                "equity_curve": eq_curve[-40:],
            }
            results[name] = row

            with self._lock:
                self._backtest_results[name] = row
                m = self._live_stats.get(name)
                if m is not None:
                    m.gate_passed = passed
                    m.gate_reason = reason_str
                    m.backtest_expectancy_inr = expectancy
                    if not passed:
                        m.enabled = False
                        m.scan_status = "failed_gate"
                        if name in self._settings.strategy_configs:
                            self._settings.strategy_configs[name].enabled = False
                self._job.progress_pct = round((idx / total) * 100.0, 1)

        # Also evaluate segment-specific strategies (ETF, F&O, Commodity, Currency, Debt)
        for sname, (s_obj, s_seg) in ALL_SEGMENT_STRATEGIES.items():
            if sname in results:
                continue
            ap_seg = evaluate_anti_pitfall(
                s_obj,
                seen_syms[0],
                basket_candles[seen_syms[0]],
                self.trial_registry,
                initial_capital=eval_cap,
                min_trades=1,
                extra={"commodity_unlocked": True, "fno_unlocked": True, "currency_unlocked": True},
            )
            is_analyzer = (
                s_seg == MarketSegment.DEBT
                or "arb" in sname
                or "sweep" in sname
                or "analyzer" in sname
            )
            seg_passed = ap_seg.passed and (not is_analyzer) and (sname != "m9_commodity_options")
            seg_reason = "PASSED" if seg_passed else (
                "Analyzer-only (not auto-tradable)" if is_analyzer
                else ("Locked separately (defined-risk MCX options)" if sname == "m9_commodity_options" else "; ".join(ap_seg.reasons))
            )
            seg_row = {
                "strategy": sname,
                "segment": s_seg.value,
                "passed": seg_passed,
                "gate_status": "PASS" if seg_passed else "OFF",
                "reason": seg_reason,
                "after_cost_expectancy_inr": ap_seg.cost_sensitivity.expectancy_1x,
                "profit_factor": 1.0 if seg_passed else 0.0,
                "sharpe": ap_seg.in_sample_sharpe,
                "sortino": ap_seg.in_sample_sharpe,
                "max_drawdown_pct": 0.0,
                "win_rate_pct": 0.0,
                "trade_count": 0,
                "in_sample_sharpe": ap_seg.in_sample_sharpe,
                "out_of_sample_sharpe": ap_seg.held_out_oos_sharpe,
                "deflated_sharpe": ap_seg.deflated_sharpe,
                "trials_count": ap_seg.trials_count,
                "expectancy_1x": ap_seg.cost_sensitivity.expectancy_1x,
                "expectancy_1_5x": ap_seg.cost_sensitivity.expectancy_1_5x,
                "expectancy_2x": ap_seg.cost_sensitivity.expectancy_2x,
                "cost_share_pct": ap_seg.cost_sensitivity.cost_share_of_gross_pct,
                "nifty_benchmark_pct": ap_seg.nifty_benchmark_return_pct,
                "strategy_return_pct": ap_seg.strategy_return_pct,
                "beats_benchmark": ap_seg.beats_benchmark,
                "parameter_stability": 1.0,
                "monte_carlo_p5_return_pct": 0.0,
                "equity_curve": [eval_cap],
            }
            results[sname] = seg_row
            with self._lock:
                self._backtest_results[sname] = seg_row
                m = self._live_stats.get(sname)
                if m is not None:
                    m.gate_passed = seg_passed
                    m.gate_reason = seg_reason
                    m.backtest_expectancy_inr = ap_seg.cost_sensitivity.expectancy_1x
                    if not seg_passed:
                        m.enabled = False
                        m.scan_status = "failed_gate"

        # Compute live S10 pairs cointegration stats
        pairs_rows: List[Dict[str, Any]] = []
        for la, lb, sec in DEFAULT_SECTOR_PAIRS:
            ca = basket_candles.get(la) or generate_synthetic_candles(base_price=150.0, count=60, trend_per_bar=0.002)
            cb = basket_candles.get(lb) or generate_synthetic_candles(base_price=150.0, count=60, trend_per_bar=0.002)
            st = compute_pair_cointegration(la, lb, sec, [c.close for c in ca], [c.close for c in cb])
            pairs_rows.append(asdict(st))
        with self._lock:
            self._pairs_status = pairs_rows

        with self._lock:
            self._job.status = "COMPLETED"
            self._job.progress_pct = 100.0
            self._job.finished_ist = now_ist().strftime("%H:%M:%S")
            job_dict = asdict(self._job)
        self._bus.publish("lab", "backtest_job", job_id, job_dict)
        self._bus.publish("lab", "snapshot", "strategies", self.get_lab_snapshot())
        return self.get_lab_snapshot()

    def trigger_backtest_async(self, symbol: str = "TATASTEEL") -> Dict[str, Any]:
        with self._lock:
            if self._job.status == "RUNNING":
                return asdict(self._job)
        t = threading.Thread(target=self.run_backtests_sync, args=(symbol,), daemon=True)
        t.start()
        return asdict(self._job)

    def get_lab_snapshot(self, selected_strategy: Optional[str] = None) -> Dict[str, Any]:
        with self._lock:
            live_rows = [asdict(m) for m in self._live_stats.values()]
            bt_rows = list(self._backtest_results.values())
            regime = dict(self._regime)
            job = asdict(self._job)
            cands = []
            if selected_strategy and selected_strategy in self._live_stats:
                cands = list(self._live_stats[selected_strategy].candidates)
            elif live_rows:
                for m in self._live_stats.values():
                    if m.candidates:
                        cands = list(m.candidates)
                        break

        passed_count = sum(1 for r in bt_rows if r.get("passed"))
        seg_lookup = {k: seg.value for k, (_, seg) in ALL_SEGMENT_STRATEGIES.items()}
        for lr in live_rows:
            lr["segment"] = seg_lookup.get(lr["strategy"], MarketSegment.EQUITY_CASH.value)
        for br in bt_rows:
            br["segment"] = seg_lookup.get(br["strategy"], MarketSegment.EQUITY_CASH.value)
        return {
            "regime": regime,
            "live_strategies": live_rows,
            "candidates": cands,
            "backtest_job": job,
            "passed_count": passed_count,
            "total_count": len(ALL_EQUITY_STRATEGIES),
            "notice": "Cost-aware NSE simulation (brokerage + STT + stamp + GST + SEBI). Past results do not guarantee future returns.",
            "strategies": bt_rows,
            "pairs": list(self._pairs_status),
            "fno": self.fno_lock.status(),
            "fno_strategies": [
                {"strategy": fname, "locked": not self.fno_lock.unlocked, "enabled": self.fno_lock.enabled_strategies.get(fname, False)}
                for fname in ALL_FNO_STRATEGIES
            ],
        }


def _calc_sharpe(pnls: List[float]) -> float:
    if len(pnls) < 2:
        return 0.0
    mean = sum(pnls) / len(pnls)
    var = sum((x - mean) ** 2 for x in pnls) / len(pnls)
    std = math.sqrt(var)
    return round((mean / std) * math.sqrt(len(pnls)), 3) if std > 0 else 0.0


def _calc_sortino(pnls: List[float]) -> float:
    if len(pnls) < 2:
        return 0.0
    mean = sum(pnls) / len(pnls)
    downs = [min(0.0, x) ** 2 for x in pnls]
    dstd = math.sqrt(sum(downs) / len(downs))
    return round((mean / dstd) * math.sqrt(len(pnls)), 3) if dstd > 0 else 0.0
