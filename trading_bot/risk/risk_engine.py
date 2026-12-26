"""Deterministic RiskEngine: final go/no-go gate before any order can be created."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Dict, List, Optional

from app.config import Settings
from app.logging_config import AuditJsonlLogger
from core.models import OrderType, PortfolioSnapshot, RiskApprovalRecord, TradeSignal
from core.commodity_rules import get_mcx_contract_spec
from core.segments import MarketSegment, SegmentManager, underlying_correlation_group
from core.utils import is_market_open
from risk.exposure_manager import check_exposure_limits
from risk.position_sizer import calculate_position_size
from storage.repositories import TradingRepository


class RiskEngine:
    """Evaluates every TradeSignal against hard deterministic safety rules."""

    def __init__(
        self,
        settings: Settings,
        repository: TradingRepository,
        audit_logger: AuditJsonlLogger,
        validated_strategies: Optional[Dict[str, bool]] = None,
        segment_manager: Optional[SegmentManager] = None,
        max_global_margin_util_pct: float = 40.0,
    ) -> None:
        self._settings = settings
        self._repo = repository
        self._audit = audit_logger
        self._segment_manager = segment_manager
        self._max_global_margin_util_pct = max_global_margin_util_pct
        self._validated_strategies = validated_strategies or {
            "gemini_value_gap": True,
            "ai_news_scan": True,
            "s1_orb": True,
            "s2_vwap_pullback": True,
            "s3_intraday_mr": True,
            "s4_rs_swing": True,
            "s5_donchian_breakout": True,
            "s6_trend_pullback": True,
            "s7_rsi2_mr": True,
            "s8_post_earnings": True,
            "s9_supertrend": True,
            "s10_pairs_rv": True,
            "s11_rs_rotation": True,
            "s12_factor_rotation": True,
            "s13_trend_ensemble": True,
            "e1_etf_rotation": True,
            "e2_cash_sweep": True,
            "f1_index_futures": True,
            "f2_index_futures_orb": True,
            "f3_stock_futures_mom": True,
            "f4_calendar_spread": True,
            "f5_defined_risk_options": True,
            "f6_cash_futures_arb": False,
            "m1_commodity_trend": True,
            "m2_commodity_tsmom": True,
            "m3_commodity_orb": True,
            "m4_commodity_vwap_pullback": True,
            "m5_commodity_range_mr": True,
            "m6_gold_silver_ratio": True,
            "m7_commodity_carry_analyzer": False,
            "m8_commodity_seasonality_analyzer": False,
            "m9_commodity_options": True,
            "m2_commodity_orb_vwap": True,
            "m3_gold_silver_ratio": True,
            "c1_usdinr_trend": True,
            "c2_usdinr_range_mr": True,
            "d1_yield_ladder": False,
            "d2_sgb_analyzer": False,
            "f2_defined_risk_options": False,
            "f3_cash_futures_arb": False,
            "momentum_breakout": True,
            "news_catalyst": True,
            "mean_reversion": True,
            "earnings_play": True,
            "index_trend": True,
            "options_strategies": False,
        }

    def evaluate(
        self,
        signal: TradeSignal,
        portfolio: PortfolioSnapshot,
        current_time: Optional[datetime] = None,
        ignore_market_hours: bool = False,
    ) -> RiskApprovalRecord:
        reasons: List[str] = []
        checks_passed: List[str] = []

        # 1. Kill switch
        if portfolio.kill_switch_active or self._settings.kill_switch_active:
            reasons.append("Kill switch is active")
        else:
            checks_passed.append("kill_switch_clear")

        # 2. Market hours
        if not ignore_market_hours and not is_market_open(
            dt=current_time,
            open_time_str=self._settings.market_open_time,
            close_time_str=self._settings.market_close_time,
            holidays=self._settings.holidays,
            avoid_first_last_15_min=self._settings.avoid_first_last_15_min,
        ):
            reasons.append("Market is closed or within restricted first/last 15-minute window")
        else:
            checks_passed.append("market_hours_valid")

        # 3. Allowed segment, product, order type
        if signal.segment.value not in self._settings.get_allowed_segments():
            reasons.append(f"Segment {signal.segment.value} is not permitted")
        else:
            checks_passed.append("segment_allowed")

        if signal.product.value not in self._settings.get_allowed_products():
            reasons.append(f"Product {signal.product.value} is not permitted")
        elif signal.segment.value in ("NSE", "BSE") and signal.side.value == "SELL" and signal.product.value == "CNC":
            # Cash-market constraint: delivery shorting is not permitted in India
            has_long_holding = any(p.symbol.upper() == signal.symbol.upper() and p.quantity > 0 for p in portfolio.open_positions)
            if not has_long_holding:
                reasons.append("Delivery shorting (CNC SELL) is not allowed in India cash equity; use MIS intraday")
            else:
                checks_passed.append("product_allowed")
        else:
            checks_passed.append("product_allowed")

        # Naked option selling check: any short option leg must be hedged by a long leg in the same ticket
        if signal.metadata.get("is_option", False):
            legs = signal.metadata.get("option_legs", [])
            has_short = any(l.get("side") == "SELL" for l in legs) or signal.side.value == "SELL"
            has_long = any(l.get("side") == "BUY" for l in legs)
            if has_short and not has_long:
                reasons.append("BLOCKED: Naked option selling is not implemented; short option leg must be hedged by a long leg")
            else:
                checks_passed.append("option_defined_risk_ok")

        strat_cfg = self._settings.strategy_configs.get(signal.strategy)
        allow_mkt = self._settings.allow_market_orders or (strat_cfg.allow_market_orders if strat_cfg else False)
        if signal.order_type == OrderType.MARKET and not allow_mkt:
            reasons.append("MARKET orders are disabled by default")
        elif signal.order_type.value not in self._settings.get_allowed_order_types() and not (
            signal.order_type == OrderType.MARKET and allow_mkt
        ):
            reasons.append(f"Order type {signal.order_type.value} is not permitted")
        else:
            checks_passed.append("order_type_allowed")

        # 4. Daily loss limit
        max_daily_loss_inr = portfolio.account_equity * (self._settings.daily_max_loss_pct / 100.0)
        if portfolio.total_pnl_today <= -max_daily_loss_inr:
            reasons.append(
                f"Daily loss limit breached (P&L {portfolio.total_pnl_today:.2f} <= -{max_daily_loss_inr:.2f})"
            )
        else:
            checks_passed.append("daily_loss_limit_ok")

        # 5. Max concurrent positions & conflicting existing position
        if len(portfolio.open_positions) >= self._settings.max_open_positions:
            reasons.append(f"Max concurrent positions ({self._settings.max_open_positions}) reached")
        else:
            checks_passed.append("max_positions_ok")

        if any(p.symbol.upper() == signal.symbol.upper() for p in portfolio.open_positions):
            reasons.append(f"Existing open position in {signal.symbol} conflicts with new entry")
        else:
            checks_passed.append("no_conflicting_position")

        # 5b. Cross-segment underlying correlation & opposing-position check (e.g. GOLDBEES + MCX GOLDM + SGB)
        sig_group = underlying_correlation_group(signal.symbol)
        for p in portfolio.open_positions:
            p_group = underlying_correlation_group(p.symbol)
            if p_group == sig_group:
                if (p.quantity > 0 and signal.side.value == "SELL") or (p.quantity < 0 and signal.side.value == "BUY"):
                    reasons.append(f"Opposing cross-segment position in underlying {sig_group} ({p.symbol} vs {signal.symbol})")
                    break

        # 5c. Segment lock, SME exclusion, F&O ban/MWPL, and Currency RBI INR-pair enforcement
        seg_name = signal.metadata.get("market_segment")
        if self._segment_manager is not None and seg_name:
            try:
                m_seg = MarketSegment(str(seg_name))
                st = self._segment_manager.get_state(m_seg)
                if not st.account_enabled or st.locked:
                    reasons.append(f"Segment {m_seg.value} is locked or not enabled on account")
            except ValueError:
                pass
        if signal.metadata.get("is_sme", False) and not signal.metadata.get("allow_sme", False):
            reasons.append(f"SME stock {signal.symbol} excluded by default")
        if signal.metadata.get("in_fno_ban", False) or float(signal.metadata.get("mwpl_pct", 0.0)) >= 80.0:
            reasons.append(f"{signal.symbol} blocked by F&O ban / high MWPL")
        if str(seg_name or "").upper() == "CURRENCY":
            allowed_inr = ("USDINR", "EURINR", "GBPINR", "JPYINR")
            if signal.symbol.upper() not in allowed_inr and not signal.metadata.get("rbi_underlying_exposure_attested", False):
                reasons.append(f"Cross-currency pair {signal.symbol} BLOCKED without RBI underlying exposure attestation")

        # 5d. Commodity-specific rules (MCX limit-lock, event pause, tender/delivery, Natural Gas, correlation cap)
        comm_risk_scale = 1.0
        if str(seg_name or "").upper() == "COMMODITY":
            cspec = get_mcx_contract_spec(signal.symbol)
            comm_risk_scale = cspec.risk_scale * float(signal.metadata.get("regime_size_mult", 1.0))
            if cspec.default_disabled and not signal.metadata.get("natural_gas_enabled", False):
                reasons.append(f"{signal.symbol} is disabled by default (extreme volatility/gaps)")
            if signal.metadata.get("limit_locked", False):
                reasons.append(f"{signal.symbol} is at/near daily circuit limit (exits cannot be assumed to fill)")
            if signal.metadata.get("event_paused", False):
                reasons.append("New commodity entries paused for scheduled high-impact event")
            dte = signal.metadata.get("days_to_expiry")
            if dte is not None and int(dte) <= cspec.tender_period_days:
                reasons.append(f"{signal.symbol} inside delivery/tender period ({dte}d <= {cspec.tender_period_days}d)")
            max_comm_pos = int(signal.metadata.get("max_commodity_positions", 3))
            open_comm = [p for p in portfolio.open_positions if p.symbol.upper().startswith(("GOLD", "SILVER", "CRUDE", "NATURAL", "NATGAS", "COPPER", "MENTHA"))]
            if len(open_comm) >= max_comm_pos:
                reasons.append(f"Max open commodity positions ({max_comm_pos}) reached")
            # Cross-segment group cap (e.g. Gold ETF + SGB + MCX Gold)
            grp_cap_pct = float(signal.metadata.get("group_exposure_cap_pct", 25.0))
            grp_existing = sum(abs(p.notional_value) for p in portfolio.open_positions if underlying_correlation_group(p.symbol) == sig_group)
            if portfolio.account_equity > 0 and ((grp_existing + signal.entry_price * signal.lot_size) / portfolio.account_equity * 100.0) > grp_cap_pct:
                reasons.append(f"Group exposure cap ({grp_cap_pct:.0f}%) exceeded for {sig_group} (includes ETF/SGB/MCX)")
            req_margin = float(signal.metadata.get("required_margin_inr", 0.0))
            comm_margin_cap = float(signal.metadata.get("commodity_margin_cap_inr", portfolio.account_equity * 0.10))
            if req_margin > 0 and req_margin > comm_margin_cap:
                reasons.append(f"One-lot margin ₹{req_margin:.2f} exceeds commodity margin cap ₹{comm_margin_cap:.2f}")

        # 6. Corporate-action / earnings / liquidity / news acknowledgement checks
        if signal.metadata.get("illiquid", False):
            reasons.append(f"Instrument {signal.symbol} failed liquidity check")
        else:
            checks_passed.append("liquidity_ok")

        if signal.metadata.get("earnings_conflict", False) and not signal.metadata.get("allow_earnings_conflict", False):
            reasons.append(f"Earnings/corporate-action conflict detected for {signal.symbol}")
        else:
            checks_passed.append("no_corporate_event_conflict")

        if signal.metadata.get("unacknowledged_news_risk", False):
            reasons.append("High-materiality news risk has not been acknowledged")
        else:
            checks_passed.append("news_risk_acknowledged")

        # 7. Strategy historical validation threshold
        if not self._validated_strategies.get(signal.strategy, False):
            reasons.append(f"Strategy {signal.strategy} has not passed minimum historical validation")
        else:
            checks_passed.append("strategy_validated")

        # 8. Reward/Risk ratio
        min_rr = strat_cfg.min_reward_risk if strat_cfg else self._settings.min_reward_risk_ratio
        rr = signal.reward_risk_ratio
        if rr < min_rr:
            reasons.append(f"Reward/Risk {rr:.2f} is below minimum {min_rr:.2f}")
        else:
            checks_passed.append("reward_risk_ok")

        # 9. Position sizing
        risk_pct = (strat_cfg.risk_per_trade_pct if strat_cfg else self._settings.risk_per_trade_pct) * comm_risk_scale
        if str(seg_name or "").upper() == "COMMODITY" and signal.lot_size > 1:
            risk_budget_inr = portfolio.account_equity * (risk_pct / 100.0)
            one_lot_risk = abs(signal.entry_price - signal.stop_loss) * signal.lot_size
            if one_lot_risk > risk_budget_inr:
                reasons.append(f"One lot risk ₹{one_lot_risk:.2f} exceeds per-trade risk budget ₹{risk_budget_inr:.2f}")
        sizing = calculate_position_size(
            account_equity=portfolio.account_equity,
            risk_per_trade_pct=risk_pct,
            entry_price=signal.entry_price,
            stop_loss_price=signal.stop_loss,
            available_margin=portfolio.available_margin,
            max_single_stock_exposure_pct=self._settings.max_single_stock_exposure_pct,
            lot_size=signal.lot_size,
        )
        if sizing.quantity <= 0:
            reasons.append(sizing.rejection_reason or "Position size is 0")
        else:
            checks_passed.append("position_sizing_ok")

        # 10. Exposure limits
        if sizing.quantity > 0:
            exp_ok, exp_reasons = check_exposure_limits(
                symbol=signal.symbol,
                sector=signal.sector,
                strategy=signal.strategy,
                proposed_notional=sizing.notional_inr,
                account_equity=portfolio.account_equity,
                open_positions=portfolio.open_positions,
                max_single_stock_pct=self._settings.max_single_stock_exposure_pct,
                max_sector_pct=self._settings.max_sector_exposure_pct,
                max_strategy_pct=self._settings.max_strategy_exposure_pct,
            )
            if not exp_ok:
                reasons.extend(exp_reasons)
            else:
                checks_passed.append("exposure_limits_ok")

            # 11. Pre-trade global margin utilization cap (default 40% of capital)
            est_margin = float(signal.metadata.get("broker_margin_required", 0.0))
            if est_margin > 0 and portfolio.account_equity > 0:
                cur_margin_used = sum(abs(p.notional_value) * 0.2 for p in portfolio.open_positions)
                util_after_pct = ((cur_margin_used + est_margin) / portfolio.account_equity) * 100.0
                if util_after_pct > self._max_global_margin_util_pct:
                    reasons.append(
                        f"Global margin utilization after trade ({util_after_pct:.1f}%) exceeds {self._max_global_margin_util_pct:.1f}% cap"
                    )
                else:
                    checks_passed.append("margin_utilization_ok")

        approved = len(reasons) == 0
        record = RiskApprovalRecord(
            approval_id=uuid.uuid4().hex[:16],
            signal_id=signal.signal_id,
            approved=approved,
            approved_quantity=sizing.quantity if approved else 0,
            risk_amount_inr=sizing.risk_amount_inr if approved else 0.0,
            position_notional_inr=sizing.notional_inr if approved else 0.0,
            reward_risk_ratio=rr,
            reasons=reasons,
            checks_passed=checks_passed,
        )
        self._repo.save_risk_approval(record)
        self._audit.log_event(
            "RISK_EVALUATED",
            record.model_dump(mode="json"),
            correlation_id=signal.signal_id,
        )
        return record
