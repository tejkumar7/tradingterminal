"""Gemini Value-Gap Analyzer: uses the highest available Gemini model to find NSE value gaps and generate TradeSignals."""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from ai.schemas import ValueGapOpportunity, ValueGapScanResult
from core.exceptions import GeminiServiceError
from core.models import Candle, ProductType, Side, TradeSignal

logger = logging.getLogger("trading_bot.ai_value_gap")

DEFAULT_MODEL_CHAIN = [
    "gemini-4-hydrogen",
    "gemini-3.5-flash",
    "gemini-flash-latest",
]


@dataclass
class SymbolMarketFeature:
    symbol: str
    sector: str
    ltp: float
    change_1d_pct: float
    change_5d_pct: float
    change_20d_pct: float
    dist_from_sma20_pct: float
    rsi_14: float
    volume_ratio_20d: float
    high_20d: float
    low_20d: float


def _compute_rsi(closes: Sequence[float], period: int = 14) -> float:
    if len(closes) < period + 1:
        return 50.0
    gains = []
    losses = []
    for i in range(-period, 0):
        diff = closes[i] - closes[i - 1]
        if diff >= 0:
            gains.append(diff)
            losses.append(0.0)
        else:
            gains.append(0.0)
            losses.append(abs(diff))
    avg_gain = sum(gains) / period
    avg_loss = sum(losses) / period
    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return round(100.0 - (100.0 / (1.0 + rs)), 2)


def extract_symbol_features(
    symbol: str,
    sector: str,
    candles: List[Candle],
) -> Optional[SymbolMarketFeature]:
    """Compute compact quantitative features from daily candles for Gemini value-gap analysis."""
    if len(candles) < 21:
        return None
    closes = [c.close for c in candles]
    vols = [c.volume for c in candles]
    ltp = closes[-1]
    if ltp <= 0:
        return None

    c1 = ((ltp - closes[-2]) / closes[-2]) * 100.0 if closes[-2] > 0 else 0.0
    c5 = ((ltp - closes[-6]) / closes[-6]) * 100.0 if len(closes) >= 6 and closes[-6] > 0 else 0.0
    c20 = ((ltp - closes[-21]) / closes[-21]) * 100.0 if closes[-21] > 0 else 0.0
    sma20 = sum(closes[-20:]) / 20.0
    dist_sma20 = ((ltp - sma20) / sma20) * 100.0 if sma20 > 0 else 0.0
    avg_vol20 = sum(vols[-21:-1]) / 20.0 if len(vols) >= 21 else max(1.0, sum(vols) / len(vols))
    vol_ratio = (vols[-1] / avg_vol20) if avg_vol20 > 0 else 1.0
    high_20 = max(c.high for c in candles[-20:])
    low_20 = min(c.low for c in candles[-20:])

    return SymbolMarketFeature(
        symbol=symbol,
        sector=sector,
        ltp=round(ltp, 2),
        change_1d_pct=round(c1, 2),
        change_5d_pct=round(c5, 2),
        change_20d_pct=round(c20, 2),
        dist_from_sma20_pct=round(dist_sma20, 2),
        rsi_14=_compute_rsi(closes, 14),
        volume_ratio_20d=round(vol_ratio, 2),
        high_20d=round(high_20, 2),
        low_20d=round(low_20, 2),
    )


class GeminiValueGapAnalyzer:
    """Finds undervalued/mispriced NSE stocks ("value gaps") using Gemini and emits TradeSignals."""

    def __init__(
        self,
        api_key: str = "",
        model: str = "gemini-4-hydrogen",
        fallback_models: Optional[List[str]] = None,
        use_mock: bool = False,
    ) -> None:
        self._api_key = api_key
        self._primary_model = model
        self._model_chain = [model] + [
            m for m in (fallback_models or DEFAULT_MODEL_CHAIN) if m != model
        ]
        self._use_mock = use_mock or not bool(api_key)
        self._client = None
        if not self._use_mock and api_key:
            try:
                from google import genai  # type: ignore

                self._client = genai.Client(api_key=api_key)
            except ImportError:
                logger.warning("google-genai not installed; falling back to mock value-gap analyzer")
                self._use_mock = True
        self.last_result: Optional[ValueGapScanResult] = None

    def analyze_value_gaps(
        self,
        features: List[SymbolMarketFeature],
        available_cash: float,
        max_picks: int = 5,
    ) -> ValueGapScanResult:
        """Analyze market snapshot features and return top value-gap opportunities."""
        if not features:
            res = ValueGapScanResult(
                model_used="none",
                market_regime_summary="No market features supplied.",
                opportunities=[],
            )
            self.last_result = res
            return res

        if self._use_mock or self._client is None:
            res = self._mock_analyze(features, available_cash, max_picks)
            self.last_result = res
            return res

        prompt = self._build_prompt(features, available_cash, max_picks)
        last_err: Optional[Exception] = None
        for model_name in self._model_chain:
            try:
                from google.genai import types  # type: ignore

                response = self._client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        system_instruction=(
                            "You are an elite Indian NSE quantitative value & momentum portfolio manager. "
                            "Identify genuine VALUE GAPS where price trades below short-term fair value or "
                            "shows institutional accumulation/oversold bounce potential with clean risk-reward. "
                            "Respect available capital constraints. Output ONLY valid JSON matching the schema."
                        ),
                        response_mime_type="application/json",
                        response_schema=ValueGapScanResult,
                        temperature=0.15,
                    ),
                )
                raw = getattr(response, "text", "") or ""
                parsed = self._parse_json(raw, model_name)
                self.last_result = parsed
                return parsed
            except Exception as exc:
                last_err = exc
                logger.warning("Gemini model %s failed (%s); trying next fallback", model_name, exc)
                continue

        raise GeminiServiceError(f"All Gemini models failed for value-gap scan: {last_err}")

    def _build_prompt(
        self,
        features: List[SymbolMarketFeature],
        available_cash: float,
        max_picks: int,
    ) -> str:
        # Prioritize stocks affordable within available cash (or up to 2x cash for MIS) and liquid
        rows = []
        for f in features:
            rows.append(
                f"{f.symbol} ({f.sector}): LTP=₹{f.ltp}, 1D={f.change_1d_pct:+.2f}%, "
                f"5D={f.change_5d_pct:+.2f}%, 20D={f.change_20d_pct:+.2f}%, "
                f"vsSMA20={f.dist_from_sma20_pct:+.2f}%, RSI14={f.rsi_14}, "
                f"VolRatio={f.volume_ratio_20d}x, 20D_Range=[₹{f.low_20d}-₹{f.high_20d}]"
            )
        snapshot_text = "\n".join(rows[:60])
        return (
            f"Available Trading Cash: ₹{available_cash:,.2f} (NSE Cash Equity).\n"
            f"Task: Find up to {max_picks} highest-conviction VALUE GAP BUY opportunities from the NSE snapshot below.\n"
            "Look for:\n"
            "1. Mean-reversion value gaps: quality/PSU/ETF stocks trading below 20D SMA with RSI 25-48 and stabilizing volume.\n"
            "2. Accumulation breakouts: high volume ratio (>=1.2x) with positive value gap to 20D high or fair value.\n"
            "3. Prefer stocks where LTP <= available cash so at least 1 share can be bought.\n"
            "For each pick, set action='BUY', realistic estimated_fair_value (> current_price), value_gap_pct, "
            "conviction (0.0-1.0), suggested_stop_loss_pct (1.5-4.0), and suggested_target_pct (3.0-8.0).\n\n"
            f"NSE Market Snapshot:\n{snapshot_text}\n"
        )

    @staticmethod
    def _parse_json(raw_text: str, model_used: str) -> ValueGapScanResult:
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()
        data = json.loads(cleaned)
        if isinstance(data, dict):
            data["model_used"] = model_used
        return ValueGapScanResult.model_validate(data)

    @staticmethod
    def _mock_analyze(
        features: List[SymbolMarketFeature],
        available_cash: float,
        max_picks: int,
    ) -> ValueGapScanResult:
        """Deterministic value-gap scorer used in unit tests and offline mode."""
        scored: List[tuple[float, SymbolMarketFeature]] = []
        for f in features:
            if f.ltp <= 0 or f.ltp > max(available_cash, 500.0):
                continue
            # Value gap score: negative dist_from_sma20 + low RSI + volume confirmation
            gap_score = max(0.0, -f.dist_from_sma20_pct) * 2.0 + max(0.0, 55.0 - f.rsi_14) * 0.5 + f.volume_ratio_20d * 5.0
            scored.append((gap_score, f))
        scored.sort(key=lambda x: x[0], reverse=True)
        opps: List[ValueGapOpportunity] = []
        for _, f in scored[:max_picks]:
            gap_pct = round(max(2.5, min(12.0, abs(f.dist_from_sma20_pct) + 2.5)), 2)
            fair_val = round(f.ltp * (1.0 + gap_pct / 100.0), 2)
            opps.append(
                ValueGapOpportunity(
                    symbol=f.symbol,
                    action="BUY",
                    conviction=0.81,
                    current_price=f.ltp,
                    estimated_fair_value=fair_val,
                    value_gap_pct=gap_pct,
                    catalyst_or_gap_reason=(
                        f"Trading {f.dist_from_sma20_pct:+.1f}% vs 20D SMA (RSI {f.rsi_14}, Vol {f.volume_ratio_20d}x); "
                        f"mean-reversion gap toward ₹{fair_val:.2f}."
                    ),
                    suggested_stop_loss_pct=2.0,
                    suggested_target_pct=max(3.5, gap_pct),
                    horizon="SWING_2_5D",
                )
            )
        return ValueGapScanResult(
            model_used="mock-gemini-value-gap",
            market_regime_summary="Offline/mock NSE value-gap scan completed.",
            opportunities=opps,
        )

    @staticmethod
    def opportunity_to_signal(
        opp: ValueGapOpportunity,
        sector: str = "UNKNOWN",
        product: ProductType = ProductType.MIS,
        min_conviction: float = 0.65,
    ) -> Optional[TradeSignal]:
        """Convert a Gemini ValueGapOpportunity into a risk-checkable TradeSignal."""
        if opp.action.upper() != "BUY" or opp.conviction < min_conviction or opp.value_gap_pct < 1.5:
            return None
        entry = round(opp.current_price, 2)
        sl = round(entry * (1.0 - opp.suggested_stop_loss_pct / 100.0), 2)
        target = round(entry * (1.0 + opp.suggested_target_pct / 100.0), 2)
        if sl >= entry or target <= entry:
            return None
        return TradeSignal(
            signal_id=f"ai-{uuid.uuid4().hex[:12]}",
            symbol=opp.symbol.upper(),
            strategy="gemini_value_gap",
            side=Side.BUY,
            product=product,
            entry_price=entry,
            stop_loss=sl,
            target_price=target,
            confidence=round(opp.conviction, 3),
            sector=sector,
            thesis=f"[Gemini Value Gap +{opp.value_gap_pct:.1f}% -> ₹{opp.estimated_fair_value:.2f}] {opp.catalyst_or_gap_reason}",
        )
