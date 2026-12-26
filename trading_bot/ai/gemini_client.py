"""GeminiService abstraction, live Google GenAI client with caching, and mock for tests."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from abc import ABC, abstractmethod
from typing import Optional

from ai.prompts import PROMPT_VERSION, SYSTEM_INSTRUCTION, build_news_analysis_prompt
from ai.schemas import GeminiAnalysis, NewsEventPayload, RecommendedAction
from core.exceptions import GeminiServiceError
from storage.repositories import TradingRepository

logger = logging.getLogger("trading_bot.gemini")


class GeminiService(ABC):
    """Abstract interface for structured Gemini news analysis."""

    @abstractmethod
    def analyze_news(self, payload: NewsEventPayload) -> GeminiAnalysis: ...


def _cache_key(news_id: str, prompt_version: str, model: str) -> str:
    raw = f"{news_id}|{prompt_version}|{model}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def parse_gemini_json(raw_text: str, prompt_version: str = PROMPT_VERSION) -> GeminiAnalysis:
    """Safely parse and validate Gemini JSON output."""
    if not raw_text or not raw_text.strip():
        raise GeminiServiceError("Empty response from Gemini")
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise GeminiServiceError(f"Malformed JSON from Gemini: {exc}") from exc

    if isinstance(data, dict):
        data.setdefault("prompt_version", prompt_version)
    try:
        return GeminiAnalysis.model_validate(data)
    except Exception as exc:
        raise GeminiServiceError(f"Gemini schema validation failed: {exc}") from exc


_FORBIDDEN_ORDER_KEYS = {"quantity", "order_type", "place_order", "stop_loss", "target_price", "side"}


def _parse_ai_flexible(raw_text: str, payload: NewsEventPayload, prompt_version: str = PROMPT_VERSION) -> GeminiAnalysis:
    """Parse AI JSON/text gracefully without failing on minor formatting, while still blocking order fields."""
    try:
        return parse_gemini_json(raw_text, prompt_version)
    except GeminiServiceError:
        cleaned = (raw_text or "").strip()
        if cleaned.startswith("```"):
            cleaned = cleaned.strip("`")
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()
        try:
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                if any(k in obj for k in _FORBIDDEN_ORDER_KEYS):
                    raise GeminiServiceError("AI response contained forbidden order execution fields")
                return GeminiAnalysis(
                    event_type=str(obj.get("event_type", "NEWS_TRIAGE")),
                    affected_symbols=list(obj.get("affected_symbols") or payload.candidate_symbols or []),
                    sentiment_score=max(-1.0, min(1.0, float(obj.get("sentiment_score", 0.0)))),
                    confidence=max(0.0, min(1.0, float(obj.get("confidence", 0.5)))),
                    expected_time_horizon=str(obj.get("expected_time_horizon", "1-3 days")),
                    bull_case=str(obj.get("bull_case", cleaned[:240])),
                    bear_case=str(obj.get("bear_case", "Market risk")),
                    key_risks=list(obj.get("key_risks") or ["Headline risk"]),
                    materiality_score=max(0.0, min(1.0, float(obj.get("materiality_score", 0.3)))),
                    recommended_action=RecommendedAction(str(obj.get("recommended_action", "WATCH")).upper())
                    if str(obj.get("recommended_action", "WATCH")).upper() in ("IGNORE", "WATCH", "PROPOSE_TRADE")
                    else RecommendedAction.WATCH,
                    evidence_quotes=list(obj.get("evidence_quotes") or [payload.title[:120]]),
                    data_gaps=list(obj.get("data_gaps") or []),
                    prompt_version=prompt_version,
                )
        except GeminiServiceError:
            raise
        except Exception:
            pass
        return GeminiAnalysis(
            event_type="NEWS_SUMMARY",
            affected_symbols=list(payload.candidate_symbols),
            sentiment_score=0.0,
            confidence=0.4,
            expected_time_horizon="1-3 days",
            bull_case=cleaned[:280] or "No summary returned",
            bear_case="Unstructured AI output — kept as SCAN_ONLY",
            key_risks=["Unstructured summary"],
            materiality_score=0.25,
            recommended_action=RecommendedAction.WATCH,
            evidence_quotes=[payload.title[:120]],
            data_gaps=["Structured JSON not returned"],
            prompt_version=prompt_version,
        )


class LiveGeminiService(GeminiService):
    """Google GenAI SDK wrapper with SQLite caching, RPM pacing, 429 cooldown, and bounded tokens."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
        prompt_version: str = PROMPT_VERSION,
        repository: Optional[TradingRepository] = None,
        min_interval_seconds: float = 4.5,
    ) -> None:
        self._api_key = api_key
        self._model = model
        self._prompt_version = prompt_version
        self._repo = repository
        self._min_interval = min_interval_seconds
        self._rate_lock = threading.Lock()
        self._last_call_ts = 0.0
        self._cooldown_until = 0.0
        self._client = None
        if api_key:
            try:
                from google import genai  # type: ignore

                self._client = genai.Client(api_key=api_key)
            except ImportError:
                logger.warning("google-genai not installed; LiveGeminiService will fail on live calls")

    def _pace_request(self) -> None:
        with self._rate_lock:
            now = time.monotonic()
            if now < self._cooldown_until:
                rem = int(self._cooldown_until - now)
                raise GeminiServiceError(f"AI API in rate-limit cooldown ({rem}s remaining)")
            wait = self._min_interval - (now - self._last_call_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_call_ts = time.monotonic()

    def analyze_news(self, payload: NewsEventPayload) -> GeminiAnalysis:
        ckey = _cache_key(payload.news_id, self._prompt_version, self._model)
        if self._repo is not None:
            cached = self._repo.get_gemini_cache(ckey)
            if cached:
                return _parse_ai_flexible(cached, payload, self._prompt_version)

        if self._client is None:
            raise GeminiServiceError("Gemini client is not initialized (missing API key or google-genai)")

        self._pace_request()
        prompt = build_news_analysis_prompt(payload)
        try:
            from google.genai import types  # type: ignore

            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=(
                        f"{SYSTEM_INSTRUCTION}\nReturn JSON with: event_type, affected_symbols, "
                        "sentiment_score, confidence, bull_case, materiality_score, recommended_action."
                    ),
                    response_mime_type="application/json",
                    max_output_tokens=300,
                    temperature=0.1,
                ),
            )
            raw_text = getattr(response, "text", "") or ""
            analysis = _parse_ai_flexible(raw_text, payload, self._prompt_version)
        except GeminiServiceError:
            raise
        except Exception as exc:
            msg = str(exc)
            if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                self._cooldown_until = time.monotonic() + 300.0
            raise GeminiServiceError(f"Gemini API call failed: {exc}") from exc

            if self._repo is not None:
                self._repo.save_gemini_cache(
                    cache_key=ckey,
                    news_id=payload.news_id,
                    prompt_version=self._prompt_version,
                    model=self._model,
                    analysis_json=analysis.model_dump_json(),
                )
        return analysis


class ConfigurableAIService(GeminiService):
    """Provider-agnostic research-only AI client (Gemini, OpenAI-compatible, Anthropic, or Custom HTTP)."""

    SUPPORTED_PROVIDERS = ("GEMINI", "OPENAI_COMPATIBLE", "ANTHROPIC", "CUSTOM_WEBHOOK")

    def __init__(
        self,
        provider: str = "GEMINI",
        api_key: str = "",
        base_url: str = "",
        model: str = "gemini-2.5-flash",
        prompt_version: str = PROMPT_VERSION,
        repository: Optional[TradingRepository] = None,
    ) -> None:
        self._provider = "GEMINI"
        self._api_key = ""
        self._base_url = ""
        self._model = model
        self._prompt_version = prompt_version
        self._repo = repository
        self._gemini_delegate: Optional[LiveGeminiService] = None
        self.configure(provider=provider, api_key=api_key, base_url=base_url, model=model)

    def configure(
        self,
        *,
        provider: str,
        api_key: Optional[str] = None,
        base_url: str = "",
        model: str = "",
    ) -> None:
        prov = (provider or "GEMINI").strip().upper()
        if prov not in self.SUPPORTED_PROVIDERS:
            raise ValueError(f"Unsupported AI provider '{provider}'. Choose from {self.SUPPORTED_PROVIDERS}.")
        self._provider = prov
        if api_key is not None and api_key.strip():
            self._api_key = api_key.strip()
        self._base_url = (base_url or "").strip().rstrip("/")
        if model and model.strip():
            self._model = model.strip()
        if self._provider == "GEMINI":
            self._gemini_delegate = LiveGeminiService(
                api_key=self._api_key,
                model=self._model or "gemini-2.5-flash",
                prompt_version=self._prompt_version,
                repository=self._repo,
            )
        else:
            self._gemini_delegate = None

    def config_summary(self) -> dict:
        masked = f"***{self._api_key[-4:]}" if len(self._api_key) >= 4 else ("***" if self._api_key else "")
        return {
            "provider": self._provider,
            "base_url": self._base_url,
            "model": self._model,
            "has_api_key": bool(self._api_key),
            "api_key_masked": masked,
            "supported_providers": list(self.SUPPORTED_PROVIDERS),
        }

    def analyze_news(self, payload: NewsEventPayload) -> GeminiAnalysis:
        if self._provider == "GEMINI" and self._gemini_delegate is not None:
            return self._gemini_delegate.analyze_news(payload)

        ckey = _cache_key(payload.news_id, self._prompt_version, f"{self._provider}:{self._model}")
        if self._repo is not None:
            cached = self._repo.get_gemini_cache(ckey)
            if cached:
                return parse_gemini_json(cached, self._prompt_version)

        import httpx

        prompt = build_news_analysis_prompt(payload)
        schema_hint = (
            "Return ONLY valid JSON matching fields: event_type, affected_symbols, sentiment_score (-1..1), "
            "confidence (0..1), expected_time_horizon, bull_case, bear_case, key_risks, materiality_score (0..1), "
            "recommended_action (IGNORE|WATCH|PROPOSE_TRADE), evidence_quotes, data_gaps."
        )
        try:
            with httpx.Client(timeout=20.0) as client:
                if self._provider == "OPENAI_COMPATIBLE":
                    url = f"{self._base_url or 'https://api.openai.com/v1'}/chat/completions"
                    headers = {"Content-Type": "application/json"}
                    if self._api_key:
                        headers["Authorization"] = f"Bearer {self._api_key}"
                    resp = client.post(
                        url,
                        headers=headers,
                        json={
                            "model": self._model,
                            "max_tokens": 300,
                            "temperature": 0.1,
                            "messages": [
                                {"role": "system", "content": f"{SYSTEM_INSTRUCTION}\n{schema_hint}"},
                                {"role": "user", "content": prompt},
                            ],
                        },
                    )
                    resp.raise_for_status()
                    raw_text = resp.json()["choices"][0]["message"]["content"]
                elif self._provider == "ANTHROPIC":
                    url = f"{self._base_url or 'https://api.anthropic.com/v1'}/messages"
                    headers = {
                        "Content-Type": "application/json",
                        "x-api-key": self._api_key,
                        "anthropic-version": "2023-06-01",
                    }
                    resp = client.post(
                        url,
                        headers=headers,
                        json={
                            "model": self._model,
                            "max_tokens": 300,
                            "system": f"{SYSTEM_INSTRUCTION}\n{schema_hint}",
                            "messages": [{"role": "user", "content": prompt}],
                        },
                    )
                    resp.raise_for_status()
                    raw_text = resp.json()["content"][0]["text"]
                else:  # CUSTOM_WEBHOOK
                    if not self._base_url:
                        raise GeminiServiceError("Custom AI webhook requires a base_url")
                    headers = {"Content-Type": "application/json"}
                    if self._api_key:
                        headers["Authorization"] = f"Bearer {self._api_key}"
                    resp = client.post(
                        self._base_url,
                        headers=headers,
                        json={
                            "model": self._model,
                            "system_instruction": f"{SYSTEM_INSTRUCTION}\n{schema_hint}",
                            "prompt": prompt,
                            "payload": payload.model_dump(mode="json"),
                        },
                    )
                    resp.raise_for_status()
                    body = resp.json()
                    raw_text = body.get("text") or body.get("content") or json.dumps(body)
        except GeminiServiceError:
            raise
        except Exception as exc:
            raise GeminiServiceError(f"{self._provider} AI API call failed: {exc}") from exc

        analysis = _parse_ai_flexible(raw_text, payload, self._prompt_version)
        if self._repo is not None:
            self._repo.save_gemini_cache(
                cache_key=ckey,
                news_id=payload.news_id,
                prompt_version=self._prompt_version,
                model=self._model,
                analysis_json=analysis.model_dump_json(),
            )
        return analysis


class MockGeminiService(GeminiService):
    """Deterministic mock GeminiService for offline paper runs & unit tests."""

    def __init__(
        self,
        default_action: RecommendedAction = RecommendedAction.PROPOSE_TRADE,
        fail_with_malformed_json: bool = False,
    ) -> None:
        self._default_action = default_action
        self._fail_with_malformed_json = fail_with_malformed_json
        self.calls: int = 0

    def analyze_news(self, payload: NewsEventPayload) -> GeminiAnalysis:
        self.calls += 1
        if self._fail_with_malformed_json:
            return parse_gemini_json("{bad json", PROMPT_VERSION)

        bullish = any(
            kw in payload.title.lower()
            for kw in ("beat", "order win", "surge", "approval", "dividend", "growth")
        )
        sentiment = 0.72 if bullish else -0.45
        return GeminiAnalysis(
            event_type="EARNINGS_OR_CORPORATE_UPDATE",
            affected_symbols=payload.candidate_symbols or ["RELIANCE"],
            sentiment_score=sentiment,
            confidence=0.82 if bullish else 0.55,
            expected_time_horizon="1-5 trading days",
            bull_case="Strong operational catalyst reported in headline.",
            bear_case="Broad market volatility or profit-booking could cap upside.",
            key_risks=["Execution gap risk", "Sector rotation"],
            materiality_score=0.78 if bullish else 0.40,
            recommended_action=self._default_action if bullish else RecommendedAction.WATCH,
            evidence_quotes=[payload.title],
            data_gaps=["Full management commentary pending"],
            prompt_version=PROMPT_VERSION,
        )
