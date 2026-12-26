"""Unit tests for GeminiService JSON parsing, schema enforcement, and mock behavior."""

from __future__ import annotations

import pytest

from ai.gemini_client import MockGeminiService, parse_gemini_json
from ai.schemas import NewsEventPayload, RecommendedAction
from core.exceptions import GeminiServiceError


def test_mock_gemini_returns_structured_analysis() -> None:
    svc = MockGeminiService()
    payload = NewsEventPayload(
        news_id="n1",
        title="Infosys reports strong Q3 earnings beat and raises guidance",
        source="NSE_FILING",
        published_at="2026-11-25T10:00:00+05:30",
        body="Infosys beat estimates.",
        candidate_symbols=["INFY"],
    )
    res = svc.analyze_news(payload)
    assert res.recommended_action == RecommendedAction.PROPOSE_TRADE
    assert res.sentiment_score > 0
    assert "INFY" in res.affected_symbols


def test_parse_gemini_rejects_malformed_json() -> None:
    with pytest.raises(GeminiServiceError):
        parse_gemini_json("{invalid json")


def test_parse_gemini_rejects_empty_response() -> None:
    with pytest.raises(GeminiServiceError):
        parse_gemini_json("   ")


def test_parse_gemini_forbids_extra_order_fields() -> None:
    bad_payload = """
    {
        "event_type": "EARNINGS",
        "affected_symbols": ["TCS"],
        "sentiment_score": 0.8,
        "confidence": 0.9,
        "expected_time_horizon": "1-3 days",
        "bull_case": "Strong growth",
        "bear_case": "Valuation",
        "key_risks": ["FX"],
        "materiality_score": 0.85,
        "recommended_action": "PROPOSE_TRADE",
        "evidence_quotes": ["beat"],
        "data_gaps": [],
        "quantity": 100
    }
    """
    with pytest.raises(GeminiServiceError):
        parse_gemini_json(bad_payload)


def test_configurable_ai_provider_endpoint_and_masking(tmp_path) -> None:
    from fastapi.testclient import TestClient
    from app.config import Settings
    from app.main import build_container, create_app

    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'ai.db'}",
        jsonl_log_dir=tmp_path / "logs",
        total_capital=50000.0,
    )
    app = create_app(build_container(cfg))
    client = TestClient(app)

    r_post = client.post(
        "/ai/provider",
        json={
            "provider": "OPENAI_COMPATIBLE",
            "base_url": "https://openrouter.ai/api/v1",
            "model": "openai/gpt-4o-mini",
            "api_key": "sk-test-secret-9876",
        },
    )
    assert r_post.status_code == 200
    d = r_post.json()
    assert d["provider"] == "OPENAI_COMPATIBLE"
    assert d["api_key_masked"] == "***9876"
    assert "sk-test-secret" not in str(d)

    r_get = client.get("/ai/provider")
    assert r_get.status_code == 200
    assert r_get.json()["model"] == "openai/gpt-4o-mini"
    assert r_get.json()["api_key_masked"] == "***9876"

    # Unsupported provider returns 400
    r_bad = client.post("/ai/provider", json={"provider": "UNKNOWN_AI"})
    assert r_bad.status_code == 400


def test_news_scan_verified_sources_and_ai_action_vs_scan_only(tmp_path) -> None:
    from fastapi.testclient import TestClient
    from app.config import Settings
    from app.main import build_container, create_app

    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite:///{tmp_path / 'news.db'}",
        jsonl_log_dir=tmp_path / "logs",
        total_capital=50000.0,
        max_single_stock_exposure_pct=100.0,
        max_sector_exposure_pct=100.0,
        max_strategy_exposure_pct=100.0,
    )
    ctx = build_container(cfg, use_mocks=True)
    ctx.kite._quotes["NSE:INFY"] = {"last_price": 1500.0}
    ctx.kite._quotes["NSE:TCS"] = {"last_price": 3800.0}
    app = create_app(ctx)
    client = TestClient(app)

    # Turn AI SCAN ON
    client.post("/controls/gemini-scan", json={"enabled": True})

    r = client.post(
        "/news/scan-now",
        json={
            "raw_items": [
                {
                    "source": "Yahoo Finance",
                    "title": "Infosys reports strong Q3 earnings beat and major order win",
                    "url": "https://finance.yahoo.com/news/infy-beat",
                    "body": "Infosys beat estimates with strong growth.",
                },
                {
                    "source": "Economic Times",
                    "title": "TCS routine board meeting schedule announced",
                    "url": "https://economictimes.indiatimes.com/tcs-meeting",
                    "body": "TCS scheduled a routine administrative meeting.",
                },
            ]
        },
    )
    assert r.status_code == 200
    d = r.json()
    assert "Yahoo Finance" in d["sources"]
    by_src = {it["source"]: it for it in d["items"]}
    assert by_src["Yahoo Finance"]["decision"] == "ACTION_BUY"
    assert by_src["Economic Times"]["decision"] == "SCAN_ONLY"

    pipe = client.get("/pipeline").json()
    assert any(it["strategy"] == "ai_news_scan" and it["stage"] == "ACTION" for it in pipe["items"])


def test_symbol_mapper_word_boundaries_and_oyo() -> None:
    from news.symbol_mapper import SymbolMapper

    mapper = SymbolMapper()
    assert "OYO" in mapper.map_text("OYO Hotels share price zooms 15%, up 31% from IPO level")
    # Word-boundary matching must not match 'lt' inside 'volatility'
    assert "LT" not in mapper.map_text("Sensex, Nifty gain for third day; easing volatility supports bull trend")
    assert "LT" in mapper.map_text("L&T wins major infrastructure order")
