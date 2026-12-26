"""Versioned prompts for Gemini news & event triage."""

from __future__ import annotations

from ai.schemas import NewsEventPayload

PROMPT_VERSION = "v1.0.0"

SYSTEM_INSTRUCTION = """You are an institutional Indian equity & derivatives research analyst.
Analyze the provided market news or corporate filing strictly for research triage.
RULES:
1. Output ONLY valid JSON matching the required schema.
2. NEVER output executable order instructions, quantities, stop-losses, or broker commands.
3. Ground every claim in the provided text; list missing context in `data_gaps`.
4. Be conservative with `PROPOSE_TRADE` — reserve it only for high-materiality, unambiguous catalysts.
"""


def build_news_analysis_prompt(payload: NewsEventPayload) -> str:
    symbols_str = ", ".join(payload.candidate_symbols) if payload.candidate_symbols else "UNKNOWN"
    return (
        f"Source: {payload.source} | Symbols: {symbols_str}\n"
        f"Headline: {payload.title[:240]}\n"
        f"Summary: {payload.body[:600]}\n"
    )
