"""Scores news events on materiality, freshness, source reliability, and symbol relevance."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Dict, List

SOURCE_RELIABILITY: Dict[str, float] = {
    "NSE_FILING": 1.0,
    "BSE_FILING": 1.0,
    "ECONOMICT_TIMES": 0.8,
    "MONEYCONTROL": 0.8,
    "LIVEMINT": 0.8,
    "RSS": 0.75,
}

MATERIAL_KEYWORDS = (
    "earnings",
    "q1",
    "q2",
    "q3",
    "q4",
    "order win",
    "acquisition",
    "merger",
    "sebi",
    "rbi",
    "guidance",
    "dividend",
    "buyback",
    "approval",
    "downgrade",
    "upgrade",
)


def score_news_event(
    title: str,
    body: str,
    source: str,
    matched_symbols: List[str],
    published_at: datetime,
) -> float:
    """Return relevance/priority score in [0.0, 1.0]."""
    text = f"{title} {body}".lower()
    keyword_hits = sum(1 for kw in MATERIAL_KEYWORDS if kw in text)
    materiality = min(1.0, keyword_hits * 0.25)

    age_hours = max(0.0, (datetime.now(timezone.utc) - published_at.astimezone(timezone.utc)).total_seconds() / 3600.0)
    freshness = max(0.1, 1.0 - (age_hours / 24.0))

    reliability = SOURCE_RELIABILITY.get(source.upper(), 0.65)
    symbol_boost = 0.25 if matched_symbols else 0.0

    score = 0.40 * materiality + 0.25 * freshness + 0.20 * reliability + 0.15 * (1.0 if symbol_boost > 0 else 0.0)
    return round(min(1.0, max(0.0, score)), 4)
