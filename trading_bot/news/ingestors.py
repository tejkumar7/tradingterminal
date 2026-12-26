"""RSS, corporate filing, and calendar news ingestor."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import List

import httpx

from ai.schemas import NewsEventPayload
from news.deduplicator import NewsDeduplicator
from news.event_scorer import score_news_event
from news.symbol_mapper import SymbolMapper

logger = logging.getLogger("trading_bot.news")


@dataclass
class IngestedNewsItem:
    news_id: str
    source: str
    title: str
    url: str
    published_at: datetime
    language: str
    symbols: List[str]
    relevance_score: float
    body: str

    def to_gemini_payload(self) -> NewsEventPayload:
        return NewsEventPayload(
            news_id=self.news_id,
            title=self.title,
            source=self.source,
            published_at=self.published_at.isoformat(),
            body=self.body,
            candidate_symbols=self.symbols,
            language=self.language,
        )


def detect_language(text: str) -> str:
    """Detect English vs Hindi (Devanagari Unicode block)."""
    for ch in text:
        if "\u0900" <= ch <= "\u097f":
            return "hi"
    return "en"


VERIFIED_NEWS_FEEDS: List[tuple[str, str]] = [
    ("Yahoo Finance", "https://finance.yahoo.com/news/rssindex"),
    ("Economic Times", "https://economictimes.indiatimes.com/markets/rssfeeds/1977021501.cms"),
    ("Moneycontrol", "https://www.moneycontrol.com/rss/marketreports.xml"),
    ("LiveMint", "https://www.livemint.com/rss/markets"),
    ("Business Standard", "https://www.business-standard.com/rss/markets-106.rss"),
]


class NewsIngestionService:
    """Fetches, deduplicates, maps, and scores news from configured RSS feeds."""

    def __init__(
        self,
        feeds: List[str] | None = None,
        deduplicator: NewsDeduplicator | None = None,
        symbol_mapper: SymbolMapper | None = None,
    ) -> None:
        self._feeds = feeds if feeds is not None else [u for _, u in VERIFIED_NEWS_FEEDS]
        self._source_by_url = {u: name for name, u in VERIFIED_NEWS_FEEDS}
        self._dedup = deduplicator or NewsDeduplicator()
        self._mapper = symbol_mapper or SymbolMapper()

    def ingest_raw_items(self, raw_items: List[dict]) -> List[IngestedNewsItem]:
        """Process pre-fetched or test news dicts into prioritized IngestedNewsItem objects."""
        results: List[IngestedNewsItem] = []
        for item in raw_items:
            url = str(item.get("url", ""))
            title = str(item.get("title", "")).strip()
            body = str(item.get("body", title)).strip()
            source = str(item.get("source", "RSS"))
            if not title or self._dedup.is_duplicate(url, title):
                continue

            lang = detect_language(f"{title} {body}")
            if lang not in ("en", "hi"):
                continue

            symbols = self._mapper.map_text(f"{title} {body}")
            pub = item.get("published_at")
            if isinstance(pub, datetime):
                published_at = pub
            else:
                published_at = datetime.now(timezone.utc)

            score = score_news_event(title, body, source, symbols, published_at)
            nid = hashlib.sha256(f"{url}|{title}".encode("utf-8")).hexdigest()[:24]
            results.append(
                IngestedNewsItem(
                    news_id=nid,
                    source=source,
                    title=title,
                    url=url,
                    published_at=published_at,
                    language=lang,
                    symbols=symbols,
                    relevance_score=score,
                    body=body,
                )
            )
        results.sort(key=lambda x: x.relevance_score, reverse=True)
        return results

    def fetch_rss_feeds(self, timeout_seconds: float = 8.0) -> List[IngestedNewsItem]:
        """Fetch configured RSS feeds using httpx + feedparser."""
        try:
            import feedparser  # type: ignore
        except ImportError:
            logger.warning("feedparser not installed; skipping RSS fetch")
            return []

        raw_items: List[dict] = []
        with httpx.Client(timeout=timeout_seconds, follow_redirects=True) as client:
            for feed_url in self._feeds:
                try:
                    resp = client.get(feed_url)
                    resp.raise_for_status()
                    parsed = feedparser.parse(resp.text)
                    for entry in parsed.entries[:25]:
                        raw_items.append(
                            {
                                "title": entry.get("title", ""),
                                "url": entry.get("link", ""),
                                "body": entry.get("summary", entry.get("title", "")),
                                "source": self._source_by_url.get(feed_url, "Verified RSS"),
                                "published_at": datetime.now(timezone.utc),
                            }
                        )
                except Exception as exc:
                    logger.warning("Failed to fetch RSS feed %s: %s", feed_url, exc)
        return self.ingest_raw_items(raw_items)
