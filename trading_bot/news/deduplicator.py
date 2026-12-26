"""URL and semantic near-duplicate news deduplicator."""

from __future__ import annotations

import hashlib
import re
from typing import Set


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9\s]", "", text.lower()).strip()


class NewsDeduplicator:
    """Tracks seen URLs and normalized headline shingles to drop duplicates."""

    def __init__(self, similarity_threshold: float = 0.8) -> None:
        self._seen_urls: Set[str] = set()
        self._seen_hashes: Set[str] = set()
        self._seen_token_sets: list[Set[str]] = []
        self._threshold = similarity_threshold

    def is_duplicate(self, url: str, title: str) -> bool:
        clean_url = url.strip().lower()
        if clean_url and clean_url in self._seen_urls:
            return True

        norm_title = normalize_text(title)
        title_hash = hashlib.sha256(norm_title.encode("utf-8")).hexdigest()[:24]
        if title_hash in self._seen_hashes:
            return True

        tokens = set(norm_title.split())
        if tokens:
            for prev in self._seen_token_sets[-200:]:
                union = tokens | prev
                if union and (len(tokens & prev) / len(union)) >= self._threshold:
                    return True

        if clean_url:
            self._seen_urls.add(clean_url)
        self._seen_hashes.add(title_hash)
        if tokens:
            self._seen_token_sets.append(tokens)
        return False
