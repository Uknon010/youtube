"""Seedless topic discovery.

Scans free public feeds (Hacker News, arXiv, ...) and surfaces recurring,
recent phrases as seed-topic candidates. Everything here runs at zero cost:
RSS/Atom needs no keys, and a failed feed simply degrades the signal rather
than breaking the command.

The scanner does not decide; it proposes. Ranking criteria are simple and
honest - frequency weighted by recency - because real demand signals arrive
later via the channel's own analytics priors (the Phase 3 feedback loop).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Iterable

from app.core.ids import utcnow_iso
from app.core.logging import get_logger
from app.core.retry import RateLimitError, TransientError

_logger = get_logger("research.trends")

DEFAULT_TREND_FEEDS: tuple[str, ...] = (
    "https://hnrss.org/frontpage?count=40",
    "https://hnrss.org/newest?count=50&q=ai",
    "https://hnrss.org/newest?count=50&q=video",
    "https://export.arxiv.org/rss/cs.CV?0",
    "https://export.arxiv.org/rss/cs.CL?0",
)

_WHITELIST = (
    "ai", "ml", "llm", "video", "image", "gpu", "agent", "diffusion", "tts",
    "transcription", "local", "open-source", "dataset", "inference", "pipeline",
    "robotics", "benchmark", "synthetic", "fine-tuning", "rag", "computer vision",
    "transformer", "embedding", "quantization", "caption", "subtitle", "render",
    "codec", "voice", "speech", "thumbnail", "retention", "pacing", "automation",
    "shorts", "youtube", "nlp", "vision", "latency", "throughput",
)

_STOPWORDS = frozenset(
    """the a an and or of to in on for with is are was were be been being this that those
    these it its as at by from we you they our their there here what which who when how why
    can could may might will would should about into over under more most other some such no
    not only own same so than too very just also has have had do does did via using new ft via
    part vs best worst fastest gets how why what when show hn ask hn tell hn launch
    arxiv announce announced abstract paper title authors author comments subjects categories
    preprint doi issn pdf html href http https www com org net url article item point points
    discuss reply today yesterday tomorrow week month year daily update updated release
    posted published submitted version""".split()
)

_WORD_RE = re.compile(r"[a-z][a-z0-9+.-]{2,}")


@dataclass(frozen=True, slots=True)
class TrendSignal:
    """One ranked candidate seed topic."""

    topic: str
    score: float
    frequency: int
    recency_score: float
    sources: tuple[str, ...] = ()
    examples: tuple[str, ...] = ()

    def priority(self) -> float:
        return self.score


@dataclass(frozen=True, slots=True)
class TrendScan:
    """Immutable result of one feed scan."""

    signals: tuple[TrendSignal, ...]
    scanned_at: str
    feeds_scanned: int
    entries_seen: int
    window_days: int
    raw_counts: dict[str, int] = field(default_factory=dict)

    def top(self, n: int = 5) -> tuple[TrendSignal, ...]:
        return self.signals[:n]

    def to_dict(self) -> dict[str, object]:
        return {
            "scanned_at": self.scanned_at,
            "feeds_scanned": self.feeds_scanned,
            "entries_seen": self.entries_seen,
            "window_days": self.window_days,
            "signals": [
                {
                    "topic": s.topic,
                    "score": s.score,
                    "frequency": s.frequency,
                    "recency_score": s.recency_score,
                    "sources": list(s.sources),
                    "examples": list(s.examples),
                }
                for s in self.signals
            ],
        }


class TrendScanner:
    """Extracts trending phrases from feed entries."""

    def __init__(self, *, window_days: int = 7, max_topics: int = 12) -> None:
        self.window_days = window_days
        self.max_topics = max_topics

    def scan(self, entries: Iterable[dict[str, str]], *, feeds_scanned: int = 0) -> TrendScan:
        """Score and rank topics from feed entries.

        ``entries`` are dicts with ``title``, ``summary`` and optionally
        ``published`` (an ISO or RFC-822 string).
        """
        entries_list = list(entries)
        now = datetime.now(UTC)
        counts: dict[str, float] = {}
        raw_counts: dict[str, int] = {}
        source_map: dict[str, set[str]] = {}
        example_map: dict[str, list[str]] = {}

        for entry in entries_list:
            title = entry.get("title", "")
            text = f"{title} {entry.get('summary', '')}"
            weight = self._recency_weight(entry.get("published", ""), now)
            feed = entry.get("link", "feed")
            for phrase in self._phrases(text):
                if phrase in _STOPWORDS or len(phrase) < 4:
                    continue
                counts[phrase] = counts.get(phrase, 0.0) + weight
                raw_counts[phrase] = raw_counts.get(phrase, 0) + 1
                source_map.setdefault(phrase, set()).add(feed[:80])
                example_map.setdefault(phrase, [])
                if len(example_map[phrase]) < 2 and title:
                    example_map[phrase].append(title.strip()[:80])

        signals: list[TrendSignal] = []
        for topic, weight in counts.items():
            frequency = raw_counts[topic]
            priority = self._priority(weight, frequency)
            signals.append(
                TrendSignal(
                    topic=topic,
                    score=priority,
                    frequency=frequency,
                    recency_score=round(weight, 3),
                    sources=tuple(sorted(source_map.get(topic, ()))[:5]),
                    examples=tuple(example_map.get(topic, ()))

                )
            )
        signals.sort(key=lambda s: (s.score, s.frequency, s.topic), reverse=True)
        top = tuple(signals[: self.max_topics])
        _logger.info(
            "trend scan complete",
            extra={
                "entries": len(entries_list),
                "unique_topics": len(counts),
                "kept": len(top),
                "top": [s.topic for s in top[:3]],
            },
        )
        return TrendScan(
            signals=top,
            scanned_at=utcnow_iso(),
            feeds_scanned=feeds_scanned,
            entries_seen=len(entries_list),
            window_days=self.window_days,
            raw_counts=raw_counts,
        )

    def _phrases(self, text: str) -> set[str]:
        """Whitelisted unigrams + whitelisted-anchored bigrams.

        Generic unigrams are the failure mode of feed mining: "model",
        "framework", "while" appear in almost every abstract, so frequency
        ranks them top and the factory ends up producing videos called
        "models". A unigram is only a topic candidate when it is a known
        domain term; anything else must arrive as a bigram, which is
        inherently more specific ("video generation", "error correction").
        """
        words = [w.lower().strip(".,;:!?()\"'") for w in _WORD_RE.findall(text.lower())]
        words = [w for w in words if w not in _STOPWORDS and len(w) > 2]
        phrases: set[str] = set()
        for word in words:
            if word in _WHITELIST:
                phrases.add(word)
        for pair in zip(words, words[1:]):
            if any(word in _WHITELIST for word in pair):
                phrases.add(f"{pair[0]} {pair[1]}")
        return phrases

    def _recency_weight(self, published: str, now: datetime) -> float:
        when = _parse_published(published)
        if when is None:
            return 0.6
        age_days = max(0.0, (now - when).total_seconds() / 86400.0)
        return round(1.0 / (1.0 + age_days / self.window_days), 4)

    def _priority(self, weight: float, frequency: int) -> float:
        normalised_freq = math.log1p(frequency) / math.log1p(30)
        return round(0.55 * min(weight, 1.0) + 0.45 * min(normalised_freq, 1.0), 6)


def scan_feeds(
    fetch_entries,
    *,
    window_days: int = 7,
    max_topics: int = 12,
) -> TrendScan:
    """Convenience wrapper for the CLI: fetch then scan.

    ``fetch_entries`` returns an iterable of entry dicts; this function keeps
    the failure mode so the CLI can present a helpful message.
    """
    entries = list(fetch_entries())
    return TrendScanner(window_days=window_days, max_topics=max_topics).scan(entries)


def _parse_published(value: str) -> datetime | None:
    """Parse a published date from ISO or RFC-822; None is unparseable."""
    if not value:
        return None
    cleaned = value.strip()
    try:
        return datetime.fromisoformat(cleaned.replace("Z", "+00:00"))
    except ValueError:
        pass
    try:
        from email.utils import parsedate_to_datetime

        parsed = parsedate_to_datetime(cleaned)
        return parsed.astimezone(UTC) if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    except (TypeError, ValueError):
        return None


__all__ = [
    "DEFAULT_TREND_FEEDS",
    "TrendScan",
    "TrendScanner",
    "TrendSignal",
    "scan_feeds",
]
