"""Topic discovery and selection.

The first stage of the loop and the one analytics feeds back into:

1. ask the LLM for candidate angles on the seed topic,
2. score each candidate (novelty, demand, feasibility, safety),
3. bias by historic hook performance for similar topics,
4. pick the best and record the runner-up.

Scores come from the LLM in Phase 1 (mock returns fixed, sane values). Phase 2
replaces the demand signal with real data: search-volume proxies from public
sources and the channel's own ``topic_stats`` table.
"""

from __future__ import annotations

from app.core.config import Config
from app.core.logging import get_logger
from app.core.types import TopicCandidate, TopicSelection
from app.research.trends import TrendScanner, TrendScan
from app.scripting.generator import discover_topics

_logger = get_logger("agents.topic_discovery")

_MIN_CANDIDATES = 2
_SIMILARITY_FLOOR = 0.35


def research_topic_seeds(config: Config, *, window_days: int = 7, max_topics: int = 8) -> "TrendScan":
    """Fetch real feed entries and rank them into seed-topic candidates.

    Uses the configured research provider's feed reading (rss goes first, so
    this stays key-free); falls back to the built-in feed URLs when no feed
    provider is selected.
    """
    from app.research.sources.rss import DEFAULT_FEEDS, RSSResearchProvider

    import app.research.sources.rss as rss

    feeds = list(DEFAULT_FEEDS)
    provider = RSSResearchProvider(feeds=tuple(feeds), user_agent=config.research.user_agent)
    entries: list[dict[str, str]] = []
    feeds_scanned = 0
    for feed_url in provider.feeds:
        try:
            xml_text = provider._fetch(feed_url)  # noqa: SLF001 - internal read by design
        except Exception as exc:  # noqa: BLE001 - one bad feed must not kill discovery
            _logger.warning("feed unreachable", extra={"feed": feed_url, "error": str(exc)})
            continue
        if not xml_text:
            continue
        feeds_scanned += 1
        entries.extend(rss.RSSResearchProvider._entries(xml_text))  # noqa: SLF001
    scanner = TrendScanner(window_days=window_days, max_topics=max_topics)
    return scanner.scan(entries, feeds_scanned=feeds_scanned)


class TopicSelector:
    """Ranks LLM candidates, applies the analytics prior, picks a winner."""

    def __init__(self, llm, config: Config, performance_prior: dict[str, float] | None = None) -> None:
        self.llm = llm
        self.config = config
        self.performance_prior = performance_prior or {}

    def discover(self, seed_topic: str) -> TopicSelection:
        payload = discover_topics(seed_topic, self.llm, self.config)
        candidates = [
            TopicCandidate(
                title=candidate.title.strip(),
                angle=candidate.angle.strip() or candidate.title.strip(),
                audience=candidate.audience.strip() or "general tech-curious viewers",
                keywords=tuple(candidate.keywords)[:12],
                novelty_score=_clamp(candidate.novelty_score),
                demand_score=_clamp(candidate.demand_score),
                feasibility_score=_clamp(candidate.feasibility_score),
                safety_score=_clamp(candidate.safety_score, default=1.0),
                rationale=candidate.rationale.strip(),
                source_hint=candidate.source_hint.strip(),
            )
            for candidate in payload.candidates
            if candidate.title.strip()
        ]
        if len(candidates) < _MIN_CANDIDATES:
            from app.core.errors import StageFailedError

            raise StageFailedError(
                "topic_discovery",
                f"only {len(candidates)} usable candidates for {seed_topic!r}; need >= {_MIN_CANDIDATES}",
            )

        ranked = sorted(candidates, key=lambda c: self._score(c), reverse=True)
        selected = ranked[0]
        selection = TopicSelection(
            selected=selected,
            runner_up=ranked[1] if len(ranked) > 1 else None,
            candidates=tuple(ranked),
            performance_prior=dict(self.performance_prior),
        )
        _logger.info(
            "topic selected",
            extra={
                "selected": selected.title,
                "score": self._score(selected),
                "candidates": len(candidates),
                "prior_topics": len(self.performance_prior),
            },
        )
        return selection

    def _score(self, candidate: TopicCandidate) -> float:
        """Base priority + analytics prior; safety below 0.5 vetoes outright."""
        if candidate.safety_score < 0.5:
            return 0.0
        base = candidate.priority
        prior = self._prior_for(candidate)
        return round(base * (1.0 + 0.35 * prior), 6)

    def _prior_for(self, candidate: TopicCandidate) -> float:
        """Historic hook performance of the most similar known topic."""
        if not self.performance_prior:
            return 0.0
        words = set(candidate.title.lower().split())
        best = 0.0
        for topic, hook_score in self.performance_prior.items():
            topic_words = set(topic.lower().split())
            if not topic_words:
                continue
            overlap = len(words & topic_words) / max(len(words | topic_words), 1)
            if overlap >= _SIMILARITY_FLOOR:
                best = max(best, hook_score)
        return best


def build_topic_selector(llm, config: Config, performance_prior: dict[str, float] | None = None) -> TopicSelector:
    return TopicSelector(llm, config, performance_prior)


def _clamp(value: float, *, default: float = 0.5) -> float:
    try:
        cleaned = float(value)
    except (TypeError, ValueError):
        return default
    return min(max(cleaned, 0.0), 1.0)


def rank_trending_seeds(scan: TrendScan, performance_prior: dict[str, float] | None = None) -> list[tuple[str, float, str]]:
    """Fold the channel's own analytics priors into a trend scan.

    Returns ``(topic, score, rationale)`` tuples sorted best-first; the "topic
    known to work before" bonus is why a published feedback loop eventually
    outweighs raw novelty.
    """
    prior = performance_prior or {}
    ranked: list[tuple[str, float, str]] = []
    for signal in scan.signals:
        bonus = prior.get(signal.topic, 0.0) * 0.4
        score = round(signal.score + bonus, 6)
        rationale = (
            f"{signal.frequency} mention(s) across {len(signal.sources)} feed(s) "
            f"in the last {scan.window_days}d"
        )
        if bonus:
            rationale += f"; channel prior +{bonus:.2f}"
        ranked.append((signal.topic, score, rationale))
    ranked.sort(key=lambda item: item[1], reverse=True)
    return ranked


__all__ = [
    "TopicSelector",
    "build_topic_selector",
    "rank_trending_seeds",
    "research_topic_seeds",
]