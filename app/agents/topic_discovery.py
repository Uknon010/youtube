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
from app.scripting.generator import discover_topics

_logger = get_logger("agents.topic_discovery")

_MIN_CANDIDATES = 2
_SIMILARITY_FLOOR = 0.35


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


__all__ = ["TopicSelector", "build_topic_selector"]