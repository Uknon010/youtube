"""Autonomous topic selection: discover, rank, and pick what to produce.

This module implements the "operate without a human seed" flow:

1. scan free trend feeds for candidate seed phrases,
2. blend the channel's own analytics priors into the ranking,
3. drop anything too similar to what recent jobs already covered,
4. fall back to a small evergreen list when the feeds are unreachable,
   so the system still produces something useful offline.

Selection is deliberately conservative: a topic only qualifies if it is novel
*and* either trending or known-to-work. Repeats are the fastest way to burn a
new channel's retention.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from app.core.logging import get_logger
from app.core.types import PipelineContext

_logger = get_logger("agents.auto")

EVERGREEN_SEEDS: tuple[str, ...] = (
    "how AI video generation actually works",
    "why local-first AI pipelines beat cloud-only for small teams",
    "what nobody explains about diffusion models",
    "the real cost of running open models for a month",
    "three myths about AI content automation",
    "how to build an offline AI workflow without a GPU",
    "why shorts need different pacing than long-form video",
    "what actually changes when you fine-tune a small model",
)

_OVERLAP_LIMIT = 0.6
_RECENT_JOBS_FOR_NOVELTY = 50


@dataclass(frozen=True, slots=True)
class AutoTopic:
    """One topic chosen for production, with provenance."""

    topic: str
    source: str  # "trends" | "evergreen"
    score: float = 0.0
    rationale: str = ""


def _tokens(text: str) -> set[str]:
    """Normalised topic tokens: lowercase, punctuation-free, singularised.

    Singularising trailing 's' (for words longer than 4 chars) makes the
    novelty filter catch "cpu pipelines" vs "cpu pipeline"; imperfect
    stemming only makes the filter marginally more conservative, which is
    the safe direction for a duplicate gate.
    """
    import re

    tokens = set()
    for word in re.findall(r"[a-z0-9]+", text.lower()):
        if len(word) <= 2:
            continue
        if len(word) > 4 and word.endswith("s"):
            word = word[:-1]
        tokens.add(word)
    return tokens


def token_overlap(a: str, b: str) -> float:
    """Jaccard overlap of two topics' normalised word sets."""
    words_a = _tokens(a)
    words_b = _tokens(b)
    if not words_a or not words_b:
        return 0.0
    return len(words_a & words_b) / len(words_a | words_b)


def is_novel(candidate: str, used: list[str], *, limit: float = _OVERLAP_LIMIT) -> bool:
    """True when ``candidate`` is not a near-duplicate of anything in ``used``.

    Two signals count as "already covered":

    * **containment** - every word of the candidate appears in a used topic
      (a trend *phrase* inside a covered *sentence*), and
    * **Jaccard overlap** - near-duplicate sentences.

    Containment matters because trend scans yield short phrases while job
    seeds are full sentences; Jaccard alone would let a covered phrase slip
    through as "novel".
    """
    candidate_words = _tokens(candidate)
    if not candidate_words:
        return True
    for topic in used:
        topic_words = _tokens(topic)
        if not topic_words:
            continue
        if candidate_words <= topic_words:
            return False
        if len(candidate_words & topic_words) / len(candidate_words | topic_words) >= limit:
            return False
    return True


def recent_seed_topics(store, limit: int = _RECENT_JOBS_FOR_NOVELTY) -> list[str]:
    """Seed topics of recent jobs, for novelty filtering."""
    try:
        jobs = store.list_jobs(limit=limit)
    except Exception as exc:  # noqa: BLE001 - novelty is best-effort
        _logger.warning("could not list recent jobs for novelty", extra={"error": str(exc)})
        return []
    topics: list[str] = []
    for job in jobs:
        topic = str(job.get("seed_topic") or "").strip()
        if topic:
            topics.append(topic)
    return topics


def select_auto_topics(
    config,
    store,
    *,
    count: int = 2,
    window_days: int = 7,
    scan=None,
) -> list[AutoTopic]:
    """Pick up to ``count`` production topics without human input.

    ``scan`` (a :class:`~app.research.trends.TrendScan`) is injectable for tests;
    when omitted, a live feed scan runs.
    """
    if count < 1:
        return []

    used = recent_seed_topics(store)
    selected: list[AutoTopic] = []

    candidates = _trend_candidates(config, window_days) if scan is None else _ranked_from_scan(config, scan)
    for topic, score, rationale in candidates:
        if len(selected) >= count:
            break
        if not is_novel(topic, [*used, *[t.topic for t in selected]]):
            continue
        selected.append(AutoTopic(topic=topic, source="trends", score=score, rationale=rationale))

    if len(selected) < count:
        for topic in EVERGREEN_SEEDS:
            if len(selected) >= count:
                break
            if not is_novel(topic, [*used, *[t.topic for t in selected]]):
                continue
            selected.append(
                AutoTopic(
                    topic=topic,
                    source="evergreen",
                    score=0.25,
                    rationale="evergreen fallback (feeds unreachable or exhausted)",
                )
            )

    _logger.info(
        "auto topics selected",
        extra={
            "count": len(selected),
            "sources": [t.source for t in selected],
            "topics": [t.topic for t in selected],
            "recent_jobs_checked": len(used),
        },
    )
    return selected


def _trend_candidates(config, window_days: int) -> list[tuple[str, float, str]]:
    """Live feed scan -> ranked (topic, score, rationale) tuples."""
    from app.agents.topic_discovery import rank_trending_seeds, research_topic_seeds

    try:
        scan = research_topic_seeds(config, window_days=window_days, max_topics=20)
    except Exception as exc:  # noqa: BLE001 - feeds are best-effort
        _logger.warning("trend scan failed; using fallback", extra={"error": str(exc)})
        return []
    if not scan.signals:
        _logger.warning("trend scan returned no signals; using fallback", extra={"entries": scan.entries_seen})
        return []
    _persist_scan(config, scan)
    return _ranked_from_scan(config, scan)


def _ranked_from_scan(config, scan) -> list[tuple[str, float, str]]:
    from app.agents.topic_discovery import rank_trending_seeds

    prior: dict[str, float] = {}
    try:
        from app.analytics import build_analytics_store

        prior = build_analytics_store(config).blended_topic_priors()
    except Exception as exc:  # noqa: BLE001 - priors are best-effort
        _logger.debug("analytics priors unavailable", extra={"error": str(exc)})
    return rank_trending_seeds(scan, prior)


def _persist_scan(config, scan) -> None:
    """Write the scan under data/raw for audit (best-effort)."""
    try:
        target = Path(config.paths.raw) / "trend_scan.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        import json

        target.write_text(json.dumps(scan.to_dict(), indent=2), encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        _logger.debug("trend scan not persisted", extra={"error": str(exc)})


def run_auto_topics(
    config,
    store,
    topics: list[AutoTopic],
    *,
    pipeline_factory=None,
) -> list[tuple[str, str, object]]:
    """Create and run one job per selected topic.

    Returns ``(job_id, topic, context)`` triples; ``context`` is the final
    :class:`PipelineContext` on success and ``None`` on failure. A single bad
    topic is logged and skipped - the batch always finishes.
    """
    from app.agents.orchestrator import build_pipeline
    from app.core.ids import new_id

    if not topics:
        return []
    factory = pipeline_factory or build_pipeline
    pipeline = None
    results: list[tuple[str, str, object]] = []

    for auto_topic in topics:
        job_id = new_id("auto")
        try:
            config.paths.ensure()
            import json

            store.create_job(
                job_id,
                name="auto",
                seed_topic=auto_topic.topic,
                config_json=json.dumps(config.public_dict()),
            )
            store.save_context(
                job_id,
                PipelineContext(
                    job_id=job_id,
                    seed_topic=auto_topic.topic,
                    config_fingerprint=config.fingerprint,
                ),
            )
            if pipeline is None:
                pipeline = factory(config, store)
            _logger.info(
                "auto job starting",
                extra={"job_id": job_id, "topic": auto_topic.topic, "source": auto_topic.source},
            )
            context = pipeline.run(job_id)
            results.append((job_id, auto_topic.topic, context))
        except Exception as exc:  # noqa: BLE001 - batch must survive one failure
            _logger.error(
                "auto job failed; continuing batch",
                extra={"job_id": job_id, "topic": auto_topic.topic, "error": str(exc)},
            )
            results.append((job_id, auto_topic.topic, None))
    return results


def run_auto(
    config,
    store,
    pipeline_factory,
    *,
    count: int = 2,
    window_days: int = 7,
) -> list[dict[str, object]]:
    """Select topics then run them; convenience wrapper for the CLI.

    Returns one record per attempted topic with ``topic``, ``job_id``,
    ``source``, ``status`` ("ok" | "failed") and the final ``context``.
    """
    from app.core.ids import new_id
    from app.core.types import PipelineContext

    topics = select_auto_topics(config, store, count=count, window_days=window_days)
    if not topics:
        _logger.error("no topics selected; nothing to do")
        return []
    triples = run_auto_topics(config, store, topics, pipeline_factory=pipeline_factory)
    results: list[dict[str, object]] = []
    for (job_id, topic, context), auto_topic in zip(triples, topics):
        record: dict[str, object] = {
            "topic": topic,
            "job_id": job_id,
            "source": auto_topic.source,
            "status": "ok" if context is not None else "failed",
        }
        if context is not None:
            record["context"] = context
        results.append(record)
    return results


__all__ = [
    "AutoTopic",
    "EVERGREEN_SEEDS",
    "is_novel",
    "recent_seed_topics",
    "run_auto",
    "run_auto_topics",
    "select_auto_topics",
    "token_overlap",
]