"""Analytics stage: fetch performance, store it, and feed topic selection.

The loop the platform exists to close:

    upload -> collect snapshots -> score topics -> pick better topics

Storage is SQLite (``jobs/analytics.db``): queryable, zero-ops, and portable to
Postgres later. The mock provider returns synthetic snapshots so the feedback
signal can be developed and tested before a single real video exists.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path

from app.core.config import Config
from app.core.enums import Capability
from app.core.errors import ConfigError
from app.core.ids import stable_hash, utcnow_iso
from app.core.logging import get_logger
from app.core.providers.base import (
    AnalyticsProvider,
    PerformanceSnapshot,
)
from app.core.providers.registry import register

_logger = get_logger("analytics")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS snapshots (
    video_id      TEXT NOT NULL,
    title         TEXT,
    job_id        TEXT,
    topic         TEXT,
    retrieved_at  TEXT NOT NULL,
    views         INTEGER DEFAULT 0,
    likes         INTEGER DEFAULT 0,
    comments      INTEGER DEFAULT 0,
    shares        INTEGER DEFAULT 0,
    watch_minutes REAL DEFAULT 0,
    avg_view_sec  REAL DEFAULT 0,
    impressions   INTEGER DEFAULT 0,
    ctr           REAL DEFAULT 0,
    avg_pct       REAL DEFAULT 0,
    subs_delta    INTEGER DEFAULT 0,
    engagement    REAL DEFAULT 0,
    hook_score    REAL DEFAULT 0,
    PRIMARY KEY (video_id, retrieved_at)
);
CREATE TABLE IF NOT EXISTS topic_stats (
    topic      TEXT PRIMARY KEY,
    impressions INTEGER DEFAULT 0,
    views      INTEGER DEFAULT 0,
    hook_sum   REAL DEFAULT 0,
    samples    INTEGER DEFAULT 0,
    updated_at TEXT
);
CREATE TABLE IF NOT EXISTS job_outcomes (
    job_id        TEXT PRIMARY KEY,
    topic         TEXT NOT NULL,
    profile       TEXT,
    quality_score REAL DEFAULT 0,
    quality_passed INTEGER DEFAULT 0,
    duration_seconds REAL DEFAULT 0,
    completed_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_outcomes_topic ON job_outcomes(topic);
"""


class AnalyticsStore:
    """SQLite persistence for performance snapshots and per-topic aggregates."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def record(
        self,
        snapshot: PerformanceSnapshot,
        *,
        job_id: str = "",
        topic: str = "",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO snapshots
                   (video_id, title, job_id, topic, retrieved_at, views, likes, comments,
                    shares, watch_minutes, avg_view_sec, impressions, ctr, avg_pct,
                    subs_delta, engagement, hook_score)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    snapshot.video_id,
                    snapshot.title,
                    job_id,
                    topic,
                    snapshot.retrieved_at or utcnow_iso(),
                    snapshot.views,
                    snapshot.likes,
                    snapshot.comments,
                    snapshot.shares,
                    snapshot.watch_time_minutes,
                    snapshot.average_view_duration_seconds,
                    snapshot.impressions,
                    snapshot.click_through_rate,
                    snapshot.average_percentage_viewed,
                    snapshot.subscriber_delta,
                    snapshot.engagement_rate,
                    snapshot.hook_performance(),
                ),
            )
            if topic:
                conn.execute(
                    """INSERT INTO topic_stats (topic, impressions, views, hook_sum, samples, updated_at)
                       VALUES (?,?,?,?,1,?)
                       ON CONFLICT(topic) DO UPDATE SET
                         impressions = impressions + excluded.impressions,
                         views = views + excluded.views,
                         hook_sum = hook_sum + excluded.hook_sum,
                         samples = samples + 1,
                         updated_at = excluded.updated_at""",
                    (topic, snapshot.impressions, snapshot.views, snapshot.hook_performance(), utcnow_iso()),
                )

    def record_outcome(
        self,
        *,
        job_id: str,
        topic: str,
        profile: str = "short",
        quality_score: float = 0.0,
        quality_passed: bool = False,
        duration_seconds: float = 0.0,
    ) -> None:
        """Persist one completed job's internal outcome as a retention proxy.

        Before any video is published, quality is the only measurable signal
        of how a topic's production went; it seeds the feedback loop that
        real YouTube analytics will later dominate.
        """
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO job_outcomes
                   (job_id, topic, profile, quality_score, quality_passed,
                    duration_seconds, completed_at)
                   VALUES (?,?,?,?,?,?,?)""",
                (
                    job_id,
                    topic,
                    profile,
                    round(max(0.0, min(float(quality_score), 1.0)), 4),
                    int(quality_passed),
                    round(float(duration_seconds), 3),
                    utcnow_iso(),
                ),
            )

    def outcome_priors(self) -> dict[str, float]:
        """Laplace-smoothed mean quality per topic from recorded outcomes."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT topic, SUM(quality_score), COUNT(*) FROM job_outcomes GROUP BY topic"
            ).fetchall()
        return {
            str(topic): round((float(total) + 0.5) / (int(count) + 1), 4)
            for topic, total, count in rows
        }

    def blended_topic_priors(self) -> dict[str, float]:
        """Combine real analytics with proxy outcomes, real evidence dominant.

        Weighting is 2:1 (real:proxy) per topic when both exist; a topic with
        only proxy data still gets its (damped) signal so the loop works
        before anything is ever published.
        """
        real = self.topic_performance()
        proxy = self.outcome_priors()
        blended: dict[str, float] = {}
        for topic in set(real) | set(proxy):
            real_score = real.get(topic, 0.0)
            proxy_score = proxy.get(topic, 0.0)
            blended[topic] = round((2.0 * real_score + proxy_score) / 3.0, 6)
        return blended

    def topic_performance(self) -> dict[str, float]:
        """Mean hook score per topic - the prior used by topic selection."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT topic, hook_sum / MAX(samples, 1) FROM topic_stats WHERE topic != ''"
            ).fetchall()
        return {topic: round(float(value), 6) for topic, value in rows}

    def latest_snapshots(self, limit: int = 50) -> list[dict[str, object]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM snapshots ORDER BY retrieved_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(row) for row in rows]


@register(
    Capability.ANALYTICS,
    "mock",
    description="Synthetic performance snapshots (deterministic, offline)",
)
class MockAnalyticsProvider(AnalyticsProvider):
    """Generates plausible snapshots so the feedback loop is testable for free."""

    name = "mock"

    def __init__(self, seed: int = 7) -> None:
        self.seed = seed

    def fetch(
        self,
        video_ids: Sequence[str] = (),
        *,
        since_days: int = 28,
    ) -> list[PerformanceSnapshot]:
        if not video_ids:
            return []
        snapshots: list[PerformanceSnapshot] = []
        for index, video_id in enumerate(video_ids):
            rng_value = stable_hash(video_id, self.seed) % 1000 / 1000.0
            views = int(400 + rng_value * 9000)
            ctr = round(0.03 + (rng_value % 0.09), 4)
            snapshots.append(
                PerformanceSnapshot(
                    video_id=video_id,
                    title=f"video {index + 1}",
                    published_at=utcnow_iso(),
                    views=views,
                    likes=int(views * 0.05),
                    comments=int(views * 0.008),
                    shares=int(views * 0.004),
                    watch_time_minutes=round(views * 0.4 / 60, 2),
                    average_view_duration_seconds=round(18 + rng_value * 20, 2),
                    impressions=int(views / max(ctr, 0.01)),
                    click_through_rate=ctr,
                    impressions_click_through_rate=ctr,
                    average_percentage_viewed=round(35 + rng_value * 30, 2),
                    subscriber_delta=int(views * 0.002),
                    retrieved_at=utcnow_iso(),
                )
            )
        _logger.info("mock analytics fetched", extra={"videos": len(snapshots)})
        return snapshots


@register(
    Capability.ANALYTICS,
    "youtube",
    description="YouTube Analytics API (OAuth, read-only)",
)
class YouTubeAnalyticsProvider(AnalyticsProvider):
    """Real analytics reader. Same gating rules as publishing."""

    name = "youtube"

    def __init__(self, *, refresh_token: str = "", channel_id: str = "", enabled: bool = False) -> None:
        self.refresh_token = refresh_token
        self.channel_id = channel_id
        self.enabled = enabled

    def fetch(
        self,
        video_ids: Sequence[str] = (),
        *,
        since_days: int = 28,
    ) -> list[PerformanceSnapshot]:
        if not self.enabled:
            raise ConfigError(
                "analytics is disabled; set YAF_PIPELINE_ENABLE_ANALYTICS=true and "
                "YAF_ANALYTICS_PROVIDER=youtube with OAuth credentials (Phase 3)"
            )
        raise NotImplementedError(
            "YouTube Analytics adapter is Phase 3 work: reports.query with "
            "ids=channel==MINE, metrics=views,estimatedMinutesWatched,averageViewDuration"
        )


class AnalyticsService:
    """Fetches snapshots and updates the store (the loop's write side)."""

    def __init__(self, provider: AnalyticsProvider, store: AnalyticsStore, config: Config) -> None:
        self.provider = provider
        self.store = store
        self.config = config

    def collect(
        self,
        video_ids: Sequence[str] = (),
        *,
        job_id: str = "",
        topic: str = "",
        since_days: int = 28,
    ) -> list[PerformanceSnapshot]:
        snapshots = self.provider.fetch(video_ids, since_days=since_days)
        for snapshot in snapshots:
            self.store.record(snapshot, job_id=job_id, topic=topic)
        if snapshots:
            _logger.info(
                "analytics recorded",
                extra={"snapshots": len(snapshots), "job_id": job_id, "topic": topic},
            )
        return snapshots

    def topic_prior(self) -> dict[str, float]:
        """Historic hook performance per topic, used to bias future selection."""
        return self.store.topic_performance()

    def export_json(self, path: Path) -> Path:
        payload = {
            "topics": self.store.topic_performance(),
            "snapshots": self.store.latest_snapshots(),
        }
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return path


def build_analytics_service(config: Config) -> AnalyticsService:
    from app.core.providers.registry import get_typed

    provider = get_typed(Capability.ANALYTICS, config.providers.analytics, AnalyticsProvider)
    store = AnalyticsStore(config.paths.jobs_root / "analytics.db")
    return AnalyticsService(provider, store, config)


def build_analytics_store(config: Config) -> AnalyticsStore:
    return AnalyticsStore(config.paths.jobs_root / "analytics.db")


__all__ = [
    "AnalyticsService",
    "AnalyticsStore",
    "MockAnalyticsProvider",
    "YouTubeAnalyticsProvider",
    "build_analytics_service",
    "build_analytics_store",
]