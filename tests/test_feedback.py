"""Tests for the offline analytics feedback loop.

The loop this platform exists to close: completed jobs feed back into topic
selection via quality-scored outcomes (retention proxies) until real YouTube
analytics take over. All tests are hermetic.
"""

from __future__ import annotations

import pytest

from app.analytics import AnalyticsStore, build_analytics_store
from app.core.providers.base import PerformanceSnapshot
from app.core.ids import utcnow_iso


def _store(config) -> AnalyticsStore:
    return build_analytics_store(config)


def test_record_outcome_and_laplace_priors(config) -> None:
    store = _store(config)
    store.record_outcome(job_id="j1", topic="cpu pipelines", quality_score=0.9, quality_passed=True, duration_seconds=44)
    store.record_outcome(job_id="j2", topic="cpu pipelines", quality_score=1.0, quality_passed=True, duration_seconds=45)
    store.record_outcome(job_id="j3", topic="bad topic", quality_score=0.2, quality_passed=False, duration_seconds=10)

    priors = store.outcome_priors()
    # Laplace smoothing: (sum + 0.5) / (n + 1)
    assert priors["cpu pipelines"] == pytest.approx((1.9 + 0.5) / 3.0, abs=1e-3)
    assert priors["bad topic"] == pytest.approx((0.2 + 0.5) / 2.0, abs=1e-3)
    assert priors["cpu pipelines"] > priors["bad topic"]


def test_outcome_clamps_scores(config) -> None:
    store = _store(config)
    store.record_outcome(job_id="j", topic="t", quality_score=7.5)  # out of range
    priors = store.outcome_priors()
    assert 0.0 <= priors["t"] <= 1.0


def test_blended_priors_weight_real_over_proxy(config) -> None:
    store = _store(config)
    # real analytics: strong hook score for the topic
    store.record(
        PerformanceSnapshot(
            video_id="v1",
            views=1000,
            likes=50,
            comments=5,
            click_through_rate=0.10,
            average_percentage_viewed=0.55,
            retrieved_at=utcnow_iso(),
        ),
        job_id="job_v1",
        topic="real topic",
    )
    # proxy outcome: mediocre quality for the same topic
    store.record_outcome(job_id="o1", topic="real topic", quality_score=0.2)

    blended = store.blended_topic_priors()
    real = store.topic_performance()["real topic"]
    proxy = store.outcome_priors()["real topic"]
    expected = (2.0 * real + proxy) / 3.0
    assert blended["real topic"] == pytest.approx(expected, abs=1e-4)
    assert blended["real topic"] > proxy, "real analytics must dominate the blend"


def test_blended_priors_with_only_proxy_data(config) -> None:
    store = _store(config)
    store.record_outcome(job_id="o1", topic="proxy only", quality_score=0.8)
    blended = store.blended_topic_priors()
    # Laplace: proxy prior = (0.8 + 0.5) / (1 + 1) = 0.65; blended = 0.65 / 3
    expected = store.outcome_priors()["proxy only"] / 3.0
    assert blended["proxy only"] == pytest.approx(expected, abs=1e-4)


def test_pipeline_records_outcome_after_quality(config) -> None:
    """Integration: a completed pipeline feeds its outcome into the store."""
    from app.agents import JobStore, build_pipeline
    from app.core.ids import new_id
    from app.core.types import PipelineContext

    store = JobStore(config.paths.jobs_db)
    job_id = new_id("fb")
    store.create_job(job_id, "short", "feedback loop topic")
    store.save_context(
        job_id,
        PipelineContext(job_id=job_id, seed_topic="feedback loop topic", config_fingerprint=config.fingerprint),
    )
    pipeline = build_pipeline(config, store)
    context = pipeline.run(job_id)

    analytics = _store(config)
    priors = analytics.outcome_priors()
    assert "feedback loop topic" in priors
    assert 0.0 < priors["feedback loop topic"] <= 1.0
    assert context.quality is not None


def test_auto_selection_uses_blended_priors(config) -> None:
    """A topic that previously produced high quality ranks higher."""
    from app.agents.auto import select_auto_topics
    from app.agents.job_store import JobStore
    from app.research.trends import TrendScan, TrendSignal

    analytics = _store(config)
    analytics.record_outcome(job_id="good", topic="great topic", quality_score=1.0)
    analytics.record_outcome(job_id="bad", topic="weak topic", quality_score=0.05)

    scan = TrendScan(
        signals=(
            TrendSignal(topic="weak topic", score=0.50, frequency=3, recency_score=0.8),
            TrendSignal(topic="great topic", score=0.50, frequency=3, recency_score=0.8),
        ),
        scanned_at="2026-01-01T00:00:00",
        feeds_scanned=1,
        entries_seen=5,
        window_days=7,
    )
    jobs = JobStore(config.paths.jobs_db)
    topics = select_auto_topics(config, jobs, count=2, scan=scan)
    ranked = [t.topic for t in topics]
    assert ranked[0] == "great topic", "quality history must boost the ranking"
    assert set(ranked) == {"great topic", "weak topic"}


def test_outcome_recording_failure_never_fails_pipeline(config, monkeypatch) -> None:
    from app.agents import JobStore, build_pipeline
    from app.core.ids import new_id
    from app.core.types import PipelineContext

    def boom(*args, **kwargs):
        raise RuntimeError("analytics db locked")

    monkeypatch.setattr("app.analytics.build_analytics_store", boom)
    store = JobStore(config.paths.jobs_db)
    job_id = new_id("fbfail")
    store.create_job(job_id, "short", "outcome failure topic")
    store.save_context(
        job_id,
        PipelineContext(job_id=job_id, seed_topic="outcome failure topic", config_fingerprint=config.fingerprint),
    )
    pipeline = build_pipeline(config, store)
    context = pipeline.run(job_id)  # must complete despite the analytics failure
    assert context.final_video is not None