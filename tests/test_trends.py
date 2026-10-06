"""Tests for seedless topic discovery via free feeds."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.research.trends import TrendScanner, TrendSignal, scan_feeds

_SAMPLE_ENTRIES = [
    {
        "title": "Local AI video generation without a GPU",
        "summary": "How small teams CPU-render short-form video with ltx and wan",
        "link": "https://hn.local/1",
        "published": "2026-10-05T10:00:00Z",
    },
    {
        "title": "Wan2.1 vs LTX: which backend for vertical Shorts",
        "summary": "Benchmarking diffusion models on 9:16 video generation",
        "link": "https://hn.local/2",
        "published": "2026-10-04T08:00:00Z",
    },
    {
        "title": "The cost of hosted video generation APIs at scale",
        "summary": "api vs local GPU compute for inference",
        "link": "https://hn.local/3",
        "published": "2026-10-03T12:00:00Z",
    },
    {
        "title": "Show HN: 100% offline content pipeline in Python",
        "summary": "local tts + local image gen + ffmpeg editing",
        "link": "https://hn.local/4",
        "published": "2026-10-05T18:00:00Z",
    },
]


def test_scan_ranks_recurring_recent_topics() -> None:
    scan = TrendScanner(window_days=7).scan(_SAMPLE_ENTRIES, feeds_scanned=4)
    topics = [s.topic for s in scan.signals]
    assert "video" in topics
    assert "local" in topics
    top = scan.top(3)
    assert len(top) == 3
    scores = [s.score for s in top]
    assert scores[0] >= scores[-1]
    assert all(s.frequency >= 1 for s in top)


def test_recency_weighting_favours_new_entries() -> None:
    old_entry = {
        "title": "AI video tools",
        "summary": "ai video",
        "link": "x",
        "published": (datetime.now(UTC) - timedelta(days=20)).isoformat(),
    }
    new_entry = {
        "title": "AI video tools",
        "summary": "ai video",
        "link": "x",
        "published": datetime.now(UTC).isoformat(),
    }
    scan_old = TrendScanner(window_days=7).scan([old_entry], feeds_scanned=1)
    scan_new = TrendScanner(window_days=7).scan([new_entry], feeds_scanned=1)
    new_score = next(s.recency_score for s in scan_new.signals if s.topic == "video")
    old_score = next(s.recency_score for s in scan_old.signals if s.topic == "video")
    assert new_score > old_score


def test_phrase_extraction_uses_whitelist_and_stopwords() -> None:
    scanner = TrendScanner()
    phrases = scanner._phrases(
        "New gpu benchmarks for local diffusion, fine-tuning llms, and pipeline design"
    )
    assert "gpu" in phrases or "diffusion" in phrases
    assert "and" not in phrases
    assert "new" not in phrases
    assert any(" " in p for p in phrases)  # bigrams present


def test_scan_is_deterministic_for_same_input() -> None:
    scan_a = TrendScanner(window_days=7).scan(_SAMPLE_ENTRIES, feeds_scanned=4)
    scan_b = TrendScanner(window_days=7).scan(_SAMPLE_ENTRIES, feeds_scanned=4)
    assert [s.topic for s in scan_a.signals] == [s.topic for s in scan_b.signals]
    assert [s.score for s in scan_a.signals] == [s.score for s in scan_b.signals]


def test_ignores_very_short_phrases() -> None:
    scan = TrendScanner().scan(
        [{"title": "hi ai ok", "summary": "", "link": "x", "published": "2026-10-05T00:00:00Z"}],
        feeds_scanned=1,
    )
    assert all(len(s.topic) >= 4 for s in scan.signals)


def test_scan_feeds_wrapper() -> None:
    def _fetch():
        return list(_SAMPLE_ENTRIES)

    scan = scan_feeds(_fetch, window_days=7, max_topics=5)
    assert len(scan.signals) == 5
    assert scan.entries_seen == len(_SAMPLE_ENTRIES)


def test_rank_trending_seeds_folds_channel_priors() -> None:
    from app.agents.topic_discovery import rank_trending_seeds

    scan = TrendScanner(window_days=7).scan(_SAMPLE_ENTRIES, feeds_scanned=4)
    ranked_plain = rank_trending_seeds(scan)
    ranked_prior = rank_trending_seeds(scan, {"gpu": 0.9})

    plain_score = dict((topic, score) for topic, score, _ in ranked_plain)
    prior_score = dict((topic, score) for topic, score, _ in ranked_prior)
    if "gpu" in plain_score:
        assert prior_score["gpu"] >= plain_score["gpu"]
    assert len(ranked_prior) == len(ranked_plain)


def test_empty_entries_give_empty_scan() -> None:
    scan = TrendScanner().scan([], feeds_scanned=0)
    assert scan.signals == ()
    assert scan.entries_seen == 0


def test_bad_published_dates_fall_back_gracefully() -> None:
    scan = TrendScanner().scan(
        [{"title": "pipeline tooling", "summary": "", "link": "x", "published": "not-a-date"}],
        feeds_scanned=1,
    )
    assert isinstance(scan.signals, tuple)


def test_trend_signal_math() -> None:
    sig = TrendSignal(topic="x", score=0.5, frequency=3, recency_score=0.9)
    assert sig.priority() == 0.5