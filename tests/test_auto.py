"""Tests for the autonomous topic selection and batch runner."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.agents.auto import (
    EVERGREEN_SEEDS,
    AutoTopic,
    is_novel,
    recent_seed_topics,
    run_auto_topics,
    select_auto_topics,
    token_overlap,
)
from app.agents.job_store import JobStore
from app.research.trends import TrendScan, TrendScanner


def _scan_from_titles(titles: list[str]) -> TrendScan:
    entries = [
        {"title": title, "summary": "", "link": f"https://feed/{i}", "published": ""}
        for i, title in enumerate(titles)
    ]
    return TrendScanner(window_days=7).scan(entries, feeds_scanned=1)


# --------------------------------------------------------------------------- #
# novelty math
# --------------------------------------------------------------------------- #
def test_token_overlap_detects_duplicates() -> None:
    a = "how ai video generation works"
    same = "AI video generation: how it works"
    different = "piper text to speech on cpu"
    assert token_overlap(a, same) > 0.6
    assert token_overlap(a, different) < 0.2


def test_is_novel_rejects_near_duplicates() -> None:
    used = ["local ai video generation pipelines"]
    assert not is_novel("local ai video generation pipeline", used)
    assert is_novel("vertical shorts pacing tips", used)


def test_is_novel_handles_empty_history() -> None:
    assert is_novel("anything at all", [])
    assert is_novel("", ["something"])


# --------------------------------------------------------------------------- #
# selection
# --------------------------------------------------------------------------- #
def test_selects_trend_topics_with_priors_applied(config) -> None:
    store = JobStore(config.paths.jobs_db)
    scan = _scan_from_titles(
        [
            "ai video pipelines keep winning",
            "ai video pipelines keep winning",
            "local gpu inference benchmarks",
            "local gpu inference benchmarks",
        ]
    )
    topics = select_auto_topics(config, store, count=2, scan=scan)
    assert len(topics) == 2
    assert all(t.source == "trends" for t in topics)
    assert all(t.score > 0 for t in topics)


def test_novelty_filter_blocks_recent_jobs(config) -> None:
    """A trend signal too similar to a covered topic falls back to evergreen."""
    from app.research.trends import TrendSignal

    store = JobStore(config.paths.jobs_db)
    store.create_job("job_used", "short", "video generation explained")
    scan = TrendScan(
        signals=(TrendSignal(topic="video generation", score=0.9, frequency=5, recency_score=1.0),),
        scanned_at="2026-01-01T00:00:00",
        feeds_scanned=2,
        entries_seen=10,
        window_days=7,
    )
    topics = select_auto_topics(config, store, count=1, scan=scan)
    assert len(topics) == 1
    # "video generation" vs "video generation explained" = 0.67 overlap -> blocked
    assert topics[0].source == "evergreen"


def test_novel_trend_topic_is_selected(config) -> None:
    from app.research.trends import TrendSignal

    store = JobStore(config.paths.jobs_db)
    scan = TrendScan(
        signals=(TrendSignal(topic="quantum error correction", score=0.9, frequency=4, recency_score=1.0),),
        scanned_at="2026-01-01T00:00:00",
        feeds_scanned=2,
        entries_seen=10,
        window_days=7,
    )
    topics = select_auto_topics(config, store, count=1, scan=scan)
    assert topics[0].source == "trends"
    assert topics[0].topic == "quantum error correction"


def test_falls_back_to_evergreen_when_scan_is_empty(config) -> None:
    store = JobStore(config.paths.jobs_db)
    empty_scan = TrendScan(
        signals=(),
        scanned_at="2026-01-01T00:00:00",
        feeds_scanned=0,
        entries_seen=0,
        window_days=7,
    )
    topics = select_auto_topics(config, store, count=3, scan=empty_scan)
    assert len(topics) == 3
    assert all(t.source == "evergreen" for t in topics)
    assert all(t.topic in EVERGREEN_SEEDS for t in topics)


def test_evergreen_never_repeats_within_or_across_jobs(config) -> None:
    store = JobStore(config.paths.jobs_db)
    empty_scan = TrendScan(
        signals=(), scanned_at="t", feeds_scanned=0, entries_seen=0, window_days=7
    )
    first = select_auto_topics(config, store, count=2, scan=empty_scan)
    for topic in first:
        store.create_job(f"job_{abs(hash(topic.topic)) % 10**8}", "short", topic.topic)
    second = select_auto_topics(config, store, count=2, scan=empty_scan)
    first_topics = {t.topic for t in first}
    second_topics = {t.topic for t in second}
    assert not (first_topics & second_topics), "evergreen fallback must not repeat topics"


def test_count_zero_returns_nothing(config) -> None:
    store = JobStore(config.paths.jobs_db)
    assert select_auto_topics(config, store, count=0, scan=None) == []


def test_recent_seed_topics_reads_store(config) -> None:
    store = JobStore(config.paths.jobs_db)
    store.create_job("job_a", "short", "topic a")
    store.create_job("job_b", "short", "topic b")
    store.create_job("job_c", "short", "")  # empty seeds are skipped
    topics = recent_seed_topics(store)
    assert "topic a" in topics and "topic b" in topics
    assert all(topic for topic in topics)


# --------------------------------------------------------------------------- #
# batch runner
# --------------------------------------------------------------------------- #
def test_run_auto_topics_creates_and_runs_jobs(config) -> None:
    store = JobStore(config.paths.jobs_db)
    config.pipeline.stop_after = "scripting"
    topics = [
        AutoTopic(topic="alpha topic for testing", source="trends", score=0.5, rationale="r1"),
        AutoTopic(topic="beta topic for testing", source="trends", score=0.4, rationale="r2"),
    ]

    from app.agents.orchestrator import build_pipeline

    results = run_auto_topics(config, store, topics, pipeline_factory=build_pipeline)
    assert len(results) == 2
    ok = [(job_id, ctx) for job_id, _, ctx in results if ctx is not None]
    assert len(ok) == 2, "both jobs should complete through scripting"
    for job_id, context in ok:
        assert context.script is not None
        assert store.get_job(job_id)["seed_topic"]


def test_run_auto_topics_survives_a_failure(config, monkeypatch) -> None:
    store = JobStore(config.paths.jobs_db)
    config.pipeline.stop_after = "scripting"
    topics = [
        AutoTopic(topic="good topic that works", source="trends", score=0.5, rationale=""),
        AutoTopic(topic="bad topic that explodes", source="trends", score=0.4, rationale=""),
    ]

    from app.agents import orchestrator as orch

    original = orch.Pipeline.run
    calls = {"n": 0}

    def flaky(self, job_id, *, stop_after=None):
        calls["n"] += 1
        if "explode" in self.store.get_job(job_id)["seed_topic"]:
            raise RuntimeError("simulated topic failure")
        return original(self, job_id, stop_after=stop_after)

    monkeypatch.setattr(orch.Pipeline, "run", flaky)
    results = run_auto_topics(config, store, topics, pipeline_factory=orch.build_pipeline)
    assert len(results) == 2
    statuses = [ctx is not None for _, _, ctx in results]
    assert statuses == [True, False], "one success, one recorded failure - batch continued"


def test_run_auto_topics_with_no_topics_is_a_noop(config) -> None:
    store = JobStore(config.paths.jobs_db)
    from app.agents.orchestrator import build_pipeline

    assert run_auto_topics(config, store, [], pipeline_factory=build_pipeline) == []


# --------------------------------------------------------------------------- #
# live command (hermetic: evergreen path, no network)
# --------------------------------------------------------------------------- #
def test_auto_evergreen_full_run_through_quality(config, monkeypatch, tmp_path: Path) -> None:
    """Offline end-to-end: evergreen fallback feeds a real pipeline to completion."""
    import json

    from app.agents import JobStore, build_pipeline
    from app.agents.auto import run_auto_topics, select_auto_topics
    from app.core.ids import new_id
    from app.core.types import PipelineContext

    monkeypatch.setattr(
        "app.agents.auto._trend_candidates",
        lambda config, window_days: [],
    )
    store = JobStore(config.paths.jobs_db)
    topics = select_auto_topics(config, store, count=1)
    assert topics and topics[0].source == "evergreen"

    results = run_auto_topics(config, store, topics, pipeline_factory=build_pipeline)
    job_id, _, context = results[0]
    assert context is not None
    assert context.final_video is not None
    assert Path(context.final_video.path).is_file()
    assert context.quality is not None and context.quality.passed

# --------------------------------------------------------------------------- #
# continuous operation (--repeat)
# --------------------------------------------------------------------------- #
def test_auto_repeat_runs_multiple_batches(config, monkeypatch, tmp_path: Path) -> None:
    """--repeat N re-discovers N times; batches compound outcomes into priors."""
    import types as _types

    from app.agents import auto as auto_mod
    from main import _run_auto_batch

    calls = {"selects": 0, "runs": 0}

    def fake_select(cfg, store, *, count, window_days, scan=None):
        calls["selects"] += 1
        return [
            auto_mod.AutoTopic(
                topic=f"repeat topic {calls['selects']}",
                source="evergreen",
                score=0.3,
                rationale="test",
            )
        ]

    def fake_run(cfg, store, topics, *, pipeline_factory=None):
        calls["runs"] += 1
        return [(f"job_{calls['runs']}", t.topic, _types.SimpleNamespace(done=True)) for t in topics]

    monkeypatch.setattr(auto_mod, "select_auto_topics", fake_select)
    monkeypatch.setattr(auto_mod, "run_auto_topics", fake_run)

    args = _types.SimpleNamespace(
        count=1, window_days=7, stop_after="scripting", repeat=3, sleep_minutes=0
    )
    ok, produced = _run_auto_batch(args)
    assert ok == 1 and produced == 1
    # _run_auto_batch is one batch; the cmd_auto loop calls it per repeat
    assert calls["selects"] == 1 and calls["runs"] == 1

    # the full command loop: repeat=3 must select 3 times (fresh discovery each)
    calls["selects"] = 0
    calls["runs"] = 0
    import main as main_mod

    monkeypatch.setattr(main_mod, "_run_auto_batch", lambda a: _record_batch(a, calls))
    exit_code = main_mod.cmd_auto(
        _types.SimpleNamespace(
            count=1, window_days=7, stop_after="scripting", repeat=3, sleep_minutes=0
        )
    )
    assert exit_code == 0
    assert calls["selects"] == 3, "each repeat must re-discover"
    assert calls["runs"] == 3


def _record_batch(args, calls) -> tuple[int, int]:
    calls["selects"] += 1
    calls["runs"] += 1
    return 1, 1


def test_auto_repeat_interrupt_returns_cleanly(config, monkeypatch, tmp_path: Path) -> None:
    import types as _types

    import main as main_mod

    state = {"n": 0}

    def flaky_batch(args):
        state["n"] += 1
        if state["n"] == 2:
            raise KeyboardInterrupt()
        return 1, 1

    monkeypatch.setattr(main_mod, "_run_auto_batch", flaky_batch)
    exit_code = main_mod.cmd_auto(
        _types.SimpleNamespace(
            count=1, window_days=7, stop_after="", repeat=5, sleep_minutes=0
        )
    )
    assert exit_code == 0, "completed work must be reported as success"
    assert state["n"] == 2
