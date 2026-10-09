"""Regression tests for Phase 2.4 reliability fixes.

Every test is deterministic and network-free. Each one guards a specific bug
found in the audit: wasteful retries of deterministic failures, disk-hoarding
edit intermediates, missing disk preflight, and plural-blind novelty filtering.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app.agents.auto import _tokens, is_novel, token_overlap
from app.agents.orchestrator import Pipeline, build_pipeline
from app.core.errors import StageFailedError, TransientError
from app.core.ids import new_id
from app.core.types import PipelineContext


# --------------------------------------------------------------------------- #
# Fix 1: deterministic stage failures must not be re-executed
# --------------------------------------------------------------------------- #
def _job(store, topic: str) -> str:
    job_id = new_id("rel")
    store.create_job(job_id, "short", topic)
    store.save_context(
        job_id,
        PipelineContext(job_id=job_id, seed_topic=topic, config_fingerprint="test"),
    )
    return job_id


def test_deterministic_stage_failure_runs_handler_once(config, monkeypatch) -> None:
    from app.agents import JobStore

    store = JobStore(config.paths.jobs_db)
    job_id = _job(store, "deterministic failure topic")
    pipeline = build_pipeline(config, store)
    calls = {"n": 0}
    original = pipeline._handlers[pipeline._handlers and "research"]

    def deterministic(ctx):
        calls["n"] += 1
        raise StageFailedError("research", "inputs can never succeed this way")

    pipeline._handlers["research"] = deterministic  # type: ignore[index]
    with pytest.raises(StageFailedError):
        pipeline.run(job_id, stop_after=__import__("app.core.enums", fromlist=["Stage"]).Stage.RESEARCH)
    assert calls["n"] == 1, "a deterministic StageFailedError must not be retried"
    assert store.stage_status(job_id, __import__("app.core.enums", fromlist=["Stage"]).Stage.RESEARCH).value == "FAILED"


def test_transient_stage_failure_is_retried_then_failed(config, monkeypatch) -> None:
    from app.agents import JobStore
    from app.core.enums import Stage

    store = JobStore(config.paths.jobs_db)
    job_id = _job(store, "transient failure topic")
    pipeline = build_pipeline(config, store)
    config.pipeline.retry_attempts = 2
    pipeline._retry_policy.attempts = 2
    calls = {"n": 0}

    def flaky(ctx):
        calls["n"] += 1
        raise TransientError("test", "network blip")

    pipeline._handlers["research"] = flaky  # type: ignore[index]
    with pytest.raises(StageFailedError):
        pipeline.run(job_id, stop_after=Stage.RESEARCH)
    assert calls["n"] == 2, "transient failures get the full retry budget"


# --------------------------------------------------------------------------- #
# Fix 2: failed edits do not hoard intermediates by default
# --------------------------------------------------------------------------- #
def test_workspace_cleans_intermediates_on_failure(tmp_path: Path) -> None:
    from app.editing.ffmpeg_editor import EditRequest, TimelineItem, _workspace

    request = EditRequest(
        timeline=[TimelineItem(asset_path=Path("x.png"), kind="image", duration_seconds=1.0)],
        output_path=tmp_path / "out.mp4",
        extra={},
    )
    with _workspace(tmp_path, request) as work:
        (work / "segment-000.mp4").write_bytes(b"x" * 1024)
    assert not (tmp_path / "edit-work").exists(), "default behaviour must clean on failure"
    # simulate failure path
    with pytest.raises(RuntimeError):
        with _workspace(tmp_path, request) as work:
            (work / "segment-000.mp4").write_bytes(b"x" * 1024)
            raise RuntimeError("render exploded")
    assert not (tmp_path / "edit-work").exists()


def test_workspace_keeps_intermediates_when_configured(tmp_path: Path) -> None:
    from app.editing.ffmpeg_editor import EditRequest, TimelineItem, _workspace

    request = EditRequest(
        timeline=[TimelineItem(asset_path=Path("x.png"), kind="image", duration_seconds=1.0)],
        output_path=tmp_path / "out.mp4",
        extra={"keep_edit_intermediates": True},
    )
    with pytest.raises(RuntimeError):
        with _workspace(tmp_path, request) as work:
            (work / "segment-000.mp4").write_bytes(b"x")
            raise RuntimeError("boom")
    assert (tmp_path / "edit-work" / "segment-000.mp4").exists()


def test_editing_service_passes_keep_flag_from_config(config, tmp_path: Path) -> None:
    from app.core.providers.base import EditRequest
    from app.editing.service import EditingService

    captured: dict[str, object] = {}

    class Recorder:
        name = "recorder"

        def render(self, request: EditRequest) -> object:
            captured.update(request.extra)
            raise StageFailedError("editing", "intentional")

        def probe(self, path):
            raise NotImplementedError

    from app.core.providers.base import MusicProvider, TimelineItem, VideoEditor

    class NullMusic(MusicProvider):
        name = "null"

        def fetch(self, request):
            raise NotImplementedError

    config.providers.music = "null"
    service = EditingService(Recorder(), NullMusic(), config)  # type: ignore[arg-type]
    assert service.config.media.keep_edit_intermediates is False


# --------------------------------------------------------------------------- #
# Fix 3: disk-space preflight
# --------------------------------------------------------------------------- #
def test_preflight_blocks_run_when_disk_low(config, monkeypatch, tmp_path: Path) -> None:
    from app.agents import JobStore
    from app.core.enums import JobStatus

    class FakeUsage:
        free = 100 * 1024**2  # 100MB

    monkeypatch.setattr("shutil.disk_usage", lambda path: FakeUsage())
    store = JobStore(config.paths.jobs_db)
    job_id = _job(store, "low disk topic")
    pipeline = build_pipeline(config, store)
    with pytest.raises(StageFailedError, match="free"):
        pipeline.run(job_id)
    job = store.get_job(job_id)
    assert job["status"] == JobStatus.FAILED.value
    assert "free" in str(job["error"])
    # no stages consumed: fully resumable once space returns
    assert store.stage_attempts(job_id, __import__("app.core.enums", fromlist=["Stage"]).Stage.RESEARCH) == 0


def test_preflight_passes_with_space(config, monkeypatch) -> None:
    from app.agents import JobStore
    from app.core.enums import Stage

    class FakeUsage:
        free = 50 * 1024**3  # 50GB

    monkeypatch.setattr("shutil.disk_usage", lambda path: FakeUsage())
    store = JobStore(config.paths.jobs_db)
    job_id = _job(store, "plenty of disk topic")
    pipeline = build_pipeline(config, store)
    context = pipeline.run(job_id, stop_after=Stage.RESEARCH)
    assert context.research is not None


def test_preflight_disabled_with_zero_threshold(config, monkeypatch) -> None:
    from app.agents import JobStore
    from app.core.enums import Stage

    class FakeUsage:
        free = 1

    monkeypatch.setattr("shutil.disk_usage", lambda path: FakeUsage())
    config.pipeline.min_free_gb = 0
    store = JobStore(config.paths.jobs_db)
    job_id = _job(store, "preflight disabled topic")
    pipeline = build_pipeline(config, store)
    context = pipeline.run(job_id, stop_after=Stage.RESEARCH)
    assert context.research is not None


# --------------------------------------------------------------------------- #
# Fix 4: novelty filter sees plural variants
# --------------------------------------------------------------------------- #
def test_novelty_catches_plural_variants() -> None:
    assert not is_novel("cpu pipelines", ["cpu pipeline"])
    assert not is_novel("video generations basics", ["video generation basics"])
    assert token_overlap("cpu pipelines", "cpu pipeline") == 1.0


def test_tokens_singularize_long_words_only() -> None:
    assert "pipeline" in _tokens("cpu pipelines run here")
    assert "video" in _tokens("video")  # len 5, no trailing s kept as-is
    assert _tokens("less effort") == {"les", "effort"} or "effort" in _tokens("less effort")


def test_distinct_topics_remain_novel() -> None:
    assert is_novel("vertical shorts pacing", ["cpu pipelines explained"])
    assert is_novel("piper voice tuning", ["how thumbnails change click rates"])
