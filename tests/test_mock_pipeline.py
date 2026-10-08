"""End-to-end tests: the full mock pipeline, resume, and analytics feedback.

These are the tests that prove the Phase-1 requirements:

* the mock pipeline actually runs, stage by stage,
* a mid-pipeline failure resumes from the last completed stage,
* the analytics feedback path reaches topic selection,
* nothing touches a network, a GPU, or a paid service.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from app.agents import JobStore, build_pipeline
from app.core.enums import JobStatus, Stage, StageStatus
from app.core.ids import new_id
from app.core.types import PipelineContext


@pytest.mark.e2e
@pytest.mark.ffmpeg
def test_full_mock_pipeline_produces_a_real_video(config) -> None:
    job_id = new_id("e2e")
    store = JobStore(config.paths.jobs_db)
    store.create_job(job_id, "short", "how AI video generation actually works")
    store.save_context(
        job_id,
        PipelineContext(
            job_id=job_id,
            seed_topic="how AI video generation actually works",
            config_fingerprint=config.fingerprint,
        ),
    )

    pipeline = build_pipeline(config, store)
    context = pipeline.run(job_id)

    job = store.get_job(job_id)
    assert job["status"] == JobStatus.COMPLETED.value

    video = context.final_video
    assert video is not None
    final_path = Path(video.path)
    assert final_path.is_file(), "final mp4 must exist"
    assert video.width == 1080 and video.height == 1920
    assert video.has_video and video.has_audio
    assert 15.0 <= video.duration_seconds <= 60.0
    narration_seconds = context.narration.duration_seconds
    assert video.duration_seconds == pytest.approx(narration_seconds, abs=1.5), (
        "final video must match narration length, not cut the voice mid-sentence"
    )
    assert video.video_codec == "h264" and video.audio_codec == "aac"

    for stage in (Stage.RESEARCH, Stage.SCRIPTING, Stage.STORYBOARD, Stage.VOICE, Stage.VISUALS, Stage.CAPTIONS, Stage.MUSIC, Stage.THUMBNAILS, Stage.METADATA, Stage.EDITING, Stage.QUALITY):
        assert store.stage_status(job_id, stage) is StageStatus.COMPLETED, f"{stage} not completed"
    for stage in (Stage.VIDEO_GENERATION, Stage.PUBLISHING, Stage.ANALYTICS):
        assert store.stage_status(job_id, stage) is StageStatus.SKIPPED

    assert context.script is not None and context.script.word_count > 10
    assert context.narration is not None and Path(context.narration.audio_path).is_file()
    assert context.captions is not None and Path(context.captions.srt_path).is_file()
    assert context.thumbnail is not None and Path(context.thumbnail.path).is_file()
    assert context.metadata is not None and context.metadata.privacy == "private"
    assert context.quality is not None and context.quality.passed, [
        (c.name, c.message) for c in context.quality.blockers
    ]
    assert context.music is not None and context.music.license.value == "generated"

    report = json.loads((Path(video.path).parent / "render_report.json").read_text())
    assert report["editor"] == "ffmpeg"


@pytest.mark.e2e
@pytest.mark.ffmpeg
def test_failed_job_resumes_from_last_completed_stage(config, monkeypatch) -> None:
    from app.editing.service import EditingService

    job_id = new_id("resume")
    store = JobStore(config.paths.jobs_db)
    store.create_job(job_id, "short", "resumable pipelines")
    store.save_context(
        job_id,
        PipelineContext(job_id=job_id, seed_topic="resumable pipelines", config_fingerprint=config.fingerprint),
    )
    pipeline = build_pipeline(config, store)

    original = EditingService.render
    calls = {"n": 0}

    def flaky(self, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("simulated render crash")
        return original(self, **kwargs)

    monkeypatch.setattr(EditingService, "render", flaky)
    with pytest.raises(Exception, match="simulated render crash"):
        pipeline.run(job_id)

    job = store.get_job(job_id)
    assert job["status"] == JobStatus.FAILED.value
    assert store.stage_status(job_id, Stage.EDITING) is StageStatus.FAILED
    for stage in (Stage.TOPIC_DISCOVERY, Stage.RESEARCH, Stage.SCRIPTING, Stage.VOICE, Stage.STORYBOARD, Stage.VISUALS, Stage.CAPTIONS, Stage.MUSIC, Stage.THUMBNAILS, Stage.METADATA):
        assert store.stage_status(job_id, stage) is StageStatus.COMPLETED

    monkeypatch.setattr(EditingService, "render", original)
    context = pipeline.run(job_id)

    assert store.get_job(job_id)["status"] == JobStatus.COMPLETED.value
    assert context.final_video is not None
    assert Path(context.final_video.path).is_file()

    resumed_stages = [row for row in store.stage_report(job_id) if row["stage"] == "editing"]
    assert resumed_stages[0]["attempts"] == 2, "edit stage must have run twice, stages before it once"


@pytest.mark.e2e
def test_analytics_feedback_reaches_topic_selection(config) -> None:
    from app.analytics import build_analytics_store
    from app.core.providers.base import PerformanceSnapshot
    from app.core.ids import utcnow_iso

    store = build_analytics_store(config)
    store.record(
        PerformanceSnapshot(
            video_id="vid1",
            views=5000,
            likes=300,
            comments=40,
            shares=10,
            click_through_rate=0.09,
            average_percentage_viewed=52.0,
            retrieved_at=utcnow_iso(),
        ),
        job_id="job_x",
        topic="ai video generation",
    )
    prior = store.topic_performance()
    assert "ai video generation" in prior
    assert 0.0 < prior["ai video generation"] <= 1.0

    from app.agents import build_topic_selector
    from app.core.providers.registry import get_typed
    from app.core.providers.base import LLMProvider

    selector = build_topic_selector(get_typed("llm", "mock", LLMProvider), config, prior)
    selection = selector.discover("ai video generation")
    assert selection.performance_prior == prior


@pytest.mark.e2e
def test_persistence_across_store_instances(config) -> None:
    job_id = new_id("persist")
    first = JobStore(config.paths.jobs_db)
    first.create_job(job_id, "short", "durable state")
    first.mark_completed(job_id, Stage.TOPIC_DISCOVERY, {})
    first.mark_completed(job_id, Stage.RESEARCH, {"research": {"topic": "durable state"}})

    second = JobStore(config.paths.jobs_db)
    assert Stage.RESEARCH in second.completed_stages(job_id)
    assert second.first_pending_stage(job_id) is Stage.SCRIPTING
    assert second.stage_payload(job_id, Stage.RESEARCH)["research"]["topic"] == "durable state"

@pytest.mark.e2e
@pytest.mark.ffmpeg
def test_long_form_mock_pipeline_produces_16x9_video(config) -> None:
    """Long-form profile: same pipeline, landscape canvas, chaptered script.

    Duration is overridden down to ~2 minutes so the CPU render stays test-fast
    while proving the shape: 16:9 resolution, section beats, YouTube chapters
    in the description, and the long-form quality gates.
    """
    from app.core.config import load_config, set_config

    long_config = load_config(
        env={
            "YAF_DATA_DIR": str(config.paths.data_root),
            "YAF_JOBS_DB": str(config.paths.jobs_db),
            "YAF_PIPELINE_PROFILE": "long",
            "YAF_MEDIA_TARGET_DURATION_SECONDS": "120",
            "YAF_MEDIA_MIN_DURATION_SECONDS": "60",
            "YAF_MEDIA_MAX_DURATION_SECONDS": "1800",
        },
        dotenv=False,
    )
    set_config(long_config)
    assert long_config.media.orientation == "landscape"

    job_id = new_id("long")
    store = JobStore(long_config.paths.jobs_db)
    store.create_job(job_id, "long", "a chaptered walkthrough of local ai pipelines")
    store.save_context(
        job_id,
        PipelineContext(
            job_id=job_id,
            seed_topic="a chaptered walkthrough of local ai pipelines",
            config_fingerprint=long_config.fingerprint,
        ),
    )
    pipeline = build_pipeline(long_config, store)
    context = pipeline.run(job_id)

    video = context.final_video
    assert video is not None
    assert (video.width, video.height) == (1920, 1080)
    assert 60.0 <= video.duration_seconds <= 180.0

    script = context.script
    assert script is not None
    labels = [beat.label for beat in script.beats]
    assert any(label.startswith("section_") for label in labels), "long-form needs chapters"
    assert len(script.beats) >= 12

    metadata = context.metadata
    assert metadata is not None
    assert "00:00 Intro" in metadata.description
    assert any("Chapter" in line for line in metadata.description.splitlines())

    storyboard = context.storyboard
    assert storyboard is not None
    assert storyboard.orientation == "landscape"

    assert context.quality is not None and context.quality.passed, [
        (c.name, c.message) for c in context.quality.blockers
    ]

    set_config(config)
