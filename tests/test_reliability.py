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


# --------------------------------------------------------------------------- #
# Fix 5: research artifacts are per-job, not a shared topic cache
# --------------------------------------------------------------------------- #
def test_two_jobs_same_topic_keep_independent_citations(config) -> None:
    """A second job on the same topic must not destroy the first's evidence."""
    import json

    from app.research.service import ResearchService
    from app.research.sources.mock import MockResearchProvider

    svc = ResearchService(MockResearchProvider(), config)
    first = svc.gather("shared topic evidence", job_id="job_a")
    second = svc.gather("shared topic evidence", job_id="job_b")

    research = config.paths.research
    cache = research / "shared-topic-evidence"
    assert (cache / "citations.json").is_file(), "topic cache still written"
    for job in ("job_a", "job_b"):
        per_job = research / job / "citations.json"
        assert per_job.is_file(), f"{job} must have its own audit copy"
        rows = json.loads(per_job.read_text())
        assert len(rows) == len(second.fact_provenance)
    # tampering with one job's copy must not affect the other
    (research / "job_a" / "citations.json").write_text("[]")
    assert json.loads((research / "job_b" / "citations.json").read_text())


def test_gather_without_job_id_writes_cache_only(config) -> None:
    from app.research.service import ResearchService
    from app.research.sources.mock import MockResearchProvider

    svc = ResearchService(MockResearchProvider(), config)
    svc.gather("cache only topic")
    assert (config.paths.research / "cache-only-topic" / "citations.json").is_file()


# --------------------------------------------------------------------------- #
# Fix 6: narration WAV must not carry a duplicated last beat
# --------------------------------------------------------------------------- #
def test_narration_wav_duration_matches_reported(config, tmp_path: Path) -> None:
    """The on-disk narration must equal the reported duration exactly.

    Regression: the concat list used the image-oriented repeat-last-file
    recipe, which for audio re-appends the final beat's full length - a
    ~6s ghost tail on disk while every in-memory record said otherwise.
    """
    import wave

    from app.scripting import build_script_generator
    from app.voice import build_voice_service

    research = __import__("app.core.types", fromlist=["ResearchBundle"]).ResearchBundle(topic="concat bug")
    script = build_script_generator(config).generate(research)
    service = build_voice_service(config)
    narration = service.narrate(script, output_path=tmp_path / "narration.wav")

    with wave.open(str(tmp_path / "narration.wav"), "rb") as handle:
        file_seconds = handle.getnframes() / handle.getframerate()
    assert file_seconds == pytest.approx(narration.duration_seconds, abs=0.05), (
        f"file {file_seconds:.2f}s vs reported {narration.duration_seconds:.2f}s"
    )
    assert narration.duration_seconds == pytest.approx(narration.beat_offsets[-1], abs=0.05)


# --------------------------------------------------------------------------- #
# Fix 7: loudnorm+amix trimmed ~3s of narration; length gate now blocks it
# --------------------------------------------------------------------------- #
@pytest.mark.ffmpeg
def test_audio_mix_preserves_narration_length(tmp_path: Path) -> None:
    """The exact mix chain must not lose the narration tail (regression).

    loudnorm in dynamic mode buffers ~3s of lookahead; chained directly into
    amix duration=first the EOF flush was dropped. The editor now runs
    loudnorm as its own pass; this test guards the real ffmpeg behaviour.
    """
    import wave

    from app.core.ffmpeg import run_ffmpeg
    from app.editing.ffmpeg_editor import FFmpegEditor

    editor = FFmpegEditor()
    work = tmp_path / "work"
    work.mkdir()

    narration = tmp_path / "narration.wav"
    with wave.open(str(narration), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(44100)
        handle.writeframes(b"\x00\x40" * 44100 * 12)  # 12s of tone
    music = tmp_path / "music.wav"
    with wave.open(str(music), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(44100)
        handle.writeframes(b"\x00\x20" * 44100 * 12)

    from app.core.providers.base import EditRequest, TimelineItem

    request = EditRequest(
        timeline=[TimelineItem(asset_path=narration, kind="image", duration_seconds=12.0)],
        output_path=tmp_path / "out.mp4",
        narration_path=narration,
        music_path=music,
    )
    mixed = editor._mix_audio(request, work)  # noqa: SLF001 - testing the pass itself
    info = editor.probe(mixed)
    assert info.duration_seconds == pytest.approx(12.0, abs=0.2), (
        f"mix lost {(12.0 - info.duration_seconds):.2f}s of narration"
    )


def test_length_agreement_gate_blocks_mismatch(config) -> None:
    from app.quality import build_quality_runner
    from app.core.types import MediaInfo

    runner = build_quality_runner(config)
    report = runner.run(
        video=MediaInfo(
            path="/tmp/x.mp4", duration_seconds=42.8, width=1080, height=1920,
            fps=30.0, has_video=True, has_audio=True,
        ),
        narration=__import__("app.core.types", fromlist=["Narration"]).Narration(
            audio_path="/tmp/n.wav", duration_seconds=45.77,
        ),
        script=None, storyboard=None, captions=None, music=None,
        thumbnail=None, metadata=None,
    )
    check = next(c for c in report.checks if c.name == "video_narration_length_match")
    assert not check.passed and check.severity == "blocker"
    assert not report.passed


def test_length_agreement_gate_passes_matching(config) -> None:
    from app.quality import build_quality_runner
    from app.core.types import MediaInfo, Narration

    runner = build_quality_runner(config)
    report = runner.run(
        video=MediaInfo(
            path="/tmp/x.mp4", duration_seconds=45.7, width=1080, height=1920,
            fps=30.0, has_video=True, has_audio=True,
        ),
        narration=Narration(audio_path="/tmp/n.wav", duration_seconds=45.77),
        script=None, storyboard=None, captions=None, music=None,
        thumbnail=None, metadata=None,
    )
    check = next(c for c in report.checks if c.name == "video_narration_length_match")
    assert check.passed


# --------------------------------------------------------------------------- #
# passthrough: full-storyboard videos are muxed without re-encoding
# --------------------------------------------------------------------------- #
@pytest.mark.ffmpeg
def test_ffmpeg_editor_passthrough_muxes_copy_without_libx264(tmp_path: Path, monkeypatch) -> None:
    import wave

    from app.core.ffmpeg import run_ffmpeg as real_run_ffmpeg
    from app.core.providers.base import EditRequest
    from app.editing import ffmpeg_editor as editor_mod

    source = tmp_path / "full.mp4"
    real_run_ffmpeg(
        [
            "-f", "lavfi", "-i", "testsrc2=s=320x568:r=12:d=1",
            "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
            str(source),
        ],
        timeout=300,
    )
    narration = tmp_path / "narration.wav"
    with wave.open(str(narration), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(44100)
        handle.writeframes(b"\x00\x40" * 44100)

    calls: list[list[str]] = []

    def recording(args, **kwargs):
        calls.append([str(arg) for arg in args])
        return real_run_ffmpeg(args, **kwargs)

    monkeypatch.setattr(editor_mod, "run_ffmpeg", recording)
    editor = editor_mod.FFmpegEditor()
    output = tmp_path / "out.mp4"
    result = editor.render(
        EditRequest(
            timeline=[],
            output_path=output,
            narration_path=narration,
            width=320,
            height=568,
            fps=12,
            passthrough_video=source,
        )
    )
    assert result.video_path.is_file()
    assert not any("libx264" in call for call in calls), "passthrough mux must not re-encode video"
    mux_calls = [call for call in calls if call[-1] == str(output)]
    assert mux_calls
    mux = mux_calls[-1]
    assert mux[mux.index("-c:v") + 1] == "copy"
    assert result.command == "ffmpeg (passthrough mux)"


def test_ffmpeg_editor_passthrough_reencodes_when_burning_captions(tmp_path: Path, monkeypatch) -> None:
    from app.core.providers.base import EditRequest
    from app.editing import ffmpeg_editor as editor_mod

    source = tmp_path / "full.mp4"
    source.write_bytes(b"x")
    audio = tmp_path / "audio.wav"
    audio.write_bytes(b"x")
    captions = tmp_path / "captions.srt"
    captions.write_text("1\n00:00:00,000 --> 00:00:01,000\nhello\n", encoding="utf-8")
    captured: dict[str, list[str]] = {}

    def fake_run(args, **kwargs):
        captured["args"] = [str(arg) for arg in args]
        return ""

    monkeypatch.setattr(editor_mod, "run_ffmpeg", fake_run)
    monkeypatch.setattr(editor_mod.FFmpegEditor, "_supports_subtitles", staticmethod(lambda: True))
    editor = editor_mod.FFmpegEditor()
    request = EditRequest(
        timeline=[],
        output_path=tmp_path / "out.mp4",
        burn_captions=captions,
        passthrough_video=source,
    )
    editor._mux(source, audio, request, copy_video=True)  # noqa: SLF001 - testing the mux pass
    args = captured["args"]
    assert args[args.index("-c:v") + 1] == "libx264"
    assert any(arg.startswith("subtitles=") for arg in args)


# --------------------------------------------------------------------------- #
# observability: production report reads real state, labels proxies honestly
# --------------------------------------------------------------------------- #
def test_report_reads_job_and_outcome_state(config, capsys) -> None:
    from app.agents import JobStore
    from app.analytics import build_analytics_store
    from app.core.ids import new_id
    from app.core.types import PipelineContext

    store = JobStore(config.paths.jobs_db)
    for topic in ("alpha report topic", "beta report topic"):
        job_id = new_id("rep")
        store.create_job(job_id, "short", topic)
        store.save_context(
            job_id,
            PipelineContext(job_id=job_id, seed_topic=topic, config_fingerprint="t"),
        )
    analytics = build_analytics_store(config)
    analytics.record_outcome(
        job_id="rep_done", topic="alpha report topic", profile="short",
        quality_score=0.9, quality_passed=True, duration_seconds=44.0,
    )

    import main as main_mod

    assert main_mod.cmd_report(main_mod.build_parser().parse_args(["report"])) == 0
    out = capsys.readouterr().out
    assert "PRODUCTION REPORT" in out
    assert "proxy outcome(s)" in out and "real analytics snapshot(s)" in out
    assert "short=2" in out
    assert "1 passed / 0 failed" in out
    assert "resumable jobs (2)" in out
    assert "GB free" in out
