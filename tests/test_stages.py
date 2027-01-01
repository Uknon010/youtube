"""Unit tests for pipeline stages: script, storyboard, voice, captions, quality."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.core.enums import SourceLicense, Stage
from app.core.errors import StageFailedError
from app.core.providers.base import LLMProvider
from app.core.types import (
    CaptionCue,
    CaptionSet,
    CheckResult,
    MediaInfo,
    MusicBed,
    Narration,
    QualityReport,
    ResearchBundle,
    ResearchSource,
    Script,
    ScriptBeat,
    Shot,
    Storyboard,
    Thumbnail,
    TopicCandidate,
    TopicSelection,
    VideoMetadata,
)


# --------------------------------------------------------------------------- #
# fixtures as domain objects
# --------------------------------------------------------------------------- #
def make_script(topic: str = "ai video") -> Script:
    return Script(
        topic=topic,
        title_working=f"{topic}: the part nobody explains",
        hook=f"nobody explains how {topic} really works",
        beats=(
            ScriptBeat(label="hook", narration="Nobody explains how this really works.", approx_seconds=3),
            ScriptBeat(label="context", narration="Here is the context you need in one line.", approx_seconds=4),
            ScriptBeat(label="core_1", narration="The key idea is simpler than it sounds.", approx_seconds=5),
            ScriptBeat(label="payoff", narration="That is the whole trick behind it.", approx_seconds=4),
            ScriptBeat(label="cta", narration="Ask a question in the comments.", approx_seconds=3),
        ),
        target_duration_seconds=45.0,
    )


def make_bundle(topic: str = "ai video") -> ResearchBundle:
    return ResearchBundle(
        topic=topic,
        sources=(
            ResearchSource(
                source_id="s1",
                title="Source One",
                url="https://example.com/1",
                publisher="Example",
                license=SourceLicense.CC_BY_SA,
                summary="A short summary about the topic with several informative words here.",
                key_facts=("fact one about the topic", "fact two about the topic"),
                excerpt="reference excerpt text",
                word_count=40,
            ),
        ),
        provider="mock",
        retrieved_at="2026-01-01T00:00:00",
    )


def make_storyboard(topic: str = "ai video") -> Storyboard:
    shots = [
        Shot(
            shot_id=f"shot-{index:02d}",
            beat_label=beat,
            start_seconds=index * 4.0,
            duration_seconds=4.0,
            visual_prompt=f"panel for {beat}",
            motion="zoom_in",
        )
        for index, beat in enumerate(("hook", "context", "core_1", "payoff", "cta"))
    ]
    return Storyboard(topic=topic, shots=tuple(shots))


def make_narration(seconds: float = 20.0) -> Narration:
    words = "nobody explains how this really works".split()
    per = seconds / len(words)
    return Narration(
        audio_path="/tmp/narration.wav",
        duration_seconds=seconds,
        beat_offsets=(0.0, 4.0, 8.0, 12.0, 16.0, seconds),
        word_timestamps=tuple(
            (round(index * per, 3), round((index + 1) * per, 3)) for index in range(len(words))
        ),
        provider="mock",
        voice_id="mock-narrator",
    )


# --------------------------------------------------------------------------- #
# script generation
# --------------------------------------------------------------------------- #
def test_script_generator_produces_original_script(config) -> None:
    from app.scripting import build_script_generator

    generator = build_script_generator(config)
    script = generator.generate(make_bundle())
    assert script.word_count > 20
    assert any(beat.label == "hook" for beat in script.beats)
    assert script.originality_statement


def test_max_ngram_overlap_detects_copying() -> None:
    from app.scripting.generator import _max_ngram_overlap

    source_text = (
        "the pipeline downloads open weights and runs inference on a single gpu "
        "inside a managed notebook environment with persistent storage"
    )
    bundle = ResearchBundle(
        topic="x",
        sources=(ResearchSource(source_id="s", title="t", summary=source_text, excerpt=source_text),),
    )
    identical = _max_ngram_overlap(source_text, bundle)
    assert identical > 0.35
    original = "completely different words about an unrelated subject entirely here"
    assert _max_ngram_overlap(original, bundle) == 0.0


def test_script_generator_rejects_source_rewrites(config) -> None:
    from app.scripting import ScriptGenerator
    from app.scripting.prompts import LLMScript, LLMScriptBeat

    source_text = (
        "the pipeline downloads open weights and runs inference on a single gpu "
        "inside a managed notebook environment with persistent storage attached"
    )
    bundle = ResearchBundle(
        topic="rewrite bait",
        sources=(ResearchSource(source_id="s", title="t", license=SourceLicense.CC_BY_SA, summary=source_text, excerpt=source_text),),
    )

    class CopycatLLM:
        name = "copycat"

        def structured(self, request, schema):
            assert schema is LLMScript
            return LLMScript(
                topic="rewrite bait",
                title_working="rewrite bait",
                hook=source_text,
                beats=[
                    LLMScriptBeat(label="hook", narration=source_text),
                    LLMScriptBeat(label="core_1", narration="an original second beat that is clearly different text"),
                ],
                target_duration_seconds=45.0,
            )

    generator = ScriptGenerator(CopycatLLM(), config)  # type: ignore[arg-type]
    with pytest.raises(StageFailedError, match="overlap"):
        generator.generate(bundle)


def test_script_needs_two_beats() -> None:
    with pytest.raises(ValueError, match="at least two beats"):
        Script(
            topic="t",
            title_working="t",
            hook="h",
            beats=(ScriptBeat(label="hook", narration="one beat only"),),
        )


# --------------------------------------------------------------------------- #
# storyboard
# --------------------------------------------------------------------------- #
def test_storyboard_builder_maps_beats_to_shots(config) -> None:
    from app.storyboard import build_storyboard_builder

    builder = build_storyboard_builder(config)
    storyboard = builder.build(make_script())
    assert len(storyboard.shots) >= 2
    assert storyboard.width == config.media.width
    assert storyboard.height == config.media.height
    assert storyboard.total_seconds > 0


def test_storyboard_accepts_both_orientations() -> None:
    landscape = Storyboard(
        topic="t", shots=(), orientation="landscape", width=1920, height=1080
    )
    assert landscape.orientation == "landscape"
    portrait = Storyboard(topic="t", shots=(), orientation="portrait", width=1080, height=1920)
    assert portrait.orientation == "portrait"


def test_storyboard_rejects_wrong_aspect() -> None:
    with pytest.raises(ValueError, match="9:16 or 16:9"):
        Storyboard(topic="t", shots=(), width=1000, height=1000)


def test_storyboard_rejects_orientation_mismatch() -> None:
    with pytest.raises(ValueError, match="does not match"):
        Storyboard(topic="t", shots=(), orientation="portrait", width=1920, height=1080)


def test_script_beat_labels_support_long_form_sections() -> None:
    section = ScriptBeat(label="section_1", narration="chapter one begins here")
    assert section.label == "section_1"
    deep = ScriptBeat(label="core_9", narration="ninth core idea")
    assert deep.label == "core_9"
    with pytest.raises(ValueError, match="beat label"):
        ScriptBeat(label="wobble", narration="bad label")


def test_storyboard_continuity_detection() -> None:
    from app.quality.runner import _is_continuous

    good = make_storyboard()
    assert _is_continuous(good)
    broken = good.model_copy(
        update={
            "shots": (
                good.shots[0],
                good.shots[1].model_copy(update={"start_seconds": 9.0}),
            )
        }
    )
    assert not _is_continuous(broken)


# --------------------------------------------------------------------------- #
# voice
# --------------------------------------------------------------------------- #
def test_voice_service_narration_is_beat_aligned(config, tmp_path: Path) -> None:
    from app.voice import build_voice_service

    service = build_voice_service(config)
    narration = service.narrate(make_script(), output_path=tmp_path / "narration.wav")
    assert Path(narration.audio_path).is_file()
    assert len(narration.beat_offsets) == 6
    assert narration.beat_offsets == tuple(sorted(narration.beat_offsets))
    assert narration.duration_seconds == pytest.approx(narration.beat_offsets[-1], abs=0.1)
    assert narration.word_timestamps


# --------------------------------------------------------------------------- #
# captions
# --------------------------------------------------------------------------- #
def test_caption_generator_srt_vtt_and_timing(config, tmp_path: Path) -> None:
    from app.captions import CaptionGenerator, caption_cps

    generator = CaptionGenerator()
    script = make_script()
    narration = make_narration(20.0)
    captions = generator.generate(
        script,
        narration,
        srt_path=tmp_path / "c.srt",
        vtt_path=tmp_path / "c.vtt",
    )
    srt_text = (tmp_path / "c.srt").read_text()
    vtt_text = (tmp_path / "c.vtt").read_text()
    assert "WEBVTT" in vtt_text
    assert " --> " in srt_text
    assert captions.cues
    assert all(cue.duration > 0 for cue in captions.cues)
    ordered = all(
        captions.cues[i].end_seconds <= captions.cues[i + 1].start_seconds + 0.01
        for i in range(len(captions.cues) - 1)
    )
    assert ordered
    cps = caption_cps(list(captions.cues))
    assert 4.0 <= cps <= 26.0, f"caption speed {cps}cps implausible"


def test_caption_chunks_respect_max_chars() -> None:
    from app.captions.generator import MAX_CHARS, _chunk

    span = [(0.0, 1.0), (1.0, 2.0), (2.0, 3.0), (3.0, 4.0)]
    words = "this is a fairly long line of words that should be split".split()
    cues = _chunk(1, span, words)
    assert cues
    assert all(len(cue.text) <= MAX_CHARS for cue in cues)


def test_caption_cue_ordering_validation() -> None:
    with pytest.raises(ValueError, match="after start"):
        CaptionCue(index=1, start_seconds=2.0, end_seconds=1.0, text="x")


# --------------------------------------------------------------------------- #
# thumbnails
# --------------------------------------------------------------------------- #
def test_thumbnail_generator(config, tmp_path: Path) -> None:
    from app.thumbnails import build_thumbnail_generator

    generator = build_thumbnail_generator(config)
    thumbnail = generator.generate(
        topic="ai video",
        title="how ai video works",
        storyboard=make_storyboard(),
        output_path=tmp_path / "thumb.png",
    )
    from PIL import Image

    with Image.open(thumbnail.path) as image:
        assert image.size == (1280, 720)
    assert thumbnail.headline


# --------------------------------------------------------------------------- #
# metadata + quality
# --------------------------------------------------------------------------- #
def test_metadata_builder_includes_references(config) -> None:
    from app.publishing import build_metadata_builder

    builder = build_metadata_builder(config)
    metadata = builder.build(script=make_script(), research=make_bundle())
    assert 10 <= len(metadata.title) <= 100
    assert "https://example.com/1" in metadata.description
    assert metadata.privacy == "private"
    assert len(metadata.tags) >= 3


def test_metadata_title_limit() -> None:
    with pytest.raises(ValueError, match="100"):
        VideoMetadata(title="x" * 120, description="d")


def test_quality_runner_passes_good_render(config, tmp_path: Path) -> None:
    from app.quality import build_quality_runner

    video_file = tmp_path / "final.mp4"
    video_file.write_bytes(b"x" * 100)
    thumb_file = tmp_path / "t.png"
    thumb_file.write_bytes(b"x" * 50)
    narration_file = tmp_path / "narration.wav"
    narration_file.write_bytes(b"x" * 100)
    srt_file = tmp_path / "c.srt"
    srt_file.write_text("1\n00:00:00,000 --> 00:00:02,000\nhello\n", encoding="utf-8")
    video = MediaInfo(
        path=str(video_file),
        duration_seconds=40.0,
        width=1080,
        height=1920,
        fps=30.0,
        has_audio=True,
        has_video=True,
        video_codec="h264",
        audio_codec="aac",
        size_bytes=100,
        audio_mean_volume_db=-14.2,
    )
    runner = build_quality_runner(config)
    report = runner.run(
        video=video,
        narration=make_narration(40.0).__class__(
            audio_path=str(narration_file),
            duration_seconds=40.0,
            beat_offsets=(0.0, 8.0, 16.0, 24.0, 32.0, 40.0),
            provider="mock",
            voice_id="mock-narrator",
        ),
        script=make_script(),
        storyboard=make_storyboard(),
        captions=CaptionSet(srt_path=str(srt_file), vtt_path=str(tmp_path / "c.vtt"), cues=tuple(
            CaptionCue(index=i, start_seconds=2.0 * i, end_seconds=2.0 * i + 1.8, text="hello world again"[:14])
            for i in range(1, 21)
        )),
        music=MusicBed(track_path=str(video_file), provider="mock", license=SourceLicense.GENERATED),
        thumbnail=Thumbnail(path=str(thumb_file), headline="AI VIDEO"),
        metadata=VideoMetadata(title="a solid title here", description="description with enough words", tags=("a", "b", "c")),
        editor_provider="ffmpeg",
        deep_probe=False,
    )
    assert report.passed, [c.name for c in report.blockers]
    assert report.score >= 0.9


def test_quality_runner_flags_short_video(config) -> None:
    from app.quality import build_quality_runner

    runner = build_quality_runner(config)
    report = runner.run(
        video=MediaInfo(path="/tmp/x.mp4", duration_seconds=5.0, width=1080, height=1920, fps=30.0, has_video=True),
        narration=None,
        script=None,
        storyboard=None,
        captions=None,
        music=None,
        thumbnail=None,
        metadata=None,
    )
    assert not report.passed
    names = {check.name for check in report.blockers}
    assert "duration_in_range" in names


# --------------------------------------------------------------------------- #
# topic selection
# --------------------------------------------------------------------------- #
def test_topic_selector_ranks_and_applies_prior(config) -> None:
    from app.agents import build_topic_selector
    from app.core.providers.registry import get_typed

    llm = get_typed("llm", "mock", LLMProvider)
    selector = build_topic_selector(llm, config, performance_prior={"ai video": 0.9})
    selection = selector.discover("ai video")
    assert isinstance(selection, TopicSelection)
    assert selection.selected.safety_score >= 0.5
    assert selection.runner_up is not None


def test_topic_priority_gates_on_safety() -> None:
    safe = TopicCandidate(title="t", angle="a", safety_score=1.0, novelty_score=1.0, demand_score=1.0, feasibility_score=1.0)
    unsafe = TopicCandidate(title="t", angle="a", safety_score=0.3, novelty_score=1.0, demand_score=1.0, feasibility_score=1.0)
    assert unsafe.priority == 0.0
    assert safe.priority > 0.0

# --------------------------------------------------------------------------- #
# TTS config wiring
# --------------------------------------------------------------------------- #
def test_tts_config_selects_voice_and_speed(config, tmp_path: Path) -> None:
    from app.core.providers.base import VoiceSpec
    from app.voice import build_voice_service

    config.tts.voice_id = "mock-narrator-deep"
    config.tts.speed = 1.4
    service = build_voice_service(config)
    narration = service.narrate(make_script(), output_path=tmp_path / "voice.wav")
    assert narration.voice_id == "mock-narrator-deep"
    # faster speech -> shorter total narration for the same script
    fast = narration.duration_seconds
    config.tts.speed = 0.8
    slow = build_voice_service(config).narrate(
        make_script(), output_path=tmp_path / "voice_slow.wav"
    ).duration_seconds
    assert fast < slow


def test_tts_config_unknown_voice_falls_back(config, tmp_path: Path) -> None:
    from app.voice import build_voice_service

    config.tts.voice_id = "no-such-voice"
    service = build_voice_service(config)
    narration = service.narrate(make_script(), output_path=tmp_path / "fallback.wav")
    assert narration.voice_id  # still produced audio with some default


# --------------------------------------------------------------------------- #
# silence-ratio quality gate
# --------------------------------------------------------------------------- #
def test_quality_runner_flags_excessive_silence(config) -> None:
    from app.quality import build_quality_runner

    runner = build_quality_runner(config)
    report = runner.run(
        video=MediaInfo(
            path="/tmp/x.mp4", duration_seconds=40.0, width=1080, height=1920,
            fps=30.0, has_video=True, has_audio=True, video_codec="h264", audio_codec="aac",
        ),
        narration=None,
        script=None,
        storyboard=None,
        captions=None,
        music=None,
        thumbnail=None,
        metadata=None,
        audio_silence_ratio=0.6,
    )
    names = {check.name: check for check in report.checks}
    assert "audio_silence_ratio" in names
    assert not names["audio_silence_ratio"].passed
    assert names["audio_silence_ratio"].severity == "warning"


def test_quality_runner_silence_none_adds_no_check(config) -> None:
    from app.quality import build_quality_runner

    runner = build_quality_runner(config)
    report = runner.run(
        video=MediaInfo(path="/tmp/x.mp4", duration_seconds=40.0, width=1080, height=1920, fps=30.0),
        narration=None, script=None, storyboard=None, captions=None, music=None,
        thumbnail=None, metadata=None, audio_silence_ratio=None,
    )
    assert all(check.name != "audio_silence_ratio" for check in report.checks)


def test_quality_runner_accepts_small_silence(config) -> None:
    from app.quality import build_quality_runner

    runner = build_quality_runner(config)
    report = runner.run(
        video=MediaInfo(
            path="/tmp/x.mp4", duration_seconds=40.0, width=1080, height=1920,
            fps=30.0, has_video=True, has_audio=True,
        ),
        narration=None, script=None, storyboard=None, captions=None, music=None,
        thumbnail=None, metadata=None, audio_silence_ratio=0.02,
    )
    check = next(c for c in report.checks if c.name == "audio_silence_ratio")
    assert check.passed


# --------------------------------------------------------------------------- #
# long-form storyboard density
# --------------------------------------------------------------------------- #
def test_long_form_storyboard_subdivides_beats(config) -> None:
    from app.core.config import set_config
    from app.storyboard import build_storyboard_builder

    from app.core.config import load_config

    long_config = load_config(
        env={
            "YAF_DATA_DIR": str(config.paths.data_root),
            "YAF_JOBS_DB": str(config.paths.jobs_db),
            "YAF_PIPELINE_PROFILE": "long",
            "YAF_MEDIA_TARGET_DURATION_SECONDS": "120",
            "YAF_MEDIA_MIN_DURATION_SECONDS": "60",
        },
        dotenv=False,
    )
    set_config(long_config)
    try:
        from app.voice import build_voice_service

        script = make_script()
        narration = build_voice_service(long_config).narrate(script)
        builder = build_storyboard_builder(long_config)
        storyboard = builder.build(script, narration)

        k = long_config.pipeline.long_form_shots_per_beat
        assert len(storyboard.shots) == len(script.beats) * k
        # continuity: starts are non-decreasing and cover narration without gaps
        cursor = 0.0
        for shot in storyboard.shots:
            assert shot.start_seconds >= cursor - 0.01
            cursor = shot.start_seconds + shot.duration_seconds
        assert abs(cursor - storyboard.total_seconds) < 0.01
        # first sub-shot of each beat keeps the beat's own start
        beat_starts = [
            s.start_seconds for s in storyboard.shots if not s.shot_id.endswith(tuple("abcdefgh"))
        ]
        assert len(beat_starts) == len(script.beats)
        # motions vary within at least one beat group
        groups: dict[str, set[str]] = {}
        for shot in storyboard.shots:
            base = shot.shot_id.split("-")[0]
            groups.setdefault(base, set()).add(shot.motion)
        assert any(len(v) > 1 for v in groups.values()), "sub-shots should vary motion"
    finally:
        set_config(config)


def test_short_profile_storyboard_not_subdivided(config) -> None:
    from app.storyboard import build_storyboard_builder
    from app.voice import build_voice_service

    script = make_script()
    narration = build_voice_service(config).narrate(script)
    storyboard = build_storyboard_builder(config).build(script, narration)
    assert len(storyboard.shots) == len(script.beats)


# --------------------------------------------------------------------------- #
# source verification
# --------------------------------------------------------------------------- #
def test_corroboration_flags_facts_backed_by_two_sources(config) -> None:
    from app.core.config import load_config, set_config
    from app.research.service import ResearchService

    class TwinSourceProvider:
        name = "twin"

        def research(self, query):
            from app.core.providers.base import ResearchResult, RetrievedDocument

            shared = "The pipeline runs entirely on cpu hardware with no accelerator required."
            return ResearchResult(
                query=query.text,
                documents=(
                    RetrievedDocument(source_id="a", title="first", url="https://a", text=shared),
                    RetrievedDocument(source_id="b", title="second", url="https://b", text=shared),
                    RetrievedDocument(source_id="c", title="third", url="https://c",
                                      text="Something unrelated about cooking pasta dishes tonight."),
                ),
            )

    svc = ResearchService(TwinSourceProvider(), config)
    bundle = svc.gather("cpu pipelines")
    assert bundle.corroborated_count >= 1
    twin = next(p for p in bundle.fact_provenance if p.corroborated)
    assert set(twin.source_ids) == {"a", "b"}


def test_citations_manifest_persisted(config) -> None:
    import json

    from app.research.service import ResearchService
    from app.research.sources.mock import MockResearchProvider

    svc = ResearchService(MockResearchProvider(), config)
    bundle = svc.gather("citation manifest topic")
    slug_dir = config.paths.research / "citation-manifest-topic"
    rows = json.loads((slug_dir / "citations.json").read_text())
    assert len(rows) == len(bundle.fact_provenance)
    assert all("fact" in row and "source_ids" in row and "corroborated" in row for row in rows)


def test_long_form_quality_warns_without_corroboration(config) -> None:
    from app.core.config import load_config, set_config
    from app.quality import build_quality_runner
    from app.research.service import ResearchService
    from app.research.sources.mock import MockResearchProvider

    long_config = load_config(
        env={
            "YAF_DATA_DIR": str(config.paths.data_root),
            "YAF_JOBS_DB": str(config.paths.jobs_db),
            "YAF_PIPELINE_PROFILE": "long",
            "YAF_MEDIA_TARGET_DURATION_SECONDS": "120",
            "YAF_MEDIA_MIN_DURATION_SECONDS": "60",
        },
        dotenv=False,
    )
    set_config(long_config)
    try:
        bundle = ResearchService(MockResearchProvider(), long_config).gather("uncorroborated topic")
        runner = build_quality_runner(long_config)
        report = runner.run(
            video=None, narration=None, script=None, storyboard=None,
            captions=None, music=None, thumbnail=None, metadata=None,
            research=bundle,
        )
        check = next(c for c in report.checks if c.name == "research_corroboration")
        assert not check.passed and check.severity == "warning"
    finally:
        set_config(config)


def test_short_profile_skips_corroboration_check(config) -> None:
    from app.quality import build_quality_runner
    from app.research.service import ResearchService
    from app.research.sources.mock import MockResearchProvider

    bundle = ResearchService(MockResearchProvider(), config).gather("shorts topic")
    runner = build_quality_runner(config)
    report = runner.run(
        video=None, narration=None, script=None, storyboard=None,
        captions=None, music=None, thumbnail=None, metadata=None,
        research=bundle,
    )
    assert all(c.name != "research_corroboration" for c in report.checks)
