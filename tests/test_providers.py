"""Unit tests for the provider registry and every interface contract."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app.analytics  # noqa: F401
import app.editing  # noqa: F401
import app.storage  # noqa: F401
import app.publishing  # noqa: F401
import app.research  # noqa: F401
import app.scripting  # noqa: F401
import app.visuals  # noqa: F401
import app.video_generation  # noqa: F401
import app.voice  # noqa: F401
from app.core.enums import Capability
from app.core.errors import (
    ConfigError,
    LicenseError,
    NotImplementedYetError,
    ProviderDisabledError,
    ProviderError,
    ProviderNotFoundError,
    TransientError,
)
from app.core.providers.base import (
    AnalyticsProvider,
    EditRequest,
    ImageProvider,
    ImageRequest,
    LLMMessage,
    LLMProvider,
    LLMRequest,
    MusicProvider,
    MusicRequest,
    PerformanceSnapshot,
    PublishRequest,
    PublishingProvider,
    ResearchProvider,
    ResearchQuery,
    SpeechRequest,
    StorageProvider,
    TTSProvider,
    TimelineItem,
    VideoClipRequest,
    VideoEditor,
    VideoProvider,
    VoiceSpec,
)
from app.core.providers.registry import available, clear_instances, describe, get, get_typed, register
from app.core.types import VideoMetadata


# --------------------------------------------------------------------------- #
# registry mechanics
# --------------------------------------------------------------------------- #
def test_every_capability_has_providers_registered() -> None:
    for capability in Capability:
        assert available(capability), f"no providers for {capability}"


def test_mock_implements_the_right_interface() -> None:
    from app.editing.music import MockMusicProvider
    from app.research.sources.mock import MockResearchProvider
    from app.scripting.llm_mock import MockLLMProvider
    from app.video_generation.mock import MockVideoProvider
    from app.visuals.mock_image import MockImageProvider
    from app.voice.mock_tts import MockTTSProvider

    assert isinstance(get_typed("llm", "mock", LLMProvider), MockLLMProvider)
    assert isinstance(get_typed("research", "mock", ResearchProvider), MockResearchProvider)
    assert isinstance(get_typed("tts", "mock", TTSProvider), MockTTSProvider)
    assert isinstance(get_typed("image", "mock", ImageProvider), MockImageProvider)
    assert isinstance(get_typed("video", "mock", VideoProvider), MockVideoProvider)
    assert isinstance(get_typed("music", "mock", MusicProvider), MockMusicProvider)


def test_video_backend_registry_contains_all_planned_models() -> None:
    names = set(available(Capability.VIDEO))
    assert {"mock", "ltx", "hunyuan", "wan", "api"} <= names


def test_unknown_provider_raises_with_hint() -> None:
    with pytest.raises(ProviderNotFoundError, match="available"):
        get("llm", "does-not-exist")


def test_duplicate_registration_rejected() -> None:
    with pytest.raises(ValueError, match="already registered"):
        register(Capability.LLM, "mock", lambda: None)


def test_get_typed_rejects_wrong_interface() -> None:
    with pytest.raises(ProviderNotFoundError, match="expected"):
        get_typed("llm", "mock", StorageProvider)


def test_describe_lists_metadata() -> None:
    infos = describe(Capability.VIDEO)
    by_name = {info.name: info for info in infos}
    assert by_name["ltx"].description


def test_clear_instances_forces_rebuild() -> None:
    first = get("llm", "mock")
    clear_instances()
    second = get("llm", "mock")
    assert first is not second


# --------------------------------------------------------------------------- #
# LLM interface
# --------------------------------------------------------------------------- #
def test_llm_structured_returns_validated_schema() -> None:
    llm = get_typed("llm", "mock", LLMProvider)
    from app.scripting.prompts import LLMScript

    request = LLMRequest(
        messages=[
            LLMMessage(role="system", content="TASK: script"),
            LLMMessage(role="user", content="topic: vertical AI video\nfacts: ai works offline; pipelines beat models\ntarget_seconds: 45"),
        ],
        json_mode=True,
    )
    script = llm.structured(request, LLMScript)
    assert isinstance(script, LLMScript)
    assert script.beats and script.topic


def test_llm_json_extraction_recovers_from_fences() -> None:
    from app.core.providers.base import _extract_json

    payload = _extract_json('```json\n{"a": 1}\n```')
    assert payload == {"a": 1}
    payload = _extract_json('noise before {"b": [1,2]} noise after')
    assert payload == {"b": [1, 2]}
    with pytest.raises(ValueError):
        _extract_json("no json here at all")


def test_llm_transient_contract_is_documented_by_interface() -> None:
    assert issubclass(TransientError, ProviderError)


# --------------------------------------------------------------------------- #
# research interface
# --------------------------------------------------------------------------- #
def test_research_mock_returns_permissive_documents() -> None:
    provider = get_typed("research", "mock", ResearchProvider)
    result = provider.research(ResearchQuery(text="how diffusion models work", max_results=3))
    assert len(result.documents) == 3
    for doc in result.documents:
        assert doc.permissively_licensed
        assert doc.title
        assert doc.text


def test_research_licence_gate_drops_unknown_sources(config) -> None:
    from app.research.service import ResearchService
    from app.research.sources.mock import MockResearchProvider

    service = ResearchService(MockResearchProvider(), config)
    bundle = service.gather("zero-shot video generation")
    assert bundle.all_licensed
    assert bundle.fact_pool


# --------------------------------------------------------------------------- #
# TTS interface
# --------------------------------------------------------------------------- #
def test_tts_mock_produces_real_wav_with_correct_duration(tmp_path: Path) -> None:
    provider = get_typed("tts", "mock", TTSProvider)
    import wave

    output = tmp_path / "narration.wav"
    result = provider.synthesize(
        SpeechRequest(text="one two three four five six seven eight", output_path=output)
    )
    assert output.is_file()
    assert result.duration_seconds > 1.0
    with wave.open(str(output), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate()
    assert abs(frames / rate - result.duration_seconds) < 0.05
    assert not result.is_speech


def test_tts_voices_are_listable() -> None:
    provider = get_typed("tts", "mock", TTSProvider)
    voices = provider.list_voices()
    assert voices and all(isinstance(v, VoiceSpec) for v in voices)


def test_disabled_tts_backends_fail_with_actionable_errors() -> None:
    provider = get_typed("tts", "piper", TTSProvider)
    healthy, message = provider.health()
    assert not healthy
    assert "piper" in message.lower() or "YAF_PIPER" in message
    with pytest.raises((ConfigError, ProviderDisabledError, TransientError, NotImplementedYetError)):
        provider.synthesize(SpeechRequest(text="hi", output_path=Path("/tmp/x.wav")))


def test_piper_voice_slug() -> None:
    from app.voice.piper_tts import _voice_slug

    assert _voice_slug("en_US-lessac-medium") == "en/en_US/lessac/medium/en_US-lessac-medium"
    assert _voice_slug("en_GB-semaine-medium") == "en/en_GB/semaine/medium/en_GB-semaine-medium"
    assert _voice_slug("de_DE-thorsten-medium") == "de/de_DE/thorsten/medium/de_DE-thorsten-medium"


# --------------------------------------------------------------------------- #
# image interface
# --------------------------------------------------------------------------- #
def test_image_mock_renders_exact_dimensions(tmp_path: Path) -> None:
    provider = get_typed("image", "mock", ImageProvider)
    output = tmp_path / "frame.png"
    result = provider.generate(
        ImageRequest(prompt="abstract topic panel", output_path=output, width=320, height=568, seed=11)
    )
    from PIL import Image

    with Image.open(result.image_path) as image:
        assert image.size == (320, 568)


# --------------------------------------------------------------------------- #
# video interface (mock + gated real backends)
# --------------------------------------------------------------------------- #
@pytest.mark.ffmpeg
def test_video_mock_renders_playable_clip(tmp_path: Path) -> None:
    provider = get_typed("video", "mock", VideoProvider)
    output = tmp_path / "clip.mp4"
    result = provider.generate(
        VideoClipRequest(
            prompt="slow zoom on abstract shapes",
            output_path=output,
            width=320,
            height=568,
            num_frames=24,
            fps=12,
        )
    )
    assert output.is_file()
    assert result.duration_seconds == pytest.approx(2.0, abs=0.1)
    assert result.width == 320 and result.height == 568


def test_diffusion_backends_refuse_to_run_without_weights(config) -> None:
    for name in ("ltx", "hunyuan", "wan"):
        provider = get_typed("video", name, VideoProvider)
        with pytest.raises((NotImplementedYetError, ProviderDisabledError)):
            provider.generate(
                VideoClipRequest(
                    prompt="x", output_path=Path("/tmp/nope.mp4"), width=320, height=568
                )
            )
        healthy, message = provider.health()
        assert not healthy


def test_hosted_api_backend_requires_base_url(config) -> None:
    provider = get_typed("video", "api", VideoProvider)
    with pytest.raises(ProviderDisabledError, match="YAF_COMPUTE_BASE_URL"):
        provider.generate(
            VideoClipRequest(prompt="x", output_path=Path("/tmp/nope.mp4"), width=320, height=568)
        )


# --------------------------------------------------------------------------- #
# music interface
# --------------------------------------------------------------------------- #
def test_music_mock_is_original_and_licence_clear(tmp_path: Path) -> None:
    provider = get_typed("music", "mock", MusicProvider)
    result = provider.fetch(
        MusicRequest(mood="calm", duration_seconds=12.0, output_path=tmp_path / "bed.wav")
    )
    assert result.license.value == "generated"
    assert result.license_evidence
    assert result.track_path.is_file()


def test_music_library_refuses_unlabelled_audio(tmp_path: Path) -> None:
    from app.editing.music import LibraryMusicProvider

    library = tmp_path / "music"
    library.mkdir()
    (library / "track.mp3").write_bytes(b"fake")
    provider = LibraryMusicProvider(library_dir=library)
    with pytest.raises(LicenseError, match="licenses.json"):
        provider.fetch(MusicRequest(mood="x", duration_seconds=5, output_path=tmp_path / "out.wav"))


def test_music_licence_gate_rejects_unknown() -> None:
    from app.core.enums import SourceLicense
    from app.editing.music import assert_usable
    from app.core.providers.base import MusicResult

    dodgy = MusicResult(
        track_path=Path("/tmp/x.wav"),
        provider="x",
        license=SourceLicense.UNKNOWN,
    )
    with pytest.raises(LicenseError):
        assert_usable(dodgy)


# --------------------------------------------------------------------------- #
# storage interface
# --------------------------------------------------------------------------- #
def test_storage_roundtrip_and_manifest(config, tmp_path: Path) -> None:
    from app.storage.local import LocalStorageProvider

    storage = LocalStorageProvider(root=tmp_path / "assets")
    storage.write_text("jobs/j1/script.txt", "hello")
    assert storage.exists("jobs/j1/script.txt")
    assert storage.read_text("jobs/j1/script.txt") == "hello"
    assert "jobs/j1/script.txt" in storage.list_keys("jobs")
    assert storage.local_path("jobs/j1/next.txt").parent.is_dir()

    import hashlib

    payload = tmp_path / "input.bin"
    payload.write_bytes(b"0123456789")
    record = storage.put_file(
        "jobs/j1/input.bin",
        payload,
        kind=__import__("app.core.enums", fromlist=["AssetKind"]).AssetKind.AUDIO,
        producer="test",
        license_=__import__("app.core.enums", fromlist=["SourceLicense"]).SourceLicense.GENERATED,
    )
    assert record.sha256 == hashlib.sha256(b"0123456789").hexdigest()
    rows = storage.read_manifest()
    assert any(row["path"] == record.path for row in rows)


def test_storage_rejects_path_escape(tmp_path: Path) -> None:
    from app.core.errors import StorageError
    from app.storage.local import LocalStorageProvider

    storage = LocalStorageProvider(root=tmp_path / "assets")
    with pytest.raises(StorageError):
        storage.write_text("../escape.txt", "nope")
    with pytest.raises(StorageError):
        storage.write_text("", "nope")


# --------------------------------------------------------------------------- #
# publishing + analytics interfaces
# --------------------------------------------------------------------------- #
def test_mock_publishing_validates_and_returns_receipt(config, tmp_path: Path) -> None:
    from app.publishing import MockPublishingProvider

    video = tmp_path / "final.mp4"
    video.write_bytes(b"fake mp4")
    provider = MockPublishingProvider()
    result = provider.publish(
        PublishRequest(
            video_path=video,
            metadata=VideoMetadata(title="t" * 12, description="d" * 20, tags=("a", "b")),
        )
    )
    assert result.dry_run is True
    assert result.status == "mock_uploaded"


def test_mock_publishing_rejects_missing_video(tmp_path: Path) -> None:
    from app.publishing import MockPublishingProvider

    provider = MockPublishingProvider()
    with pytest.raises(ProviderDisabledError, match="not found"):
        provider.publish(
            PublishRequest(
                video_path=tmp_path / "missing.mp4",
                metadata=VideoMetadata(title="t" * 12, description="d"),
            )
        )


def test_youtube_provider_gated_by_explicit_optin(config) -> None:
    from app.publishing import build_publishing_provider

    config.providers.publishing = "youtube"
    config.pipeline.enable_publishing = False
    with pytest.raises(ProviderDisabledError, match="opt in"):
        build_publishing_provider(config)

    config.pipeline.enable_publishing = True
    provider = build_publishing_provider(config)
    healthy, message = provider.health()
    assert not healthy and "YAF_YOUTUBE" in message


def test_mock_analytics_snapshots_are_scoreable() -> None:
    from app.analytics import MockAnalyticsProvider

    provider = MockAnalyticsProvider()
    snapshots = provider.fetch(["vid1", "vid2"])
    assert len(snapshots) == 2
    for snapshot in snapshots:
        assert isinstance(snapshot, PerformanceSnapshot)
        assert 0.0 <= snapshot.hook_performance() <= 1.0
        assert snapshot.engagement_rate >= 0.0


def test_youtube_analytics_refuses_when_disabled(config) -> None:
    from app.analytics import YouTubeAnalyticsProvider
    from app.core.errors import ConfigError

    provider = YouTubeAnalyticsProvider(enabled=False)
    with pytest.raises(ConfigError):
        provider.fetch(["vid"])


# --------------------------------------------------------------------------- #
# editor interface
# --------------------------------------------------------------------------- #
def test_editor_capability_advertisement() -> None:
    from app.editing.ffmpeg_editor import FFmpegEditor, MockEditor

    real = FFmpegEditor()
    mock = MockEditor()
    assert "ken_burns" in real.capabilities
    assert mock.capabilities == frozenset()
    ok, message = real.available()
    assert isinstance(ok, bool) and message


def test_timeline_item_contract() -> None:
    item = TimelineItem(
        asset_path=Path("a.png"),
        kind="image",
        duration_seconds=4.0,
        motion="zoom_in",
        transition="cut",
    )
    assert item.kind == "image"
    assert item.duration_seconds == 4.0