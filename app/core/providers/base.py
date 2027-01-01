"""Provider interfaces.

This module is the most important file in the repository: it is the contract
between the pipeline and every external dependency. Pipeline code only ever sees
these ABCs, so swapping a model, a compute backend, or a paid API is a config
change and never a code change.

Contracts are intentionally narrow (one or two methods each) and are expressed
with frozen request/response dataclasses so that they can be serialised, logged
and validated without importing a provider implementation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from app.core.enums import ComputeProvider, SourceLicense
from app.core.types import MediaInfo, VideoMetadata


# =========================================================================== #
# 1. LLM
# =========================================================================== #
LLMRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True, slots=True)
class LLMMessage:
    role: LLMRole
    content: str


@dataclass(frozen=True, slots=True)
class LLMRequest:
    messages: Sequence[LLMMessage]
    temperature: float = 0.7
    top_p: float = 1.0
    max_output_tokens: int | None = None
    json_mode: bool = False
    seed: int | None = None
    model: str | None = None
    stop: tuple[str, ...] = ()

    @property
    def prompt_text(self) -> str:
        return "\n\n".join(f"[{m.role}] {m.content}" for m in self.messages)


@dataclass(frozen=True, slots=True)
class LLMResponse:
    text: str
    model: str
    provider: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_seconds: float = 0.0
    raw: Any = None


class LLMProvider(ABC):
    """Text generation. Swappable: mock / openai / anthropic / gemini / groq / local."""

    name: str = "llm"

    @abstractmethod
    def complete(self, request: LLMRequest) -> LLMResponse:
        """Generate a completion. Must raise ``TransientError`` on retryable failures."""

    def structured(
        self,
        request: LLMRequest,
        schema: type[BaseModel],
    ) -> BaseModel:
        """Return a validated pydantic model.

        Default implementation asks for JSON and validates it; providers that
        support native JSON-schema mode should override this.
        """
        import json

        json_request = LLMRequest(
            messages=request.messages,
            temperature=request.temperature,
            top_p=request.top_p,
            max_output_tokens=request.max_output_tokens,
            json_mode=True,
            seed=request.seed,
            model=request.model,
            stop=request.stop,
        )
        response = self.complete(json_request)
        payload = _extract_json(response.text)
        return schema.model_validate(payload)

    def list_models(self) -> Sequence[str]:
        """Model identifiers this provider can serve (empty when not enumerable)."""
        return ()

    def health(self) -> tuple[bool, str]:
        """Cheap readiness probe used by ``main.py doctor``."""
        return True, f"{self.name} ready"


# =========================================================================== #
# 2. Web / research
# =========================================================================== #
@dataclass(frozen=True, slots=True)
class ResearchQuery:
    text: str
    max_results: int = 5
    language: str = "en"
    include_full_text: bool = True


@dataclass(frozen=True, slots=True)
class RetrievedDocument:
    """One retrieved page. Only *facts* may be reused; text is never republished."""

    source_id: str
    title: str
    url: str
    publisher: str = ""
    text: str = ""
    summary: str = ""
    license: SourceLicense = SourceLicense.UNKNOWN
    published_at: str | None = None
    permissively_licensed: bool = True
    is_primary_source: bool = False


@dataclass(frozen=True, slots=True)
class ResearchResult:
    query: str
    documents: tuple[RetrievedDocument, ...] = ()
    provider: str = ""
    suggestions: tuple[str, ...] = ()
    raw: Any = None

    def __iter__(self):
        return iter(self.documents)


class ResearchProvider(ABC):
    """Search + fetch from permitted/public sources."""

    name: str = "research"

    @abstractmethod
    def research(self, query: ResearchQuery) -> ResearchResult:
        """Return documents for ``query``.

        Implementations must only return sources the pipeline is allowed to read
        (public domain, CC-licensed, or explicitly permitted), and must set
        ``permissively_licensed`` accordingly.
        """

    def health(self) -> tuple[bool, str]:
        return True, f"{self.name} ready"


# =========================================================================== #
# 3. TTS
# =========================================================================== #
@dataclass(frozen=True, slots=True)
class VoiceSpec:
    voice_id: str
    language: str = "en"
    gender: Literal["male", "female", "neutral"] = "neutral"
    description: str = ""
    local: bool = True


@dataclass(frozen=True, slots=True)
class SpeechRequest:
    text: str
    output_path: Path
    voice: VoiceSpec = field(default_factory=lambda: VoiceSpec(voice_id="mock-narrator"))
    speed: float = 1.0
    pitch: float = 1.0
    sample_rate: int = 44100
    emphasis: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SpeechResult:
    audio_path: Path
    duration_seconds: float
    sample_rate: int
    channels: int
    provider: str
    voice_id: str
    word_timestamps: tuple[tuple[float, float], ...] = ()
    is_speech: bool = True


class TTSProvider(ABC):
    """Narration synthesis."""

    name: str = "tts"

    @abstractmethod
    def synthesize(self, request: SpeechRequest) -> SpeechResult:
        """Write a WAV file to ``request.output_path`` and report its duration."""

    def list_voices(self) -> Sequence[VoiceSpec]:
        return (VoiceSpec(voice_id="default"),)

    def health(self) -> tuple[bool, str]:
        return True, f"{self.name} ready"


# =========================================================================== #
# 4. Image generation
# =========================================================================== #
@dataclass(frozen=True, slots=True)
class ImageRequest:
    prompt: str
    output_path: Path
    negative_prompt: str = ""
    width: int = 768
    height: int = 1344
    seed: int | None = None
    steps: int = 28
    guidance_scale: float = 6.0
    style: str = ""
    reference_image: Path | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ImageResult:
    image_path: Path
    provider: str
    model: str
    width: int
    height: int
    seed: int | None = None
    license: SourceLicense = SourceLicense.GENERATED
    generation_seconds: float = 0.0
    raw: Any = None


class ImageProvider(ABC):
    """Still-image generation for storyboard frames and thumbnails."""

    name: str = "image"

    @abstractmethod
    def generate(self, request: ImageRequest) -> ImageResult:
        """Produce an image at ``request.output_path``."""

    def health(self) -> tuple[bool, str]:
        return True, f"{self.name} ready"


# =========================================================================== #
# 5. Video generation  (the pluggable backend)
# =========================================================================== #
@dataclass(frozen=True, slots=True)
class VideoModelSpec:
    """Everything needed to instantiate *any* video diffusion backend.

    A backend implements :class:`VideoProvider` and reads only this object, which
    is why LTX / Hunyuan / Wan / a hosted API can be exchanged freely.
    """

    model_id: str
    backend: str
    device: str = "cuda"
    dtype: str = "bfloat16"
    num_frames: int = 97
    fps: int = 24
    width: int = 768
    height: int = 1344
    steps: int = 28
    guidance_scale: float = 3.0
    seed: int | None = None
    checkpoint: str = ""
    compute: ComputeProvider = ComputeProvider.LOCAL
    base_url: str = ""
    allow_weight_download: bool = False
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        return round(self.num_frames / max(self.fps, 1), 3)


@dataclass(frozen=True, slots=True)
class VideoClipRequest:
    prompt: str
    output_path: Path
    negative_prompt: str = ""
    width: int = 768
    height: int = 1344
    num_frames: int = 97
    fps: int = 24
    seed: int | None = None
    steps: int = 28
    guidance_scale: float = 3.0
    image_conditioning: Path | None = None
    spec: VideoModelSpec | None = None
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class VideoClipResult:
    video_path: Path
    provider: str
    model_id: str
    duration_seconds: float
    fps: int
    width: int
    height: int
    seed: int | None = None
    license: SourceLicense = SourceLicense.GENERATED
    generation_seconds: float = 0.0
    raw: Any = None


class VideoProvider(ABC):
    """Text/image -> video. This is the interface the roadmap says to keep open.

    Phase 1 ships ``mock`` plus registered-but-unimplemented ``ltx``, ``hunyuan``,
    ``wan`` and ``api`` entries so the wiring is proven before any weights exist.
    """

    name: str = "video"

    #: Extra multi-frame features a backend offers (image conditioning, etc.).
    capabilities: frozenset[str] = frozenset()
    #: Whether the backend needs GPU compute (diffusion models do; code renderers do not).
    requires_gpu: bool = False

    @abstractmethod
    def generate(self, request: VideoClipRequest) -> VideoClipResult:
        """Render one clip to ``request.output_path``."""

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    def prepare(self, spec: VideoModelSpec) -> None:
        """Optional hook: download/load weights. Never called in Phase 1."""

    def teardown(self) -> None:
        """Optional hook: release GPU memory between batches."""

    def health(self) -> tuple[bool, str]:
        return True, f"{self.name} ready"


# =========================================================================== #
# 6. Video editing
# =========================================================================== #
TimelineItemKind = Literal["video", "image"]


class EditorCapability(StrEnum):
    """Optional editor features; the pipeline degrades gracefully without them."""

    KEN_BURNS = "ken_burns"
    CROSSFADE = "crossfade"
    CAPTIONS_BURN = "captions_burn"
    AUDIO_DUCKING = "audio_ducking"
    MUSIC_MIX = "music_mix"
    LOUDNESS_NORM = "loudness_norm"
    THUMBNAIL_EXTRACT = "thumbnail_extract"
    SUBTITLE_MUX = "subtitle_mux"


@dataclass(frozen=True, slots=True)
class TimelineItem:
    """One segment on the 9:16 timeline."""

    asset_path: Path
    kind: TimelineItemKind
    duration_seconds: float
    start_seconds: float = 0.0
    transition: Literal["cut", "fade", "slide", "zoom"] = "cut"
    motion: Literal["static", "zoom_in", "zoom_out", "pan_left", "pan_right"] = "zoom_in"
    sound_effect: Path | None = None
    label: str = ""


@dataclass(frozen=True, slots=True)
class OverlaySpec:
    """A timed transparent PNG composited onto the video stream."""

    path: Path
    x: int = 0
    y: int = 0
    start_seconds: float = 0.0
    end_seconds: float = 0.0
    opacity: float = 1.0
    scale_width: int | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "x": self.x,
            "y": self.y,
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "opacity": self.opacity,
            "scale_width": self.scale_width,
        }


@dataclass(frozen=True, slots=True)
class SfxEvent:
    """A one-shot audio cue placed on the mixed narration track."""

    path: Path
    at_seconds: float = 0.0
    gain_db: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "path": str(self.path),
            "at_seconds": self.at_seconds,
            "gain_db": self.gain_db,
        }


@dataclass(frozen=True, slots=True)
class EditRequest:
    timeline: Sequence[TimelineItem]
    output_path: Path
    narration_path: Path | None = None
    music_path: Path | None = None
    music_gain_db: float = -20.0
    music_duck_under_narration_db: float = -6.0
    width: int = 1080
    height: int = 1920
    fps: int = 30
    video_codec: str = "libx264"
    audio_codec: str = "aac"
    preset: str = "veryfast"
    crf: int = 20
    burn_captions: Path | None = None
    thumbnail_at_seconds: float = 1.0
    fade_in_seconds: float = 0.25
    fade_out_seconds: float = 0.35
    passthrough_video: Path | None = None
    overlays: tuple[OverlaySpec, ...] = ()
    sfx_events: tuple[SfxEvent, ...] = ()
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EditResult:
    video_path: Path
    media_info: MediaInfo
    provider: str
    thumbnail_path: Path | None = None
    ffmpeg_version: str = ""
    command: str = ""


class VideoEditor(ABC):
    """Timeline assembly + muxing. Implemented on top of ffmpeg."""

    name: str = "editor"

    capabilities: frozenset[str] = frozenset()

    @abstractmethod
    def render(self, request: EditRequest) -> EditResult:
        """Render the timeline to a single 9:16 H.264/AAC MP4."""

    @abstractmethod
    def probe(self, path: Path) -> MediaInfo:
        """Read duration / dimensions / codecs / loudness from a media file."""

    def supports(self, capability: str) -> bool:
        return capability in self.capabilities

    def available(self) -> tuple[bool, str]:
        """Whether the underlying toolchain is usable right now."""
        return True, f"{self.name} ready"


# =========================================================================== #
# 7. Music / SFX
# =========================================================================== #
@dataclass(frozen=True, slots=True)
class MusicRequest:
    """Ask for a licensable bed matching an emotional target."""

    mood: str
    duration_seconds: float
    output_path: Path
    bpm: int | None = None
    allow_vocals: bool = False
    exclude: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class MusicResult:
    track_path: Path
    provider: str
    license: SourceLicense
    title: str = ""
    attribution: str = ""
    source_url: str = ""
    duration_seconds: float = 0.0
    license_evidence: str = ""


class MusicProvider(ABC):
    """Music/SFX with *auditable* licensing.

    Every result must carry a licence plus evidence (licence URL or library
    manifest row); ``UNKNOWN`` licences are rejected by the quality gate.
    """

    name: str = "music"

    @abstractmethod
    def fetch(self, request: MusicRequest) -> MusicResult:
        """Return a licensed track for the requested mood and duration."""


# =========================================================================== #
# 8. Storage
# =========================================================================== #
class StorageProvider(ABC):
    """Byte/blob persistence. Local filesystem today, S3/GCS later."""

    name: str = "storage"

    @abstractmethod
    def write_bytes(self, key: str, data: bytes) -> Path:
        """Persist ``data`` under ``key`` and return the local path to read it back."""

    @abstractmethod
    def read_bytes(self, key: str) -> bytes: ...

    @abstractmethod
    def write_text(self, key: str, text: str, *, encoding: str = "utf-8") -> Path: ...

    @abstractmethod
    def read_text(self, key: str, *, encoding: str = "utf-8") -> str: ...

    @abstractmethod
    def exists(self, key: str) -> bool: ...

    @abstractmethod
    def delete(self, key: str) -> bool: ...

    @abstractmethod
    def list_keys(self, prefix: str = "") -> Sequence[str]: ...

    @abstractmethod
    def local_path(self, key: str) -> Path:
        """A filesystem path usable by external tools (ffmpeg, uploads).

        Media backends cannot stream from a URL, so storage must expose a
        materialised path even when the real backend is remote.
        """

    def health(self) -> tuple[bool, str]:
        return True, f"{self.name} ready"


# =========================================================================== #
# 9. Publishing
# =========================================================================== #
@dataclass(frozen=True, slots=True)
class PublishRequest:
    video_path: Path
    metadata: VideoMetadata
    thumbnail_path: Path | None = None
    privacy: Literal["public", "unlisted", "private", "scheduled"] = "private"
    schedule_at: str | None = None
    dry_run: bool = True


@dataclass(frozen=True, slots=True)
class PublishResult:
    video_id: str
    url: str
    status: str
    provider: str
    published_at: str = ""
    scheduled_for: str | None = None
    dry_run: bool = True


class PublishingProvider(ABC):
    """Upload/schedule to YouTube (or any target channel)."""

    name: str = "publishing"

    @abstractmethod
    def publish(self, request: PublishRequest) -> PublishResult: ...

    @abstractmethod
    def update_metadata(self, video_id: str, metadata: VideoMetadata) -> PublishResult: ...

    def health(self) -> tuple[bool, str]:
        return True, f"{self.name} ready"


# =========================================================================== #
# 10. Analytics
# =========================================================================== #
@dataclass(frozen=True, slots=True)
class PerformanceSnapshot:
    """Per-video performance, the training signal for the feedback loop."""

    video_id: str
    title: str = ""
    published_at: str = ""
    views: int = 0
    likes: int = 0
    comments: int = 0
    shares: int = 0
    watch_time_minutes: float = 0.0
    average_view_duration_seconds: float = 0.0
    impressions: int = 0
    click_through_rate: float = 0.0
    impressions_click_through_rate: float = 0.0
    average_percentage_viewed: float = 0.0
    subscriber_delta: int = 0
    retrieved_at: str = ""

    @property
    def engagement_rate(self) -> float:
        if self.views <= 0:
            return 0.0
        return round((self.likes + self.comments + self.shares) / self.views, 6)

    @property
    def retention(self) -> float:
        return round(self.average_percentage_viewed, 6)

    def hook_performance(self) -> float:
        """Blend of CTR and retention: the signal used to rank future topics."""
        ctr = min(self.click_through_rate, 0.2) / 0.2
        retention = min(self.retention, 0.6) / 0.6
        return round(0.6 * ctr + 0.4 * retention, 6)


class AnalyticsProvider(ABC):
    """Collect performance data for previously published videos."""

    name: str = "analytics"

    @abstractmethod
    def fetch(
        self,
        video_ids: Sequence[str] = (),
        *,
        since_days: int = 28,
    ) -> Sequence[PerformanceSnapshot]:
        """Return snapshots for ``video_ids`` (or all recent videos when empty)."""


# =========================================================================== #
# helpers
# =========================================================================== #
def _extract_json(text: str) -> Any:
    """Best-effort JSON extraction from a model response."""
    import json

    fenced = text.strip()
    if fenced.startswith("```"):
        fenced = fenced.strip("`")
        fenced = fenced.split("\n", 1)[1] if "\n" in fenced else fenced
        fenced = fenced.rsplit("```", 1)[0]
    try:
        return json.loads(fenced)
    except json.JSONDecodeError:
        pass
    for opener, closer in (("{", "}"), ("[", "]")):
        start, end = fenced.find(opener), fenced.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(fenced[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"model response did not contain parsable JSON: {text[:200]!r}")