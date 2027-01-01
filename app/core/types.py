"""Domain models that flow between stages.

These are the pipeline's contract. Stages accept and return these objects only,
which is what makes stages independently testable and the pipeline resumable:
every stage result is JSON-serialisable and stored in the job database.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.core.enums import AssetKind, SourceLicense

NonEmptyStr = Annotated[str, Field(min_length=1)]
PositiveSeconds = Annotated[float, Field(gt=0)]


class FrozenModel(BaseModel):
    """Base for immutable, validated payloads."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)


# --------------------------------------------------------------------------- #
# Topics
# --------------------------------------------------------------------------- #
class TopicCandidate(FrozenModel):
    """A topic under consideration before selection."""

    title: NonEmptyStr
    angle: NonEmptyStr = Field(description="Why this framing is interesting now")
    audience: NonEmptyStr = "general tech-curious viewers"
    keywords: tuple[str, ...] = ()
    novelty_score: float = Field(default=0.5, ge=0.0, le=1.0)
    demand_score: float = Field(default=0.5, ge=0.0, le=1.0)
    feasibility_score: float = Field(default=0.5, ge=0.0, le=1.0)
    safety_score: float = Field(default=1.0, ge=0.0, le=1.0)
    rationale: str = ""
    source_hint: str = ""

    @property
    def priority(self) -> float:
        """Weighted score used to rank topics; safety gates the result."""
        if self.safety_score < 0.5:
            return 0.0
        raw = 0.30 * self.novelty_score + 0.30 * self.demand_score + 0.25 * self.feasibility_score + 0.15 * self.safety_score
        return round(min(raw * self.safety_score + 0.0 * self.safety_score, 1.0), 6)

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class TopicSelection(FrozenModel):
    """Output of the topic-discovery stage."""

    selected: TopicCandidate
    runner_up: TopicCandidate | None = None
    candidates: tuple[TopicCandidate, ...] = ()
    performance_prior: dict[str, float] = Field(default_factory=dict)

    @property
    def title(self) -> str:
        return self.selected.title

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


# --------------------------------------------------------------------------- #
# Research
# --------------------------------------------------------------------------- #
class ResearchSource(FrozenModel):
    """One permitted/public source. Content is used for facts, never copied."""

    source_id: NonEmptyStr
    title: NonEmptyStr
    url: str = ""
    publisher: str = ""
    license: SourceLicense = SourceLicense.UNKNOWN
    published_at: str | None = None
    summary: str = ""
    key_facts: tuple[str, ...] = ()
    excerpt: str = ""
    word_count: int = Field(default=0, ge=0)
    permissively_licensed: bool = True

    @model_validator(mode="after")
    def _default_license(self) -> "ResearchSource":
        """Unknown licence is treated as permitted only when the source says so."""
        if self.license is SourceLicense.UNKNOWN and self.permissively_licensed:
            object.__setattr__(self, "license", SourceLicense.PERMITTED)
        return self

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class FactProvenance(FrozenModel):
    """One research fact with the sources that back it.

    ``corroborated`` means two or more *independent* sources contain the fact,
    which is the evidence bar for load-bearing claims in long-form scripts.
    """

    fact: NonEmptyStr
    source_ids: tuple[str, ...] = ()
    corroborated: bool = False

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class ResearchBundle(FrozenModel):
    """Aggregated research for one topic."""

    topic: NonEmptyStr
    sources: tuple[ResearchSource, ...] = ()
    provider: str = ""
    retrieved_at: str = ""
    notes: str = ""
    gaps: tuple[str, ...] = ()
    fact_provenance: tuple[FactProvenance, ...] = ()

    @property
    def corroborated_count(self) -> int:
        return sum(1 for item in self.fact_provenance if item.corroborated)

    @property
    def fact_pool(self) -> tuple[str, ...]:
        facts: list[str] = []
        for source in self.sources:
            facts.extend(source.key_facts)
        return tuple(facts)

    @property
    def all_licensed(self) -> bool:
        return all(source.permissively_licensed for source in self.sources)

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


# --------------------------------------------------------------------------- #
# Script
# --------------------------------------------------------------------------- #
class ScriptBeat(FrozenModel):
    """A narration beat with an explicit structural classification.

    Long-form scripts use ``section_N`` beats to group core beats into
    chapters; Shorts stay in the flat hook/context/core/payoff/cta shape.
    """

    label: str = "core_1"
    narration: NonEmptyStr
    on_screen_text: str = ""
    approx_seconds: float = Field(default=4.0, gt=0)
    keywords: tuple[str, ...] = ()

    @field_validator("label")
    @classmethod
    def _label_pattern(cls, value: str) -> str:
        import re

        if not re.fullmatch(r"(hook|context|core_\d+|section_\d+|payoff|cta)", value.strip().lower()):
            raise ValueError(
                f"beat label must be hook|context|core_N|section_N|payoff|cta, got {value!r}"
            )
        return value.strip().lower()


class Script(FrozenModel):
    """Original narration script."""

    topic: NonEmptyStr
    title_working: NonEmptyStr
    hook: NonEmptyStr
    beats: tuple[ScriptBeat, ...]
    target_duration_seconds: float = Field(default=45.0, gt=0)
    originality_statement: str = ""
    tone: str = "energetic, concrete, no hype"
    cta: str = ""

    @field_validator("beats")
    @classmethod
    def _min_beats(cls, beats: tuple[ScriptBeat, ...]) -> tuple[ScriptBeat, ...]:
        if len(beats) < 2:
            raise ValueError("a script needs at least two beats")
        return beats

    @property
    def narration_text(self) -> str:
        return "\n".join(beat.narration for beat in self.beats)

    @property
    def word_count(self) -> int:
        return len(self.narration_text.split())

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


# --------------------------------------------------------------------------- #
# Storyboard
# --------------------------------------------------------------------------- #
class Shot(FrozenModel):
    """One storyboard shot mapped to one script beat."""

    shot_id: NonEmptyStr
    beat_label: str
    start_seconds: float = Field(ge=0)
    duration_seconds: float = Field(gt=0)
    visual_prompt: NonEmptyStr
    negative_prompt: str = "text artifacts, watermark, deformed hands, blurry"
    on_screen_text: str = ""
    visual_style: str = "bold flat vector, high contrast, vertical"
    motion: Literal["static", "pan", "zoom_in", "zoom_out", "parallax"] = "zoom_in"
    use_generated_video: bool = False
    sfx_cue: str = ""
    caption: str = ""

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class Storyboard(FrozenModel):
    """Ordered shots for one content profile.

    ``portrait`` (9:16) serves Shorts; ``landscape`` (16:9) serves long-form.
    The strict exact-ratio check is deliberate: a slightly-off canvas is a
    config bug the editor would silently letterbox.
    """

    topic: NonEmptyStr
    shots: tuple[Shot, ...]
    orientation: Literal["portrait", "landscape"] = "portrait"
    width: int = Field(default=1080, ge=240)
    height: int = Field(default=1920, ge=240)
    fps: int = Field(default=30, ge=12, le=60)
    global_style: str = "bold flat vector, high contrast, vertical"
    palette: tuple[str, ...] = ("#0F172A", "#38BDF8", "#F472B6")

    @model_validator(mode="after")
    def _check_ratio(self) -> "Storyboard":
        portrait = self.width * 16 == self.height * 9
        landscape = self.width * 9 == self.height * 16
        if not (portrait or landscape):
            raise ValueError(f"expected 9:16 or 16:9, got {self.width}x{self.height}")
        expected = "portrait" if portrait else "landscape"
        if self.orientation != expected:
            raise ValueError(
                f"orientation {self.orientation!r} does not match {self.width}x{self.height}"
            )
        return self

    @property
    def total_seconds(self) -> float:
        return round(sum(shot.duration_seconds for shot in self.shots), 3)

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


# --------------------------------------------------------------------------- #
# Media outputs
# --------------------------------------------------------------------------- #
class Narration(FrozenModel):
    """Narration audio plus per-beat timings used to align visuals."""

    audio_path: str
    duration_seconds: float = Field(gt=0)
    sample_rate: int = Field(default=44100, gt=0)
    provider: str = ""
    voice_id: str = ""
    beat_offsets: tuple[float, ...] = ()
    word_timestamps: tuple[tuple[float, float], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class VisualAsset(FrozenModel):
    """A still image produced for one shot."""

    shot_id: NonEmptyStr
    path: str
    width: int
    height: int
    provider: str
    model: str = ""
    prompt: str = ""
    seed: int | None = None
    license: SourceLicense = SourceLicense.GENERATED

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class VideoClip(FrozenModel):
    """A generated video clip for one shot."""

    shot_id: NonEmptyStr
    path: str
    duration_seconds: float = Field(gt=0)
    fps: int = Field(default=30, ge=1)
    width: int
    height: int
    provider: str
    model: str = ""
    prompt: str = ""
    seed: int | None = None
    license: SourceLicense = SourceLicense.GENERATED
    full_storyboard: bool = False

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class CaptionCue(FrozenModel):
    """One subtitle line."""

    index: int = Field(ge=1)
    start_seconds: float = Field(ge=0)
    end_seconds: float = Field(gt=0)
    text: NonEmptyStr

    @model_validator(mode="after")
    def _ordered(self) -> CaptionCue:
        if self.end_seconds <= self.start_seconds:
            raise ValueError("caption end must be after start")
        return self

    @property
    def duration(self) -> float:
        return round(self.end_seconds - self.start_seconds, 3)

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class CaptionSet(FrozenModel):
    """Captions in both upload formats."""

    srt_path: str
    vtt_path: str
    cues: tuple[CaptionCue, ...]
    language: str = "en"
    burned_path: str | None = None

    @property
    def coverage_ratio(self) -> float:
        if not self.cues:
            return 0.0
        covered = sum(cue.duration for cue in self.cues)
        return round(covered, 3)

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class MusicBed(FrozenModel):
    """A licensed music/SFX layer with its attribution obligations."""

    track_path: str
    provider: str
    title: str = ""
    license: SourceLicense = SourceLicense.UNKNOWN
    attribution: str = ""
    source_url: str = ""
    gain_db: float = Field(default=-18.0)

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class MediaInfo(FrozenModel):
    """Probed media facts (from ffprobe when available)."""

    path: str
    duration_seconds: float = Field(default=0.0, ge=0)
    width: int = Field(default=0, ge=0)
    height: int = Field(default=0, ge=0)
    fps: float = Field(default=0.0, ge=0)
    has_audio: bool = False
    has_video: bool = False
    video_codec: str = ""
    audio_codec: str = ""
    bitrate_bps: int = Field(default=0, ge=0)
    size_bytes: int = Field(default=0, ge=0)
    audio_mean_volume_db: float | None = None
    audio_peak_db: float | None = None

    @property
    def aspect_ratio(self) -> float:
        return round(self.width / self.height, 4) if self.height else 0.0

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class Thumbnail(FrozenModel):
    """Thumbnail image plus the copy baked into it."""

    path: str
    width: int = 1280
    height: int = 720
    provider: str = ""
    headline: str = ""
    subhead: str = ""
    palette: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class VideoMetadata(FrozenModel):
    """YouTube title / description / tags, plus scheduling intent."""

    title: NonEmptyStr
    description: NonEmptyStr
    tags: tuple[str, ...] = ()
    hashtags: tuple[str, ...] = ()
    category_id: str = "27"
    privacy: Literal["public", "unlisted", "private", "scheduled"] = "private"
    schedule_at: str | None = None
    made_for_kids: bool = False
    thumbnail_path: str | None = None
    research_references: tuple[str, ...] = ()

    @field_validator("title")
    @classmethod
    def _title_length(cls, value: str) -> str:
        if len(value) > 100:
            raise ValueError("YouTube titles must be <= 100 characters")
        return value

    @field_validator("description")
    @classmethod
    def _description_length(cls, value: str) -> str:
        if len(value) > 5000:
            raise ValueError("YouTube descriptions must be <= 5000 characters")
        return value

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class PublishReceipt(FrozenModel):
    """Proof that a video was handed to YouTube."""

    video_id: str
    url: str = ""
    status: str = "unknown"
    provider: str = ""
    published_at: str = ""
    scheduled_for: str | None = None
    dry_run: bool = False

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


# --------------------------------------------------------------------------- #
# Quality
# --------------------------------------------------------------------------- #
class CheckResult(FrozenModel):
    """Outcome of a single automated quality check."""

    name: str
    passed: bool
    severity: Literal["blocker", "warning", "info"] = "blocker"
    message: str = ""
    measured: float | None = None
    expected: str = ""
    suggestion: str = ""

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


class QualityReport(FrozenModel):
    """Aggregated quality report produced by the quality stage."""

    checks: tuple[CheckResult, ...] = ()
    score: float = Field(default=0.0, ge=0.0, le=1.0)
    passed: bool = False
    failure_reasons: tuple[str, ...] = ()

    @property
    def blockers(self) -> tuple[CheckResult, ...]:
        return tuple(check for check in self.checks if not check.passed and check.severity == "blocker")

    @property
    def warnings(self) -> tuple[CheckResult, ...]:
        return tuple(check for check in self.checks if not check.passed and check.severity == "warning")

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


# --------------------------------------------------------------------------- #
# Asset manifest
# --------------------------------------------------------------------------- #
class AssetRecord(FrozenModel):
    """One row of the content-asset ledger (licence compliance + provenance)."""

    kind: AssetKind
    path: str
    producer: str
    source: str = ""
    license: SourceLicense = SourceLicense.GENERATED
    attribution: str = ""
    sha256: str = ""
    created_at: str = ""
    metadata: dict[str, object] = Field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")


# --------------------------------------------------------------------------- #
# Pipeline context
# --------------------------------------------------------------------------- #
class PipelineContext(FrozenModel):
    """Everything a stage needs to do its job.

    A stage receives the accumulated outputs of all previous stages plus the job
    identity, and returns a small dict of new outputs. That single design choice
    is what makes resume trivial: state is just this model's JSON in SQLite.
    """

    job_id: str
    seed_topic: str
    config_fingerprint: str = ""
    selection: TopicSelection | None = None
    research: ResearchBundle | None = None
    script: Script | None = None
    storyboard: Storyboard | None = None
    narration: Narration | None = None
    visuals: tuple[VisualAsset, ...] = ()
    clips: tuple[VideoClip, ...] = ()
    captions: CaptionSet | None = None
    music: MusicBed | None = None
    thumbnail: Thumbnail | None = None
    metadata: VideoMetadata | None = None
    final_video: MediaInfo | None = None
    quality: QualityReport | None = None
    receipt: PublishReceipt | None = None
    extras: dict[str, object] = Field(default_factory=dict)

    def merged(self, **updates: object) -> PipelineContext:
        """Return a new context with ``updates`` applied (never mutates)."""
        return self.model_copy(update=dict(updates))

    def to_dict(self) -> dict[str, object]:
        return self.model_dump(mode="json")