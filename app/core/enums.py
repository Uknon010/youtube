"""Enumerations that describe pipeline vocabulary.

These are intentionally strings so that persisted job state stays readable and
future schema migrations remain trivial.
"""

from __future__ import annotations

from enum import StrEnum


class Stage(StrEnum):
    """Ordered pipeline stages.

    The order of this enum *is* the pipeline order; the orchestrator walks it and
    resumes at the first stage that is not ``COMPLETED``.

    VOICE deliberately runs before STORYBOARD: narration is the timing
    authority, so shots are cut to the *measured* beat offsets of the audio
    rather than to estimates. That keeps picture and voice in sync by
    construction.
    """

    TOPIC_DISCOVERY = "topic_discovery"
    RESEARCH = "research"
    SCRIPTING = "scripting"
    VOICE = "voice"
    STORYBOARD = "storyboard"
    VISUALS = "visuals"
    VIDEO_GENERATION = "video_generation"
    CAPTIONS = "captions"
    MUSIC = "music"
    THUMBNAILS = "thumbnails"
    METADATA = "metadata"
    EDITING = "editing"
    QUALITY = "quality"
    PUBLISHING = "publishing"
    ANALYTICS = "analytics"


class StageStatus(StrEnum):
    """Lifecycle of a single stage inside a job."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


class JobStatus(StrEnum):
    """Lifecycle of a whole job.

    ``FAILED`` jobs remain resumable: the job store keeps every stage result, so
    ``main.py resume <job_id>`` restarts at the first non-completed stage.
    """

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


class Capability(StrEnum):
    """Provider capability keys used by the registry (``llm``, ``tts``, ...)."""

    LLM = "llm"
    RESEARCH = "research"
    TTS = "tts"
    IMAGE = "image"
    VIDEO = "video"
    EDITOR = "editor"
    MUSIC = "music"
    STORAGE = "storage"
    PUBLISHING = "publishing"
    ANALYTICS = "analytics"


class SourceLicense(StrEnum):
    """Coarse licence class attached to every research source and media asset.

    The pipeline refuses to build a script from material it cannot legally read
    and records the licence of every asset it writes to the manifest.
    """

    PERMITTED = "permitted"
    PUBLIC_DOMAIN = "public_domain"
    CC0 = "cc0"
    CC_BY = "cc_by"
    CC_BY_SA = "cc_by_sa"
    CC_BY_NC = "cc_by_nc"
    CC_BY_ND = "cc_by_nd"
    STANDARD_YOUTUBE = "standard_youtube"
    GENERATED = "generated"
    UNKNOWN = "unknown"


class AssetKind(StrEnum):
    """What a produced file represents, used by the storage manifest."""

    AUDIO = "audio"
    IMAGE = "image"
    VIDEO = "video"
    TEXT = "text"
    DATA = "data"
    SUBTITLE = "subtitle"


class ComputeProvider(StrEnum):
    """Remote/local GPU environments the compute abstraction can target."""

    LOCAL = "local"
    LIGHTNING = "lightning"
    KAGGLE = "kaggle"
    COLAB = "colab"
    RUNPOD = "runpod"
    MODAL = "modal"