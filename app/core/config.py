"""Configuration management.

Precedence, lowest to highest:

1. dataclass defaults (``config/settings.yaml`` ships those too)
2. ``config/settings.yaml``
3. ``.env`` / process environment
4. explicit CLI flags

Secrets are only ever read from the environment; this module refuses to start a
real provider when its key is missing instead of silently degrading. No key,
token or URL literal is written into the source tree.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

from app.core.enums import Capability, ComputeProvider
from app.core.errors import ConfigError
from app.core.paths import PROJECT_ROOT, Paths

ENV_PREFIX = "YAF_"

_TRUE = {"1", "true", "yes", "on", "y"}
_FALSE = {"0", "false", "no", "off", "n"}


# --------------------------------------------------------------------------- #
# Section dataclasses
# --------------------------------------------------------------------------- #
@dataclass(slots=True)
class AppSection:
    env: str = "dev"
    log_level: str = "INFO"
    log_format: str = "console"
    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"


@dataclass(slots=True)
class ProviderSection:
    """Which concrete backend implements each capability."""

    llm: str = "mock"
    research: str = "mock"
    tts: str = "mock"
    image: str = "mock"
    video: str = "mock"
    editor: str = "ffmpeg"
    music: str = "mock"
    storage: str = "local"
    publishing: str = "mock"
    analytics: str = "mock"

    def for_capability(self, capability: Capability | str) -> str:
        value = getattr(self, str(capability), None)
        if value is None:
            raise ConfigError(f"no provider configured for capability '{capability}'")
        return str(value)

    @property
    def is_all_mock(self) -> bool:
        """True when the whole stack runs offline and free (no external service)."""
        offline = {
            Capability.LLM: "mock",
            Capability.RESEARCH: "mock",
            Capability.TTS: "mock",
            Capability.IMAGE: "mock",
            Capability.VIDEO: "mock",
            Capability.MUSIC: "mock",
            Capability.STORAGE: "local",
            Capability.PUBLISHING: "mock",
            Capability.ANALYTICS: "mock",
        }
        for capability, expected in offline.items():
            if getattr(self, capability.value) != expected:
                return False
        return getattr(self, Capability.EDITOR.value) in {"mock", "ffmpeg"}


@dataclass(slots=True)
class VideoModelSection:
    """Knobs for the pluggable video-generation backend.

    ``backend`` selects the implementation (ltx | hunyuan | wan | api | mock);
    everything else is passed through to that backend untouched, so adding a new
    model never requires touching pipeline code.
    """

    backend: str = "mock"
    checkpoint: str = ""
    dtype: str = "bfloat16"
    device: str = "cuda"
    steps: int = 28
    guidance_scale: float = 3.0
    num_frames: int = 97
    fps: int = 24
    width: int = 768
    height: int = 1344
    seed: int | None = None
    max_shots: int = 6
    download_weights: bool = False
    style: str = "editorial_bold"
    extra: dict[str, Any] = field(default_factory=dict)

    def resolved_checkpoint(self) -> str:
        return self.checkpoint or self.backend


@dataclass(slots=True)
class ComputeSection:
    """Where GPU work runs. Phase 1 stays on ``local`` (CPU)."""

    provider: str = ComputeProvider.LOCAL.value
    gpu_count: int = 0
    gpu_type: str = ""
    workspace: str = ""
    base_url: str = ""
    idle_timeout_seconds: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_gpu(self) -> bool:
        return self.gpu_count > 0 or self.gpu_type.lower() not in {"", "none", "cpu"}


@dataclass(slots=True)
class MediaSection:
    """Output format targets for one content profile.

    Defaults describe a Short; the long profile overrides them via
    :data:`PROFILE_MEDIA_DEFAULTS` when ``pipeline.profile`` is set.
    """

    width: int = 1080
    height: int = 1920
    fps: int = 30
    target_duration_seconds: float = 45.0
    min_duration_seconds: float = 15.0
    max_duration_seconds: float = 60.0
    video_bitrate: str = "6M"
    preset: str = "veryfast"
    crf: int = 20
    audio_bitrate: str = "192k"
    sample_rate: int = 44100
    music_gain_db: float = -20.0
    keep_edit_intermediates: bool = False
    sfx_library_dir: str = ""

    @property
    def orientation(self) -> str:
        """``portrait`` for Shorts (9:16), ``landscape`` for long-form (16:9)."""
        if self.width * 16 == self.height * 9:
            return "portrait"
        if self.width * 9 == self.height * 16:
            return "landscape"
        return "unknown"


PROFILE_MEDIA_DEFAULTS: dict[str, dict[str, float | int | str]] = {
    "short": {
        "width": 1080,
        "height": 1920,
        "fps": 30,
        "target_duration_seconds": 45.0,
        "min_duration_seconds": 15.0,
        "max_duration_seconds": 60.0,
    },
    "long": {
        "width": 1920,
        "height": 1080,
        "fps": 30,
        "target_duration_seconds": 480.0,
        "min_duration_seconds": 300.0,
        "max_duration_seconds": 1800.0,
    },
}


def profile_names() -> tuple[str, ...]:
    return tuple(sorted(PROFILE_MEDIA_DEFAULTS))


@dataclass(slots=True)
class QualitySection:
    fail_on_blocker: bool = True
    min_acceptable_score: float = 0.6
    max_silence_ratio: float = 0.35
    min_caption_cps: float = 8.0
    max_caption_cps: float = 22.0
    target_loudness_lufs: float = -14.0
    loudness_tolerance_lu: float = 3.0


@dataclass(slots=True)
class ResearchSection:
    max_sources: int = 6
    max_words_per_source: int = 1200
    request_timeout_seconds: float = 20.0
    user_agent: str = "youtube-ai-factory/0.1 (research bot; set YAF_USER_AGENT with contact)"
    require_permissive_license: bool = True
    blocked_keywords: tuple[str, ...] = ()


@dataclass(slots=True)
class YouTubeSection:
    """Publishing/analytics credentials. Empty in Phase 1 by design."""

    client_id: str = ""
    client_secret: str = ""
    refresh_token: str = ""
    channel_id: str = ""
    token_file: str = ""
    api_base_url: str = "https://www.googleapis.com/youtube/v3"
    default_privacy: str = "private"
    default_category_id: str = "27"
    dry_run: bool = True


@dataclass(slots=True)
class PipelineSection:
    """Pipeline toggles plus the active content profile.

    ``profile`` ("short" | "long") selects per-profile media defaults
    (resolution, duration budget); yaml/env overrides still win.
    """

    profile: str = "short"
    long_form_shots_per_beat: int = 2
    enable_video_generation: bool = False
    enable_publishing: bool = False
    enable_analytics: bool = False
    enable_captions: bool = True
    enable_music: bool = True
    stop_after: str = ""
    retry_attempts: int = 3
    seed: int | None = None
    min_free_gb: float = 2.0


@dataclass(slots=True)
class TtsSection:
    """Narration voice settings, independent of the TTS provider.

    ``voice_id`` must be one the active provider lists (mock-narrator,
    en_US-lessac-medium, ...). Speed/pitch are 1.0-normalised multipliers.
    """

    voice_id: str = ""
    speed: float = 1.0
    pitch: float = 1.0


@dataclass(slots=True)
class LlmSection:
    """OpenAI-compatible chat endpoint settings (Ollama, Groq, vLLM, ...).

    ``api_key`` may stay empty for local servers (Ollama ignores it). The
    default provider remains the offline mock; these values only matter when
    ``YAF_LLM_PROVIDER=openai``.
    """

    base_url: str = ""
    api_key: str = ""
    model: str = ""
    timeout_seconds: float = 120.0
    json_mode: bool = True


@dataclass(frozen=True, slots=True)
class Config:
    """Fully resolved application configuration.

    Immutable; the loader builds the mutable sections and hands them in.
    """

    app: AppSection = field(default_factory=AppSection)
    providers: ProviderSection = field(default_factory=ProviderSection)
    video_model: VideoModelSection = field(default_factory=VideoModelSection)
    compute: ComputeSection = field(default_factory=ComputeSection)
    media: MediaSection = field(default_factory=MediaSection)
    quality: QualitySection = field(default_factory=QualitySection)
    research: ResearchSection = field(default_factory=ResearchSection)
    tts: TtsSection = field(default_factory=TtsSection)
    llm: LlmSection = field(default_factory=LlmSection)
    youtube: YouTubeSection = field(default_factory=YouTubeSection)
    pipeline: PipelineSection = field(default_factory=PipelineSection)
    paths: Paths = field(default_factory=lambda: Paths.build())

    # -- helpers ------------------------------------------------------------ #
    def validate(self) -> Config:
        """Fail fast on internally inconsistent settings."""
        if self.media.orientation == "unknown":
            raise ConfigError(
                f"media must be exactly 9:16 (Shorts) or 16:9 (long-form), "
                f"got {self.media.width}x{self.media.height}"
            )
        expected = "portrait" if self.pipeline.profile == "short" else "landscape"
        if self.pipeline.profile in PROFILE_MEDIA_DEFAULTS and self.media.orientation != expected:
            raise ConfigError(
                f"profile {self.pipeline.profile!r} expects {expected} media, "
                f"got {self.media.orientation} ({self.media.width}x{self.media.height})"
            )
        if self.media.fps <= 0:
            raise ConfigError("media.fps must be positive")
        if not self.media.min_duration_seconds <= self.media.target_duration_seconds <= self.media.max_duration_seconds:
            raise ConfigError("media.target_duration_seconds must lie within min/max")
        if self.providers.llm in {"openai", "openai_compat"} and not self.llm.base_url:
            raise ConfigError(
                f"llm provider {self.providers.llm!r} selected but YAF_LLM_BASE_URL is empty; "
                "set it to your endpoint (e.g. http://localhost:11434/v1 for Ollama)"
            )
        if self.providers.llm == "gemini" and not self.llm.api_key:
            raise ConfigError(
                "llm provider 'gemini' selected but no API key: set GEMINI_API_KEY "
                "(create one free at aistudio.google.com/apikey; no credit card "
                "needed for the key itself)"
            )
        if self.providers.editor == "ffmpeg" and not self.app.ffmpeg_binary:
            raise ConfigError("editor 'ffmpeg' selected but app.ffmpeg_binary is empty")
        if self.pipeline.enable_publishing and self.providers.publishing == "mock":
            raise ConfigError(
                "publishing is enabled but the publishing provider is 'mock'; "
                "set YAF_PUBLISHING_PROVIDER=youtube and supply OAuth credentials"
            )
        if self.pipeline.enable_video_generation and self.effective_video_backend == "mock":
            raise ConfigError(
                "video generation is enabled but the video backend is 'mock'; "
                "set YAF_VIDEO_PROVIDER / YAF_VIDEO_MODEL_BACKEND"
            )
        return self

    @property
    def effective_video_backend(self) -> str:
        """Resolve the concrete video provider from the two config aliases.

        ``YAF_VIDEO_PROVIDER`` (``providers.video``) wins when it selects a real
        backend; otherwise ``video_model.backend`` is used. This lets
        ``YAF_VIDEO_PROVIDER=hyperframes`` work even though
        ``video_model.backend`` still defaults to ``mock`` for Phase 1 tests.
        """
        if self.providers.video and self.providers.video != "mock":
            return self.providers.video
        return self.video_model.backend or self.providers.video or "mock"

    @property
    def fingerprint(self) -> str:
        """Stable hash of the non-secret config; identifies a run's setup."""
        material = json.dumps(self.public_dict(), sort_keys=True, default=str)
        return hashlib.blake2b(material.encode("utf-8"), digest_size=8).hexdigest()

    def public_dict(self) -> dict[str, Any]:
        """Config as a dict with every secret replaced by a boolean."""
        return _to_dict(self, redact=True)

    def redacted(self) -> str:
        """One-line summary safe to write to logs."""
        return json.dumps(self.public_dict(), sort_keys=True, default=str)


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_dotenv_file(path: Path, *, override: bool = False) -> dict[str, str]:
    """Minimal ``.env`` reader.

    Deliberately not python-dotenv: no interpolation, no export-statement
    support, no surprises. Values already in the environment win unless
    ``override`` is set.
    """
    if not path.is_file():
        return {}
    loaded: dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower().startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            loaded[key] = value
            if override or key not in os.environ:
                os.environ[key] = value
    return loaded


def _coerce(value: Any, annotation: Any) -> Any:
    """Best-effort cast of an env string / yaml value into the field type."""
    if annotation is bool or annotation == bool:
        if isinstance(value, bool):
            return value
        text = str(value).strip().lower()
        if text in _TRUE:
            return True
        if text in _FALSE:
            return False
        raise ConfigError(f"cannot interpret {value!r} as boolean")
    if annotation is int or annotation == int:
        return int(str(value).strip())
    if annotation is float or annotation == float:
        return float(str(value).strip())
    if annotation is str or annotation == str:
        return str(value).strip()
    origin = get_origin(annotation)
    if origin is tuple:
        args = get_args(annotation)
        inner = args[0] if args else str
        if isinstance(value, (list, tuple)):
            return tuple(_coerce(item, inner) for item in value)
        text = str(value).strip()
        if not text:
            return ()
        return tuple(part.strip() for part in text.split(",") if part.strip())
    if origin is dict or annotation is dict:
        if isinstance(value, dict):
            return dict(value)
        text = str(value).strip()
        if not text:
            return {}
        return json.loads(text)
    return value


def _hints(instance: Any) -> dict[str, Any]:
    """Resolved annotations for a dataclass instance.

    ``get_type_hints`` must receive the *class*: for a ``slots=True`` dataclass
    instance it falls back to empty globals and every ``from __future__ import
    annotations`` string annotation fails to evaluate.
    """
    return get_type_hints(type(instance))


def _assign(instance: Any, prefix: str, env: dict[str, str], *, strict: bool) -> list[str]:
    """Overlay matching env vars onto a dataclass instance; returns consumed keys."""
    consumed: list[str] = []
    if not is_dataclass(instance):
        return consumed
    hints = _hints(instance)
    for f in fields(instance):
        env_key = f"{ENV_PREFIX}{prefix}{f.name.upper()}"
        if env_key not in env:
            continue
        try:
            setattr(instance, f.name, _coerce(env[env_key], hints.get(f.name, str)))
        except (ConfigError, ValueError, TypeError, json.JSONDecodeError) as exc:
            if strict:
                raise ConfigError(f"invalid value for {env_key}: {exc}") from exc
        else:
            consumed.append(env_key)
    return consumed


def _apply_yaml(section: Any, data: dict[str, Any] | None) -> None:
    if not data or not is_dataclass(section):
        return
    known = {f.name for f in fields(section)}
    for key, value in data.items():
        if key in known:
            setattr(section, key, value)


def _to_dict(obj: Any, *, redact: bool) -> Any:
    if isinstance(obj, Paths):
        return {
            "project_root": str(obj.project_root),
            "data_root": str(obj.data_root),
            "jobs_root": str(obj.jobs_root),
        }
    if isinstance(obj, Path):
        return str(obj)
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _to_dict(getattr(obj, f.name), redact=redact) for f in fields(obj)}
    if isinstance(obj, dict):
        return {key: _to_dict(value, redact=redact) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_dict(item, redact=redact) for item in obj]
    if redact and isinstance(obj, str) and _looks_secret(obj):
        return "***set***" if obj else ""
    return obj


_SECRET_HINTS = ("apikey", "api_key", "access_key", "bearer ", "-----begin")
_SECRET_PREFIXES = ("sk-", "ghp_", "gho_", "xox", "AKIA", "ya29.", "hf_", "r8_")
_SECRET_CHARS = frozenset("-_")


def _looks_secret(value: str) -> bool:
    """Heuristic used for log redaction.

    A false positive only hides a harmless string; a false negative leaks a
    credential, so the check errs towards over-matching.
    """
    if len(value) < 12:
        return False
    lowered = value.lower()
    if any(hint in lowered for hint in _SECRET_HINTS):
        return True
    if any(lowered.startswith(prefix.lower()) for prefix in _SECRET_PREFIXES):
        return True
    digits = sum(ch.isdigit() for ch in value)
    if digits >= 16 and sum(ch in "=-_./+" for ch in value) >= 2:
        return True
    if sum(ch in _SECRET_CHARS for ch in value) >= 4 and digits >= 8:
        return True
    return False


SECTIONS: dict[str, type] = {
    "app": AppSection,
    "providers": ProviderSection,
    "video_model": VideoModelSection,
    "compute": ComputeSection,
    "media": MediaSection,
    "quality": QualitySection,
    "research": ResearchSection,
    "tts": TtsSection,
    "llm": LlmSection,
    "youtube": YouTubeSection,
    "pipeline": PipelineSection,
}


def load_config(
    env: dict[str, str] | None = None,
    *,
    project_root: Path | None = None,
    config_dir: Path | None = None,
    dotenv: bool = True,
    strict: bool = False,
) -> Config:
    """Build a :class:`Config` from defaults, yaml files and environment."""
    root = (project_root or PROJECT_ROOT).resolve()
    if dotenv:
        load_dotenv_file(root / ".env")
    environ = dict(os.environ if env is None else env)

    config_dir = config_dir or (root / "config")
    yaml_data = _read_yaml(config_dir / "settings.yaml") or {}
    providers_yaml = _read_yaml(config_dir / "providers.yaml") or {}
    if providers_yaml:
        yaml_data.setdefault("providers", {}).update(providers_yaml.get("providers", {}))

    sections: dict[str, Any] = {}

    def build_section(name: str, defaults: dict[str, Any] | None = None) -> Any:
        instance = _instantiate(SECTIONS[name])
        if defaults:
            for key, value in defaults.items():
                if hasattr(instance, key):
                    setattr(instance, key, value)
        _apply_yaml(instance, yaml_data.get(name))
        _assign(instance, f"{name.upper()}_", environ, strict=strict)
        return instance

    pipeline = build_section("pipeline")
    profile = getattr(pipeline, "profile", "short") or "short"
    if profile not in PROFILE_MEDIA_DEFAULTS:
        if strict:
            raise ConfigError(
                f"unknown content profile {profile!r}; choose one of {', '.join(profile_names())}"
            )
        profile = "short"
    sections["pipeline"] = pipeline
    sections["media"] = build_section("media", PROFILE_MEDIA_DEFAULTS[profile])
    for name in SECTIONS:
        if name in ("pipeline", "media"):
            continue
        sections[name] = build_section(name)

    data_root = environ.get(f"{ENV_PREFIX}DATA_DIR") or str(root / "data")
    jobs_root = environ.get(f"{ENV_PREFIX}JOBS_DB")
    paths = Paths.build(
        project_root=root,
        data_root=Path(data_root).expanduser(),
        jobs_root=Path(jobs_root).parent if jobs_root else (root / "jobs"),
    )

    # Google-standard env name (no YAF_ prefix) maps onto the alias table.
    if "GEMINI_API_KEY" in environ and f"{ENV_PREFIX}GEMINI_API_KEY" not in environ:
        environ[f"{ENV_PREFIX}GEMINI_API_KEY"] = environ["GEMINI_API_KEY"]

    config = Config(paths=paths, **sections)
    _apply_provider_aliases(config.providers, environ, strict=strict)
    _apply_cross_section_aliases(config, environ, strict=strict)
    return config.validate()


GLOBAL_ENV_ALIASES: dict[str, tuple[str, str]] = {
    "VIDEO_MODEL_CHECKPOINT": ("video_model", "checkpoint"),
    "VIDEO_MODEL_BACKEND": ("video_model", "backend"),
    "VIDEO_TEMPLATE_STYLE": ("video_model", "style"),
    "COMPUTE_PROVIDER": ("compute", "provider"),
    "COMPUTE_GPU_COUNT": ("compute", "gpu_count"),
    "COMPUTE_GPU_TYPE": ("compute", "gpu_type"),
    "COMPUTE_BASE_URL": ("compute", "base_url"),
    "PIPELINE_ENABLE_VIDEO_GENERATION": ("pipeline", "enable_video_generation"),
    "PIPELINE_ENABLE_PUBLISHING": ("pipeline", "enable_publishing"),
    "PIPELINE_FAIL_ON_QUALITY": ("pipeline", "stop_after"),
    "PIPELINE_TARGET_DURATION_SECONDS": ("media", "target_duration_seconds"),
    "PIPELINE_SEED": ("pipeline", "seed"),
    "MUSIC_GAIN_DB": ("media", "music_gain_db"),
    "MEDIA_KEEP_EDIT_INTERMEDIATES": ("media", "keep_edit_intermediates"),
    "SFX_LIBRARY_DIR": ("media", "sfx_library_dir"),
    "PIPELINE_MIN_FREE_GB": ("pipeline", "min_free_gb"),
    "GEMINI_API_KEY": ("llm", "api_key"),
    "YOUTUBE_CLIENT_ID": ("youtube", "client_id"),
    "YOUTUBE_CLIENT_SECRET": ("youtube", "client_secret"),
    "YOUTUBE_REFRESH_TOKEN": ("youtube", "refresh_token"),
    "YOUTUBE_CHANNEL_ID": ("youtube", "channel_id"),
    "YOUTUBE_TOKEN_FILE": ("youtube", "token_file"),
    "YOUTUBE_DEFAULT_PRIVACY": ("youtube", "default_privacy"),
    "YOUTUBE_CATEGORY_ID": ("youtube", "default_category_id"),
    "FFMPEG_BINARY": ("app", "ffmpeg_binary"),
    "FFPROBE_BINARY": ("app", "ffprobe_binary"),
    "RESEARCH_MAX_SOURCES": ("research", "max_sources"),
    "USER_AGENT": ("research", "user_agent"),
}


def _apply_cross_section_aliases(config: Config, env: dict[str, str], *, strict: bool) -> None:
    """Map friendly env names onto their real section/field pairs.

    ``YAF_PIPELINE_FAIL_ON_QUALITY`` is a boolean while ``pipeline.stop_after`` is
    a stage name, so that one pair is translated explicitly below.
    """
    for suffix, (section_name, field_name) in GLOBAL_ENV_ALIASES.items():
        key = f"{ENV_PREFIX}{suffix}"
        if key not in env:
            continue
        if (section_name, field_name) == ("pipeline", "stop_after"):
            continue
        section = getattr(config, section_name)
        annotation = _hints(section).get(field_name, str)
        try:
            setattr(section, field_name, _coerce(env[key], annotation))
        except (ConfigError, ValueError, TypeError, json.JSONDecodeError) as exc:
            if strict:
                raise ConfigError(f"invalid value for {key}: {exc}") from exc

    flag = f"{ENV_PREFIX}PIPELINE_FAIL_ON_QUALITY"
    if flag in env:
        try:
            fail = _coerce(env[flag], bool)
            config.quality.fail_on_blocker = fail
            config.pipeline.stop_after = "" if fail else "quality"
        except (ConfigError, ValueError) as exc:
            if strict:
                raise ConfigError(f"invalid value for {flag}: {exc}") from exc


PROVIDER_ENV_ALIASES: dict[str, tuple[str, str]] = {
    "LLM_PROVIDER": ("llm", "llm"),
    "RESEARCH_PROVIDER": ("research", "research"),
    "TTS_PROVIDER": ("tts", "tts"),
    "IMAGE_PROVIDER": ("image", "image"),
    "VIDEO_PROVIDER": ("video", "video"),
    "EDITOR_PROVIDER": ("editor", "editor"),
    "MUSIC_PROVIDER": ("music", "music"),
    "STORAGE_PROVIDER": ("storage", "storage"),
    "PUBLISHING_PROVIDER": ("publishing", "publishing"),
    "ANALYTICS_PROVIDER": ("analytics", "analytics"),
}


def _apply_provider_aliases(providers: ProviderSection, env: dict[str, str], *, strict: bool) -> None:
    """Apply the ergonomic ``YAF_<CAP>_PROVIDER`` shorthand.

    The explicit ``YAF_PROVIDERS_<NAME>`` form wins because it is applied first.
    """
    for suffix, (field_name, _) in PROVIDER_ENV_ALIASES.items():
        key = f"{ENV_PREFIX}{suffix}"
        if key not in env:
            continue
        value = env[key].strip()
        if not value:
            continue
        if not hasattr(providers, field_name):
            if strict:
                raise ConfigError(f"unknown provider alias {key}")
            continue
        setattr(providers, field_name, value)


def _instantiate(section: Any) -> Any:
    """Build a section honouring its declared field defaults."""
    return section(**{f.name: f.default for f in fields(section) if f.default is not MISSING})


def _read_yaml(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    import yaml

    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, dict) else None


_CACHED: Config | None = None


def get_config(*, refresh: bool = False) -> Config:
    """Process-wide singleton used by CLI entry points and stage helpers."""
    global _CACHED
    if _CACHED is None or refresh:
        _CACHED = load_config()
    return _CACHED


def set_config(config: Config) -> Config:
    """Install a config explicitly (tests, alternative embeddings)."""
    global _CACHED
    _CACHED = config
    return _CACHED