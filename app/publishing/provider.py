"""Publishing stage: metadata generation + YouTube upload.

Two hard safety rules:

1. The real YouTube provider is *never* selectable without explicit opt-in
   (``YAF_PUBLISHING_PROVIDER=youtube`` **and**
   ``YAF_PUBLISHING_ENABLED=true``). Phase 1 ships with publishing disabled and
   the mock provider, which validates the full request shape and returns a
   fake receipt.
2. Default privacy is ``private``. Nothing is public without a human or an
   explicit config change.

OAuth is the only supported credential flow: no passwords, no API keys with
global scope, no secrets in code. ``client_secret`` lives in ``.env`` (gitignored)
and the refresh token in ``jobs/youtube_token.json`` (also gitignored).
"""

from __future__ import annotations

from pathlib import Path

from app.core.config import Config
from app.core.enums import Capability, SourceLicense
from app.core.errors import ConfigError, ProviderDisabledError
from app.core.ids import utcnow_iso
from app.core.logging import get_logger
from app.core.providers.base import (
    LLMMessage,
    LLMProvider,
    LLMRequest,
    PublishRequest,
    PublishResult,
    PublishingProvider,
)
from app.core.providers.registry import register
from app.core.types import (
    PublishReceipt,
    ResearchBundle,
    Script,
    Thumbnail,
    VideoMetadata,
)
from app.scripting.prompts import LLMMetadata, SYSTEM_TELEVISION

_logger = get_logger("publishing")


class MetadataBuilder:
    """Generates title/description/tags from the script and research bundle."""

    def __init__(self, llm: LLMProvider, config: Config) -> None:
        self.llm = llm
        self.config = config

    def build(
        self,
        *,
        script: Script,
        research: ResearchBundle,
        thumbnail: Thumbnail | None = None,
        hashtags: tuple[str, ...] = ("shorts",),
        chapters: tuple[tuple[str, str], ...] = (),  # (timestamp, title) pairs
    ) -> VideoMetadata:
        request = LLMRequest(
            messages=[
                LLMMessage(role="system", content=SYSTEM_TELEVISION),
                LLMMessage(role="user", content=self._prompt(script, research, hashtags)),
            ],
            temperature=0.6,
            json_mode=True,
            seed=self.config.pipeline.seed,
        )
        payload = self.llm.structured(request, LLMMetadata)
        attribution = "\n".join(
            f"- {source.title} ({source.publisher}) {source.url}".rstrip()
            for source in research.sources
            if source.url
        )
        description = payload.description.strip()
        if chapters:
            description = f"{description}\n\n{chr(10).join(f'{stamp} {title}'.strip() for stamp, title in chapters)}"
        if attribution:
            description = f"{description}\n\nResearch references (facts only; original narration):\n{attribution}"
        if thumbnail is not None and thumbnail.headline:
            description = f"{description}\n\nThumbnail text: {thumbnail.headline}"

        tags = tuple(dict.fromkeys([*payload.tags, *hashtags, "shorts"]))[:15]
        metadata = VideoMetadata(
            title=payload.title.strip()[:100],
            description=description.strip()[:5000],
            tags=tags,
            hashtags=tuple(payload.hashtags)[:5],
            category_id=payload.category_id or self.config.youtube.default_category_id,
            privacy=self.config.youtube.default_privacy,  # type: ignore[arg-type]
            made_for_kids=bool(payload.made_for_kids),
            thumbnail_path=thumbnail.path if thumbnail else None,
            research_references=tuple(source.url for source in research.sources if source.url),
        )
        _logger.info(
            "metadata built",
            extra={
                "title": metadata.title,
                "tags": len(metadata.tags),
                "privacy": metadata.privacy,
                "references": len(metadata.research_references),
            },
        )
        return metadata

    @staticmethod
    def _prompt(script: Script, research: ResearchBundle, hashtags: tuple[str, ...]) -> str:
        sources = "\n".join(f"- {s.title} ({s.publisher})" for s in research.sources[:6]) or "- none"
        return (
            f"TASK: metadata\ntopic: {script.topic}\n"
            f"title: {script.title_working}\n\n"
            f"SCRIPT HOOK: {script.hook}\n"
            f"BEATS: {' > '.join(beat.label for beat in script.beats)}\n"
            f"SOURCES (for the references section):\n{sources}\n\n"
            "Write YouTube upload metadata.\n"
            "title: <=90 chars, specific, no clickbait, no ALL CAPS.\n"
            "description: 2-3 sentences summary + a references list; mention it is an original explainer.\n"
            "tags: up to 12 short tags.\n"
            "hashtags: up to 3, start with #.\n"
            f"Ensure the hashtags {hashtags} are included where natural.\n"
            "Return JSON: title, description, tags[], hashtags[], category_id, privacy, made_for_kids."
        )


@register(
    Capability.PUBLISHING,
    "mock",
    description="Validates the request shape; returns a fake receipt, uploads nothing",
)
class MockPublishingProvider(PublishingProvider):
    """Full-shape dry run: the pipeline can be tested without touching YouTube."""

    name = "mock"

    def publish(self, request: PublishRequest) -> PublishResult:
        video = Path(request.video_path)
        if not video.is_file():
            raise ProviderDisabledError(self.name, f"video not found: {video}")
        _logger.info(
            "MOCK publish (no network call)",
            extra={
                "title": request.metadata.title,
                "privacy": request.privacy,
                "tags": len(request.metadata.tags),
                "bytes": video.stat().st_size,
            },
        )
        return PublishResult(
            video_id=f"mock-{abs(hash(str(video))) % 10**10}",
            url=f"https://mock.local/videos/{abs(hash(str(video))) % 10**10}",
            status="mock_uploaded",
            provider=self.name,
            published_at=utcnow_iso(),
            dry_run=True,
        )

    def update_metadata(self, video_id: str, metadata: VideoMetadata) -> PublishResult:
        _logger.info("MOCK metadata update", extra={"video_id": video_id, "title": metadata.title})
        return PublishResult(
            video_id=video_id,
            url=f"https://mock.local/videos/{video_id}",
            status="mock_updated",
            provider=self.name,
            published_at=utcnow_iso(),
            dry_run=True,
        )


@register(
    Capability.PUBLISHING,
    "youtube",
    description="YouTube Data API v3 upload (OAuth refresh token, no secrets in code)",
)
class YouTubePublishingProvider(PublishingProvider):
    """Real uploader. Gated twice: config opt-in *and* credentials present."""

    name = "youtube"
    API_SCOPE = "https://www.googleapis.com/auth/youtube.upload"
    ANALYTICS_SCOPE = "https://www.googleapis.com/auth/yt-analytics.readonly"

    def __init__(
        self,
        *,
        client_id: str = "",
        client_secret: str = "",
        refresh_token: str = "",
        channel_id: str = "",
        token_file: Path | None = None,
        dry_run: bool = True,
        enabled: bool = False,
    ) -> None:
        self.client_id = client_id
        self.client_secret = client_secret
        self.refresh_token = refresh_token
        self.channel_id = channel_id
        self.token_file = token_file
        self.dry_run = dry_run
        self.enabled = enabled

    def publish(self, request: PublishRequest) -> PublishResult:
        self._require_credentials()
        if request.dry_run or self.dry_run:
            _logger.warning(
                "YouTube provider reached in dry-run; validate request then set dry_run=false",
                extra={"title": request.metadata.title},
            )
            return PublishResult(
                video_id="",
                url="",
                status="dry_run_validated",
                provider=self.name,
                published_at=utcnow_iso(),
                dry_run=True,
            )
        raise ProviderDisabledError(
            "youtube upload",
            "The live upload path is Phase 3 work: implement the resumable-upload "
            "session (videos.insert) and OAuth refresh (google-auth). Credentials are "
            "already wired through config; no code outside this class needs to change.",
        )

    def update_metadata(self, video_id: str, metadata: VideoMetadata) -> PublishResult:
        self._require_credentials()
        raise ProviderDisabledError(
            "youtube metadata update",
            "Phase 3 work: videos.update with the same OAuth credentials.",
        )

    def _require_credentials(self) -> None:
        if not (self.client_id and self.client_secret and self.refresh_token):
            raise ConfigError(
                "YouTube publishing requires YAF_YOUTUBE_CLIENT_ID, "
                "YAF_YOUTUBE_CLIENT_SECRET and YAF_YOUTUBE_REFRESH_TOKEN in .env"
            )

    def health(self) -> tuple[bool, str]:
        if not self.enabled:
            return False, "publishing not enabled (Phase 1 default)"
        missing = [
            name
            for name, value in (
                ("YAF_YOUTUBE_CLIENT_ID", self.client_id),
                ("YAF_YOUTUBE_CLIENT_SECRET", self.client_secret),
                ("YAF_YOUTUBE_REFRESH_TOKEN", self.refresh_token),
            )
            if not value
        ]
        if missing:
            return False, f"missing {', '.join(missing)}"
        return True, "youtube credentials present"

def build_metadata_builder(config: Config, llm: LLMProvider | None = None) -> MetadataBuilder:
    provider = llm or _resolve_llm(config)
    return MetadataBuilder(provider, config)


def build_publishing_provider(config: Config) -> PublishingProvider:
    """Resolve the publishing provider, refusing unsafe real-publisher setups."""
    chosen = config.providers.publishing
    if chosen == "youtube" and not config.pipeline.enable_publishing:
        raise ProviderDisabledError(
            "publishing",
            "YAF_PUBLISHING_PROVIDER=youtube but pipeline.enable_publishing is false; "
            "set YAF_PIPELINE_ENABLE_PUBLISHING=true to opt in (Phase 3)",
        )
    if chosen == "youtube":
        return YouTubePublishingProvider(
            client_id=config.youtube.client_id,
            client_secret=config.youtube.client_secret,
            refresh_token=config.youtube.refresh_token,
            channel_id=config.youtube.channel_id,
            token_file=Path(config.youtube.token_file) if config.youtube.token_file else None,
            dry_run=config.youtube.dry_run,
            enabled=True,
        )
    provider = _registry_get(Capability.PUBLISHING, chosen, PublishingProvider)
    return provider


def _resolve_llm(config: Config) -> LLMProvider:
    return _registry_get(Capability.LLM, config.providers.llm, LLMProvider)


def _registry_get(capability: Capability, name: str, expected: type):
    from app.core.providers.registry import get_typed

    return get_typed(capability, name, expected)


def receipt_from(result: PublishResult) -> PublishReceipt:
    return PublishReceipt(
        video_id=result.video_id,
        url=result.url,
        status=result.status,
        provider=result.provider,
        published_at=result.published_at,
        scheduled_for=result.scheduled_for,
        dry_run=result.dry_run,
    )


__all__ = [
    "MetadataBuilder",
    "MockPublishingProvider",
    "YouTubePublishingProvider",
    "build_metadata_builder",
    "build_publishing_provider",
    "receipt_from",
]