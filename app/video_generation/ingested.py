"""Ingested-video provider: serves manually registered clips to the timeline.

Pairs with :mod:`app.visuals.ingested` (which owns validation + the registry):
when a storyboard shot requests generated video and ingested clips are
registered, the provider trims a library clip to the requested duration with
ffmpeg and reports its *actual* dimensions - no rescaling, no fake claims.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from app.core.enums import Capability, SourceLicense
from app.core.errors import ProviderDisabledError
from app.core.ffmpeg import run_ffmpeg
from app.core.ids import stable_hash
from app.core.logging import get_logger
from app.core.providers.base import (
    VideoClipRequest,
    VideoClipResult,
    VideoProvider,
)
from app.core.providers.registry import register
from app.visuals.ingested import assets_of_kind, parse_licence

_logger = get_logger("video_generation.ingested")


@register(
    Capability.VIDEO,
    "ingested",
    description="Serves manually ingested, licence-registered clips (trim only)",
)
class IngestedVideoProvider(VideoProvider):
    """Trim-and-serve over the ingest registry; dimensions are reported honestly."""

    name = "ingested"
    capabilities = frozenset({"ingested_source", "trim_only"})

    def __init__(self, config=None) -> None:
        from app.core.config import get_config

        self.config = config or get_config()

    def generate(self, request: VideoClipRequest) -> VideoClipResult:
        library = assets_of_kind(self.config, "video")
        if not library:
            raise ProviderDisabledError(
                self.name,
                "no ingested videos registered; run: python main.py ingest <file> "
                "--license cc0 [--attribution '...']",
            )
        index = stable_hash(str(request.output_path.name), request.prompt) % len(library)
        asset = library[index]
        wanted = round(request.num_frames / max(request.fps, 1), 3)

        output = Path(request.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        if asset.duration_seconds <= wanted + 0.05:
            shutil.copy2(asset.path, output)
            duration = asset.duration_seconds
        else:
            run_ffmpeg(
                [
                    "-i", asset.path,
                    "-t", f"{wanted:.3f}",
                    "-c:v", "libx264",
                    "-preset", "veryfast",
                    "-c:a", "aac",
                    "-movflags", "+faststart",
                    str(output),
                ],
                timeout=900,
            )
            duration = wanted
        _logger.info(
            "ingested clip served",
            extra={"asset_id": asset.asset_id, "seconds": duration, "path": str(output)},
        )
        return VideoClipResult(
            video_path=output,
            provider=self.name,
            model_id=f"ingested:{asset.asset_id}",
            duration_seconds=duration,
            fps=request.fps,
            width=asset.width,
            height=asset.height,
            license=parse_licence(asset.license),
            raw={"asset_id": asset.asset_id, "attribution": asset.attribution, "title": asset.title},
        )

    def health(self) -> tuple[bool, str]:
        library = assets_of_kind(self.config, "video")
        return (bool(library), f"{len(library)} ingested clip(s) registered" if library
                else "no ingested videos; run 'python main.py ingest ...'")


__all__ = ["IngestedVideoProvider", "SourceLicense"]