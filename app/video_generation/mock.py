"""Mock video-generation backend.

Produces a *real* H.264 MP4 of the requested duration/size using ffmpeg's
``zoompan`` filter (a genuine Ken Burns move), so downstream stages - clip
probing, timeline assembly, loudness handling, quality gates - are exercised
against actual video files rather than placeholders.

This is intentionally not a diffusion model. It exists so the video-generation
*slot* in the pipeline is real and testable before any weights are downloaded.
"""

from __future__ import annotations

import math
from pathlib import Path

from app.core.enums import Capability, SourceLicense
from app.core.ffmpeg import run_ffmpeg
from app.core.ids import stable_hash
from app.core.logging import get_logger
from app.core.providers.base import (
    EditorCapability,
    VideoClipRequest,
    VideoClipResult,
    VideoProvider,
)
from app.core.providers.registry import register

_logger = get_logger("video_generation.mock")


@register(
    Capability.VIDEO,
    "mock",
    description="ffmpeg Ken Burns animation from a still (CPU, no weights)",
)
class MockVideoProvider(VideoProvider):
    """Animated still -> clip, with optional pan/zoom motion."""

    name = "mock"
    capabilities = frozenset({EditorCapability.KEN_BURNS.value, "still_to_clip", "image_conditioning"})

    def generate(self, request: VideoClipRequest) -> VideoClipResult:
        output = Path(request.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        seconds = max(0.8, request.num_frames / max(request.fps, 1))
        seed = request.seed if request.seed is not None else stable_hash(request.prompt, "clip")

        filtergraph = _zoompan_filter(
            source=Path(request.image_conditioning) if request.image_conditioning else None,
            seconds=seconds,
            fps=request.fps,
            width=request.width,
            height=request.height,
            seed=seed,
        )

        args: list[str] = []
        if request.image_conditioning is None:
            args += [
                "-f", "lavfi",
                "-i",
                f"color=c=0x0F172A:s={request.width}x{request.height}:r={request.fps}:d={seconds:.3f}",
            ]
        else:
            args += [
                "-loop", "1",
                "-framerate", str(request.fps),
                "-i", str(request.image_conditioning),
            ]

        args += [
            "-vf",
            filtergraph,
            "-t",
            f"{seconds:.3f}",
            "-r",
            str(request.fps),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ]
        run_ffmpeg(args, timeout=900)
        _logger.info(
            "mock clip rendered",
            extra={
                "path": str(output),
                "seconds": round(seconds, 3),
                "size": f"{request.width}x{request.height}",
                "seed": seed,
            },
        )
        return VideoClipResult(
            video_path=output,
            provider=self.name,
            model_id="kenburns-v1",
            duration_seconds=round(seconds, 3),
            fps=request.fps,
            width=request.width,
            height=request.height,
            seed=seed,
            license=SourceLicense.GENERATED,
        )

    def health(self) -> tuple[bool, str]:
        from app.core.ffmpeg import ffmpeg_path

        return bool(ffmpeg_path()), ("ffmpeg available" if ffmpeg_path() else "ffmpeg missing")


def _zoompan_filter(
    *,
    source: Path | None,
    seconds: float,
    fps: int,
    width: int,
    height: int,
    seed: int,
) -> str:
    """Build a zoompan filtergraph that pans/zooms over ``seconds``."""
    if source is None:
        base = ""
    else:
        base = f"scale={int(width * 1.35)}:-2:flags=lanczos"

    frames = max(1, int(seconds * fps))
    direction = seed % 4
    zoom_start = 1.02 + (seed % 7) * 0.012
    zoom_end = zoom_start + 0.14 + (seed % 5) * 0.02
    x_expr = ["iw/2-(iw/zoom/2)", "iw/2-(iw/zoom/2)+10", "iw/2-(iw/zoom/2)-10", "iw/2-(iw/zoom/2)"][direction]
    y_expr = ["ih/2-(ih/zoom/2)", "ih/2-(ih/zoom/2)-12", "ih/2-(ih/zoom/2)+12", "ih/2-(ih/zoom/2)"][direction]

    zoompan = (
        f"zoompan=z='min(zoom+{(zoom_end - zoom_start) / max(frames, 1):.6f},{zoom_end:.3f})'"
        f":x='{x_expr}'"
        f":y='{y_expr}'"
        f":d={frames}"
        f":s={width}x{height}"
        f":fps={fps}"
    )
    chain = [part for part in (base, zoompan, "format=yuv420p") if part]
    return ",".join(chain)


def clip_frames(seconds: float, fps: int) -> int:
    return max(1, int(math.ceil(seconds * fps)))


__all__ = ["MockVideoProvider", "clip_frames"]