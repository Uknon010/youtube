"""Editing stage service: assemble the final 9:16 MP4."""

from __future__ import annotations

import json
import os
from pathlib import Path

from app.core.config import Config
from app.core.enums import Capability
from app.core.logging import get_logger
from app.core.providers.base import (
    EditRequest,
    MusicProvider,
    MusicRequest,
    SfxEvent,
    VideoEditor,
)
from app.core.providers.registry import get_typed
from app.core.types import (
    CaptionSet,
    MediaInfo,
    MusicBed,
    Narration,
    Storyboard,
    VideoClip,
    VisualAsset,
)
from app.editing.ffmpeg_editor import FFmpegEditor, MockEditor, build_timeline
from app.editing.music import MockMusicProvider, LibraryMusicProvider, assert_usable

_logger = get_logger("editing.service")


class EditingService:
    """Fetches a licensed music bed and renders the final video."""

    def __init__(self, editor: VideoEditor, music: MusicProvider, config: Config) -> None:
        self.editor = editor
        self.music = music
        self.config = config

    def render(
        self,
        *,
        job_id: str,
        storyboard: Storyboard,
        visuals: tuple[VisualAsset, ...],
        clips: tuple[VideoClip, ...],
        narration: Narration,
        captions: CaptionSet | None = None,
        music: MusicBed | None = None,
        burn_captions: bool = False,
    ) -> tuple[MediaInfo, MusicBed | None]:
        """Render the timeline; returns (final media info, music bed used)."""
        paths = self.config.paths
        output = paths.job_dir(job_id) / f"{job_id}.mp4"

        visuals_by_shot = {asset.shot_id: asset.path for asset in visuals}
        clips_by_shot = {clip.shot_id: clip.path for clip in clips}
        passthrough = next((clip for clip in clips if clip.full_storyboard), None)
        if passthrough is not None:
            timeline = []
        else:
            timeline = build_timeline(
                storyboard=storyboard,
                visuals=visuals_by_shot,
                clips=clips_by_shot,
                narration=narration,
            )
            if not timeline:
                from app.core.errors import StageFailedError

                raise StageFailedError("editing", "no renderable assets for any storyboard shot")

        music_path: Path | None = None
        if music is not None and music.track_path:
            music_path = Path(music.track_path)
        elif self.config.pipeline.enable_music:
            music = self.fetch_music(job_id=job_id, mood="curious, calm, optimistic", duration=narration.duration_seconds)
            music_path = Path(music.track_path)

        request = EditRequest(
            timeline=timeline,
            output_path=output,
            narration_path=Path(narration.audio_path),
            music_path=music_path,
            music_gain_db=self.config.media.music_gain_db,
            width=self.config.media.width,
            height=self.config.media.height,
            fps=self.config.media.fps,
            preset=self.config.media.preset,
            crf=self.config.media.crf,
            burn_captions=Path(captions.srt_path) if (burn_captions and captions) else None,
            passthrough_video=Path(passthrough.path) if passthrough is not None else None,
            sfx_events=_sfx_events_for(storyboard, self.config),
            extra={"keep_edit_intermediates": self.config.media.keep_edit_intermediates},
        )
        result = self.editor.render(request)
        info = result.media_info
        _logger.info(
            "final render complete",
            extra={
                "job_id": job_id,
                "path": str(result.video_path),
                "seconds": info.duration_seconds,
                "video": f"{info.width}x{info.height}@{info.fps}",
                "editor": result.provider,
                "music": bool(music_path),
                "ffmpeg": result.ffmpeg_version,
            },
        )
        (output.parent / "render_report.json").write_text(
            json.dumps(
                {
                    "video": info.to_dict(),
                    "editor": result.provider,
                    "music": music.to_dict() if music else None,
                    "ffmpeg": result.ffmpeg_version,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        return info, music

    def fetch_music(self, *, job_id: str, mood: str, duration: float) -> MusicBed:
        """Fetch, licence-gate and record a music bed for this job."""
        target = self.config.paths.sub("audio", job_id, "music_bed.wav")
        result = assert_usable(
            self.music.fetch(
                MusicRequest(
                    mood=mood,
                    duration_seconds=max(2.0, duration),
                    output_path=target,
                )
            )
        )
        return MusicBed(
            track_path=str(result.track_path),
            provider=result.provider,
            title=result.title,
            license=result.license,
            attribution=result.attribution,
            source_url=result.source_url,
            gain_db=self.config.media.music_gain_db,
        )


def _sfx_events_for(storyboard: Storyboard, config: Config) -> tuple[SfxEvent, ...]:
    """Resolve ``Shot.sfx_cue`` against the optional local SFX library directory."""
    raw_dir = config.media.sfx_library_dir or os.environ.get("YAF_SFX_LIBRARY_DIR", "")
    if not raw_dir:
        return ()
    directory = Path(raw_dir).expanduser()
    if not directory.is_dir():
        return ()
    events: list[SfxEvent] = []
    for shot in storyboard.shots:
        cue = shot.sfx_cue.strip()
        if not cue:
            continue
        direct = Path(cue)
        if direct.suffix and direct.is_file():
            chosen: Path | None = direct
        else:
            stem = direct.stem
            extensions = (".wav", ".mp3", ".ogg", ".flac", direct.suffix)
            chosen = next(
                (directory / f"{stem}{ext}" for ext in extensions if (directory / f"{stem}{ext}").is_file()),
                None,
            )
        if chosen is None:
            continue
        events.append(SfxEvent(path=chosen, at_seconds=shot.start_seconds, gain_db=0.0))
    return tuple(events)


def build_editing_service(config: Config) -> EditingService:
    editor = get_typed(Capability.EDITOR, config.providers.editor, VideoEditor)
    music = get_typed(Capability.MUSIC, config.providers.music, MusicProvider)
    return EditingService(editor=editor, music=music, config=config)


__all__ = ["EditingService", "_sfx_events_for", "build_editing_service"]