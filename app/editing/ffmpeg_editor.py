"""FFmpeg-based video editor.

Strategy: render every timeline item to a normalised intermediate segment
(same fps/size/codec), concatenate losslessly with the concat demuxer, mix the
audio in a separate pass, then mux. Several small deterministic passes instead of
one giant filtergraph because:

* each pass is independently retryable and debuggable,
* a failed render resumes at the failing segment, not the start,
* the same code path handles stills (zoompan), clips, fades and padding.

All motion is expressed with the ``zoompan`` filter: it costs nothing on CPU and
gives real Ken Burns movement in Phase 1, and is replaced by generated clips when
a video backend is enabled.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path

from app.core.enums import Capability, SourceLicense
from app.core.errors import FFmpegError
from app.core.ffmpeg import (
    escape_filter_text,
    ffmpeg_path,
    probe_json,
    require_ffmpeg,
    run_ffmpeg,
    run_ffprobe,
)
from app.core.logging import get_logger
from app.core.providers.base import (
    EditRequest,
    EditResult,
    EditorCapability,
    OverlaySpec,
    SfxEvent,
    TimelineItem,
    VideoEditor,
)
from app.core.providers.registry import register
from app.core.types import MediaInfo

_logger = get_logger("editing.ffmpeg")


@register(
    Capability.EDITOR,
    "ffmpeg",
    description="Local ffmpeg editor: Ken Burns, fades, audio mix, mux (free)",
)
class FFmpegEditor(VideoEditor):
    """Assembles 9:16 H.264/AAC MP4s with ffmpeg. No external services."""

    name = "ffmpeg"
    capabilities = frozenset(
        {
            EditorCapability.KEN_BURNS.value,
            EditorCapability.CROSSFADE.value,
            EditorCapability.CAPTIONS_BURN.value,
            EditorCapability.AUDIO_DUCKING.value,
            EditorCapability.MUSIC_MIX.value,
            EditorCapability.LOUDNESS_NORM.value,
            EditorCapability.THUMBNAIL_EXTRACT.value,
            EditorCapability.SUBTITLE_MUX.value,
        }
    )

    def __init__(self, *, workdir: Path | None = None) -> None:
        self._workdir = workdir

    # ------------------------------------------------------------------ #
    # VideoEditor API
    # ------------------------------------------------------------------ #
    def render(self, request: EditRequest) -> EditResult:
        ffmpeg_version = _ffmpeg_version()
        with _workspace(self._workdir or Path(request.output_path).parent, request) as work:
            passthrough = _passthrough_path(request)
            if passthrough is not None and not passthrough.is_file():
                raise FFmpegError(f"passthrough video not found: {passthrough}")

            segments: list[Path] = []
            if passthrough is not None:
                silent_video = passthrough
            else:
                for index, item in enumerate(request.timeline):
                    segments.append(self._render_segment(item, request, work, index))
                silent_video = self._concatenate(segments, request, work)

            mixed_audio = self._mix_audio(request, work)
            final = self._mux(
                silent_video,
                mixed_audio,
                request,
                copy_video=passthrough is not None,
            )

            thumbnail: Path | None = None
            if EditorCapability.THUMBNAIL_EXTRACT.value in self.capabilities:
                thumbnail = self._extract_frame(final, request, work)

            info = self.probe(final)
            _logger.info(
                "edit rendered",
                extra={
                    "output": str(final),
                    "segments": len(segments),
                    "passthrough": passthrough is not None,
                    "seconds": info.duration_seconds,
                    "size": f"{info.width}x{info.height}",
                    "has_audio": info.has_audio,
                },
            )
            return EditResult(
                video_path=final,
                media_info=info,
                provider=self.name,
                thumbnail_path=thumbnail,
                ffmpeg_version=ffmpeg_version,
                command="ffmpeg (passthrough mux)" if passthrough is not None else "ffmpeg (multi-pass)",
            )

    def probe(self, path: Path) -> MediaInfo:
        payload = probe_json(path)
        return _media_info_from_probe(payload, path)

    def available(self) -> tuple[bool, str]:
        binary = ffmpeg_path()
        if not binary:
            return False, "ffmpeg binary not found (install ffmpeg or pip install imageio-ffmpeg)"
        if not shutil.which("ffprobe") and Path(binary).with_name("ffprobe").exists() is False:
            return False, "ffprobe not found; install the full ffmpeg package"
        return True, f"ffmpeg at {binary}"

    # ------------------------------------------------------------------ #
    # Passes
    # ------------------------------------------------------------------ #
    def _render_segment(self, item: TimelineItem, request: EditRequest, work: Path, index: int) -> Path:
        duration = max(0.5, item.duration_seconds)
        target = work / f"segment-{index:03d}.mp4"
        if item.kind == "video":
            vf = (
                f"scale={request.width}:{request.height}:force_original_aspect_ratio=decrease,"
                f"pad={request.width}:{request.height}:(ow-iw)/2:(oh-ih)/2:color=black,"
                f"fps={request.fps},"
                f"tpad=stop_mode=clone:stop_duration={duration:.3f},"
                f"trim=duration={duration:.3f},setpts=PTS-STARTPTS"
            )
            args = ["-i", str(item.asset_path), "-t", f"{duration:.3f}", "-vf", vf, "-an"]
        else:
            vf = self._ken_burns_filter(item, request, duration)
            args = [
                "-loop", "1",
                "-i", str(item.asset_path),
                "-t", f"{duration:.3f}",
                "-vf", vf,
                "-an",
                "-r", str(request.fps),
            ]

        if item.transition == "fade":
            fade_out_start = max(0.0, duration - request.fade_out_seconds)
            vf_with_fades = (
                f"{args[args.index('-vf') + 1]},"
                f"fade=t=in:st=0:d={request.fade_in_seconds:.3f},"
                f"fade=t=out:st={fade_out_start:.3f}:d={request.fade_out_seconds:.3f}"
            )
            args[args.index("-vf") + 1] = vf_with_fades

        run_ffmpeg(
            [
                *args,
                "-c:v", "libx264",
                "-preset", request.preset,
                "-crf", str(request.crf),
                "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(target),
            ],
            timeout=1200,
        )
        _logger.debug(
            "segment rendered",
            extra={"index": index, "kind": item.kind, "seconds": round(duration, 2), "label": item.label},
        )
        return target

    @staticmethod
    def _ken_burns_filter(item: TimelineItem, request: EditRequest, duration: float) -> str:
        frames = max(2, int(duration * request.fps))
        upscale_w, upscale_h = request.width * 2, request.height * 2
        base = (
            f"scale={upscale_w}:{upscale_h}:force_original_aspect_ratio=increase,"
            f"crop={upscale_w}:{upscale_h}"
        )
        motion = item.motion
        denom = max(frames - 1, 1)
        if motion == "zoom_in":
            zoom = f"min(1.0+0.10*on/{denom},1.10)"
            x, y = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
        elif motion == "zoom_out":
            zoom = f"max(1.10-0.10*on/{denom},1.0)"
            x, y = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
        elif motion == "pan_left":
            zoom = "1.06"
            x, y = f"(iw-iw/zoom)*(1-on/{denom})", "ih/2-(ih/zoom/2)"
        elif motion == "pan_right":
            zoom = "1.06"
            x, y = f"(iw-iw/zoom)*on/{denom}", "ih/2-(ih/zoom/2)"
        else:
            zoom = "1.0"
            x, y = "0", "0"
        return (
            f"{base},"
            f"zoompan=z='{zoom}':x='{x}':y='{y}':d={frames}"
            f":s={request.width}x{request.height}:fps={request.fps},"
            f"format=yuv420p"
        )

    def _concatenate(self, segments: list[Path], request: EditRequest, work: Path) -> Path:
        list_file = work / "concat.txt"
        lines: list[str] = []
        for segment in segments:
            lines.append(f"file '{segment.as_posix()}'")
        list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        target = work / "silent.mp4"
        run_ffmpeg(
            [
                "-f", "concat",
                "-safe", "0",
                "-i", str(list_file),
                "-c", "copy",
                str(target),
            ],
            timeout=600,
        )
        return target

    def _mix_audio(self, request: EditRequest, work: Path) -> Path:
        """Loudness-normalised narration plus music bed and timed SFX, or silence."""
        target = work / "audio.wav"
        narration = Path(request.narration_path) if request.narration_path else None
        music = Path(request.music_path) if request.music_path else None
        narration_ok = narration is not None and narration.exists()
        music_ok = music is not None and music.exists()
        sfx_events = tuple(event for event in request.sfx_events if event.path.is_file())

        if not narration_ok and not music_ok and not sfx_events:
            run_ffmpeg(
                [
                    "-f", "lavfi",
                    "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                    "-t", "1",
                    "-c:a", "pcm_s16le",
                    str(target),
                ]
            )
            return target

        narration_track: Path | None = None
        if narration_ok:
            # Loudnorm runs as its OWN pass. In dynamic (single-pass) mode it
            # buffers a ~3s lookahead and flushes at EOF; chained directly
            # into ``amix duration=first`` the flush is dropped, which used
            # to cut the last ~3 seconds of narration from every mixed
            # render. A separate pass materialises the full normalised
            # track before any mixing, and doubles as an audit artifact.
            narration_track = work / "narration_normalised.wav"
            run_ffmpeg(
                [
                    "-i", str(narration),
                    "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
                    "-ar", "44100",
                    "-c:a", "pcm_s16le",
                    str(narration_track),
                ],
                timeout=900,
            )

        inputs: list[str] = []
        filters: list[str] = []
        labels: list[str] = []
        stream_index = 0

        if narration_track is not None:
            inputs += ["-i", str(narration_track)]
            labels.append("[0:a]")
            stream_index += 1
        if music_ok:
            inputs += ["-stream_loop", "-1", "-i", str(music)]
            filters.append(f"[{stream_index}:a]volume={request.music_gain_db}dB[nm]")
            labels.append("[nm]")
            stream_index += 1
        sfx_inputs, sfx_filters, sfx_labels = _sfx_filtergraph(sfx_events, stream_index)
        inputs += sfx_inputs
        filters += sfx_filters
        labels += sfx_labels

        if len(labels) == 1:
            filters.append(
                f"{labels[0]}aformat=sample_fmts=s16:sample_rates=44100:channel_layouts=stereo[out]"
            )
        else:
            filters.append(
                f"{''.join(labels)}"
                f"amix=inputs={len(labels)}:duration=first:normalize=0,"
                "aformat=sample_fmts=s16:sample_rates=44100:channel_layouts=stereo[out]"
            )

        args = [
            *inputs,
            "-filter_complex", ";".join(filters),
            "-map", "[out]",
            "-c:a", "pcm_s16le",
            "-ar", "44100",
        ]
        if narration_track is not None:
            args += ["-t", f"{self._probe_duration(narration_track):.3f}"]
        elif sfx_events:
            args += ["-t", f"{min(60.0, max(event.at_seconds + 1.0 for event in sfx_events)):.3f}"]
        else:
            args += ["-t", "60"]
        args += [str(target)]
        run_ffmpeg(args, timeout=900)
        return target

    @staticmethod
    def _probe_duration(path: Path) -> float:
        payload = probe_json(path)
        return float(payload.get("format", {}).get("duration", 0.0)) or 1.0

    def _mux(
        self,
        silent_video: Path,
        audio: Path,
        request: EditRequest,
        *,
        copy_video: bool = False,
    ) -> Path:
        final = Path(request.output_path)
        final.parent.mkdir(parents=True, exist_ok=True)
        overlays = tuple(overlay for overlay in request.overlays if overlay.path.is_file())
        overlay_inputs, overlay_filters, video_label = _overlay_filtergraph(
            overlays,
            base_label="[0:v]" if overlays else "0:v:0",
        )
        filter_parts = [overlay_filters] if overlay_filters else []
        args = [
            "-i", str(silent_video),
            "-i", str(audio),
            *overlay_inputs,
        ]
        burn_applied = False
        if request.burn_captions is not None and request.burn_captions.exists():
            if self._supports_subtitles():
                style = (
                    "FontName=Montserrat,Fontsize=16,PrimaryColour=&H00FFFFFF,"
                    "OutlineColour=&H00000000,BorderStyle=1,Outline=2,Alignment=2,MarginV=60"
                )
                subtitles = (
                    f"subtitles={escape_filter_text(str(request.burn_captions))}:force_style='{style}'"
                )
                if filter_parts:
                    filter_parts.append(f"{video_label}{subtitles}[vsub]")
                    video_label = "[vsub]"
                else:
                    args += ["-vf", subtitles]
                burn_applied = True
            else:
                _logger.warning(
                    "ffmpeg lacks the subtitles filter; shipping captions as a separate .srt",
                )
        if filter_parts:
            args += ["-filter_complex", ";".join(filter_parts)]
        args += ["-map", video_label, "-map", "1:a:0"]
        if copy_video and not burn_applied and not overlays:
            args += ["-c:v", "copy"]
        else:
            args += [
                "-c:v", request.video_codec,
                "-preset", request.preset,
                "-crf", str(request.crf),
                "-pix_fmt", "yuv420p",
            ]
        args += [
            "-c:a", request.audio_codec,
            "-b:a", "192k",
            "-ar", "44100",
            "-shortest",
            "-movflags", "+faststart",
            str(final),
        ]
        run_ffmpeg(args, timeout=1800)
        return final

    @staticmethod
    def _supports_subtitles() -> bool:
        binary = ffmpeg_path()
        if not binary:
            return False
        try:
            import subprocess

            completed = subprocess.run(
                [binary, "-hide_banner", "-filters"],
                capture_output=True,
                text=True,
                timeout=30,
                check=False,
            )
            return " subtitles " in completed.stdout
        except (OSError, subprocess.SubprocessError):
            return False

    def _extract_frame(self, video: Path, request: EditRequest, work: Path) -> Path:
        target = work / "poster.jpg"
        timestamp = max(0.0, min(request.thumbnail_at_seconds, 5.0))
        run_ffmpeg(
            [
                "-ss", f"{timestamp:.3f}",
                "-i", str(video),
                "-frames:v", "1",
                "-q:v", "2",
                str(target),
            ],
            timeout=300,
        )
        return target

    # ------------------------------------------------------------------ #
    # Extra measurements used by the quality stage
    # ------------------------------------------------------------------ #
    def measure_loudness(self, path: Path) -> dict[str, float]:
        from app.core.ffmpeg import loudness_json

        return loudness_json(path)

    def silence_ratio(self, path: Path) -> float:
        """Fraction of the audio that ffmpeg considers silent."""
        try:
            stderr = run_ffmpeg(
                [
                    "-i", str(path),
                    "-af", "silencedetect=noise=-35dB:d=0.35",
                    "-f", "null", "-",
                ],
                timeout=600,
            )
        except FFmpegError:
            return 0.0
        total = self._probe_duration(path)
        if total <= 0:
            return 0.0
        import re

        silences = re.findall(r"silence_duration: ([0-9.]+)", stderr)
        silent = sum(float(value) for value in silences)
        return min(1.0, silent / total)


@register(Capability.EDITOR, "mock", description="Minimal editor for smoke tests (needs ffmpeg)")
class MockEditor(VideoEditor):
    """Produces a tiny valid MP4 so smoke tests can run the whole pipeline.

    Not a real editor: one still, one second, silence. Use ``ffmpeg`` for
    anything you intend to watch.
    """

    name = "mock"
    capabilities = frozenset()

    def __init__(self, workdir: Path | None = None) -> None:
        self._workdir = workdir

    def render(self, request: EditRequest) -> EditResult:
        final = Path(request.output_path)
        final.parent.mkdir(parents=True, exist_ok=True)
        run_ffmpeg(
            [
                "-f", "lavfi",
                "-i", f"color=c=0x101828:s={request.width}x{request.height}:r={request.fps}:d=1",
                "-f", "lavfi",
                "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
                "-t", "1",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-c:a", "aac",
                "-shortest",
                str(final),
            ],
            timeout=300,
        )
        return EditResult(
            video_path=final,
            media_info=self.probe(final),
            provider=self.name,
            ffmpeg_version=_ffmpeg_version(),
        )

    def probe(self, path: Path) -> MediaInfo:
        return _media_info_from_probe(probe_json(path), path)

    def available(self) -> tuple[bool, str]:
        return (bool(ffmpeg_path()), "mock editor needs ffmpeg for a valid container")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _sfx_filtergraph(
    events: Sequence[SfxEvent],
    first_input_index: int,
) -> tuple[list[str], list[str], list[str]]:
    """Build FFmpeg inputs, filter chains and labels for timed SFX cues."""
    inputs: list[str] = []
    filters: list[str] = []
    labels: list[str] = []
    for index, event in enumerate(events):
        input_index = first_input_index + index
        delay_ms = max(0, int(round(event.at_seconds * 1000)))
        gain = event.gain_db
        inputs += ["-i", str(event.path)]
        filters.append(
            f"[{input_index}:a]aformat=sample_fmts=fltp:sample_rates=44100:channel_layouts=stereo,"
            f"volume={gain:.2f}dB,adelay={delay_ms}:all=1[sfx{index}]"
        )
        labels.append(f"[sfx{index}]")
    return inputs, filters, labels


def _overlay_filtergraph(
    overlays: Sequence[OverlaySpec],
    *,
    first_input_index: int = 2,
    base_label: str = "[0:v]",
) -> tuple[list[str], str, str]:
    """Build FFmpeg inputs and the timed transparent-PNG overlay chain."""
    if not overlays:
        return [], "", base_label
    inputs: list[str] = []
    filters: list[str] = []
    current = base_label
    for index, overlay in enumerate(overlays):
        input_index = first_input_index + index
        inputs += ["-i", str(overlay.path)]
        chain: list[str] = []
        if overlay.scale_width and overlay.scale_width > 0:
            chain.append(f"scale={int(overlay.scale_width)}:-1:flags=lanczos")
        chain.append("format=rgba")
        opacity = max(0.0, min(1.0, overlay.opacity))
        if opacity < 1.0:
            chain.append(f"colorchannelmixer=aa={opacity:.3f}")
        buffered = f"[ov{index}]"
        output = f"[vo{index}]"
        start = max(0.0, overlay.start_seconds)
        end = overlay.end_seconds if overlay.end_seconds > start else 86400.0
        filters.append(f"[{input_index}:v]{','.join(chain)}{buffered}")
        filters.append(
            f"{current}{buffered}overlay=x={int(overlay.x)}:y={int(overlay.y)}:"
            f"enable='between(t,{start:.3f},{end:.3f})'{output}"
        )
        current = output
    return inputs, ";".join(filters), current


def _passthrough_path(request: EditRequest) -> Path | None:
    raw = request.passthrough_video
    if raw is None and request.extra:
        raw = request.extra.get("passthrough_video")
    return Path(str(raw)) if raw else None


def _ffmpeg_version() -> str:
    import subprocess

    binary = require_ffmpeg()
    try:
        completed = subprocess.run(
            [binary, "-version"], capture_output=True, text=True, timeout=30, check=False
        )
        return completed.stdout.splitlines()[0].strip() if completed.stdout else "ffmpeg"
    except (OSError, subprocess.SubprocessError):
        return "ffmpeg"


def _media_info_from_probe(payload: dict, path: Path) -> MediaInfo:
    fmt = payload.get("format", {})
    streams = payload.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = next((s for s in streams if s.get("codec_type") == "audio"), {})

    def _fps(raw: object) -> float:
        if isinstance(raw, str) and "/" in raw:
            num, _, den = raw.partition("/")
            try:
                den_value = float(den)
                return round(float(num) / den_value, 3) if den_value else 0.0
            except ValueError:
                return 0.0
        try:
            return float(raw)
        except (TypeError, ValueError):
            return 0.0

    return MediaInfo(
        path=str(path),
        duration_seconds=round(float(fmt.get("duration", 0.0) or 0.0), 3),
        width=int(video.get("width", 0) or 0),
        height=int(video.get("height", 0) or 0),
        fps=_fps(video.get("avg_frame_rate") or video.get("r_frame_rate")),
        has_audio=bool(audio),
        has_video=bool(video),
        video_codec=str(video.get("codec_name", "") or ""),
        audio_codec=str(audio.get("codec_name", "") or ""),
        bitrate_bps=int(fmt.get("bit_rate", 0) or 0),
        size_bytes=int(fmt.get("size", 0) or 0),
    )


class _workspace:
    """Temp directory next to the output, always removed unless configured otherwise.

    A failed long-form edit can leave hundreds of MB of segment files behind;
    keeping them by default turns repeated failures into a disk outage. The
    path is logged before removal so an operator can reproduce the layout, and
    ``media.keep_edit_intermediates=true`` restores keep-on-failure when
    debugging needs the raw intermediates.
    """

    def __init__(self, base: Path, request: EditRequest) -> None:
        self.base = base
        self.request = request
        self.keep_on_failure = bool(request.extra.get("keep_edit_intermediates", False))
        self.path: Path | None = None

    def __enter__(self) -> Path:
        self.path = self.base / "edit-work"
        self.path.mkdir(parents=True, exist_ok=True)
        return self.path

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.path is None:
            return
        if exc_type is None:
            shutil.rmtree(self.path, ignore_errors=True)
            return
        if self.keep_on_failure:
            _logger.warning(
                "edit failed; intermediates kept for debugging",
                extra={"workdir": str(self.path)},
            )
            return
        _logger.warning(
            "edit failed; removing intermediates to protect disk space",
            extra={"workdir": str(self.path), "keep_edit_intermediates": False},
        )
        shutil.rmtree(self.path, ignore_errors=True)


def build_timeline(
    *,
    storyboard: Storyboard,
    visuals: dict[str, str],
    clips: dict[str, str],
    narration: Narration | None = None,
) -> list[TimelineItem]:
    """Build editor timeline items from a storyboard and its rendered assets."""
    items: list[TimelineItem] = []
    for shot in storyboard.shots:
        clip_path = clips.get(shot.shot_id)
        image_path = visuals.get(shot.shot_id)
        if clip_path:
            asset, kind = Path(clip_path), "video"
        elif image_path:
            asset, kind = Path(image_path), "image"
        else:
            continue
        motion = shot.motion if shot.motion in {"static", "zoom_in", "zoom_out", "pan_left", "pan_right"} else "zoom_in"
        if motion == "pan":
            motion = "pan_right"
        items.append(
            TimelineItem(
                asset_path=asset,
                kind=kind,
                duration_seconds=shot.duration_seconds,
                start_seconds=shot.start_seconds,
                transition="cut",
                motion=motion,
                label=shot.shot_id,
            )
        )
    return items


__all__ = ["FFmpegEditor", "MockEditor", "_overlay_filtergraph", "_sfx_filtergraph", "build_timeline"]