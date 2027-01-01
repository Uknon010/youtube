"""Artifact-level probes backing the hardened QA gate.

All measurements come from the *final rendered file* via ffprobe/ffmpeg, never
from pipeline assumptions. Failures are represented as structured data so the
quality runner can turn them into explicit blocker reasons in quality_report.json.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from app.core.ffmpeg import loudness_json, probe_json, run_ffmpeg, run_ffmpeg_raw

_BLACK_RE = re.compile(
    r"black_start:\s*([0-9.]+)\s+black_end:\s*([0-9.]+)\s+black_duration:\s*([0-9.]+)"
)
_FREEZE_START_RE = re.compile(r"freeze_start:\s*([0-9.]+)")
_FREEZE_END_RE = re.compile(r"freeze_end:\s*([0-9.]+)")
_FREEZE_DURATION_RE = re.compile(r"freeze_duration:\s*([0-9.]+)")


@dataclass(frozen=True, slots=True)
class StreamProbe:
    width: int
    height: int
    video_codec: str
    audio_codec: str
    bitrate_bps: int
    video_bitrate_bps: int
    video_duration_seconds: float
    audio_duration_seconds: float
    duration_delta_seconds: float
    has_video: bool
    has_audio: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "width": self.width,
            "height": self.height,
            "video_codec": self.video_codec,
            "audio_codec": self.audio_codec,
            "bitrate_bps": self.bitrate_bps,
            "video_bitrate_bps": self.video_bitrate_bps,
            "video_duration_seconds": round(self.video_duration_seconds, 3),
            "audio_duration_seconds": round(self.audio_duration_seconds, 3),
            "duration_delta_seconds": round(self.duration_delta_seconds, 3),
            "has_video": self.has_video,
            "has_audio": self.has_audio,
        }


@dataclass(frozen=True, slots=True)
class GlitchFrame:
    index: int
    seconds: float
    kind: str
    score: float

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "seconds": round(self.seconds, 3),
            "kind": self.kind,
            "score": round(self.score, 3),
        }


@dataclass(frozen=True, slots=True)
class DefectProbe:
    black_durations: tuple[float, ...]
    freeze_durations: tuple[float, ...]
    integrated_lufs: float | None
    true_peak_db: float | None
    glitch_frames: tuple[GlitchFrame, ...] = ()

    @property
    def max_black_seconds(self) -> float:
        return max(self.black_durations, default=0.0)

    @property
    def max_freeze_seconds(self) -> float:
        return max(self.freeze_durations, default=0.0)

    def to_dict(self) -> dict[str, object]:
        return {
            "black_durations": [round(value, 3) for value in self.black_durations],
            "freeze_durations": [round(value, 3) for value in self.freeze_durations],
            "integrated_lufs": self.integrated_lufs,
            "true_peak_db": self.true_peak_db,
            "glitch_frames": [frame.to_dict() for frame in self.glitch_frames],
        }


@dataclass(frozen=True, slots=True)
class ArtifactAnalysis:
    streams: StreamProbe
    defects: DefectProbe

    def to_dict(self) -> dict[str, object]:
        return {"streams": self.streams.to_dict(), "defects": self.defects.to_dict()}


def _float(value: object, default: float = 0.0) -> float:
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return result if result == result and abs(result) != float("inf") else default


def _int(value: object, default: int = 0) -> int:
    return int(_float(value, default))


def _stream_duration(stream: dict, fallback: float) -> float:
    raw = _float(stream.get("duration"), 0.0)
    if raw > 0:
        return raw
    time_base = stream.get("time_base")
    duration_ts = stream.get("duration_ts")
    if isinstance(time_base, str) and "/" in time_base and duration_ts:
        num, _, den = time_base.partition("/")
        denom = _float(den, 0.0)
        if denom:
            return _float(duration_ts) * (_float(num) / denom)
    return fallback


def probe_streams(path: Path) -> StreamProbe:
    """Read exact dimensions, codecs, bitrates and A/V durations via ffprobe."""
    payload: dict = probe_json(path)
    raw_format = payload.get("format")
    raw_streams = payload.get("streams")
    fmt: dict = raw_format if isinstance(raw_format, dict) else {}
    streams: list = raw_streams if isinstance(raw_streams, list) else []
    videos = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"]
    audios = [s for s in streams if isinstance(s, dict) and s.get("codec_type") == "audio"]
    video = videos[0] if videos else {}
    audio = audios[0] if audios else {}
    fallback = _float(fmt.get("duration"), 0.0)
    video_duration = _stream_duration(video, fallback)
    audio_duration = _stream_duration(audio, fallback)
    return StreamProbe(
        width=_int(video.get("width")),
        height=_int(video.get("height")),
        video_codec=str(video.get("codec_name", "") or ""),
        audio_codec=str(audio.get("codec_name", "") or ""),
        bitrate_bps=_int(fmt.get("bit_rate")),
        video_bitrate_bps=_int(video.get("bit_rate")),
        video_duration_seconds=video_duration,
        audio_duration_seconds=audio_duration,
        duration_delta_seconds=abs(video_duration - audio_duration),
        has_video=bool(video),
        has_audio=bool(audio),
    )


def parse_black_spans(stderr: str) -> list[tuple[float, float, float]]:
    """Parse ``blackdetect`` log lines into ``(start, end, duration)`` triples."""
    return [
        (float(start), float(end), float(duration))
        for start, end, duration in _BLACK_RE.findall(stderr)
    ]


def parse_freeze_spans(stderr: str, *, total_seconds: float = 0.0) -> list[tuple[float, float, float]]:
    """Parse ``freezedetect`` log lines, including a freeze running to EOF."""
    spans: list[tuple[float, float, float]] = []
    open_start: float | None = None
    end_events = set(_FREEZE_END_RE.findall(stderr))
    duration_events = set(_FREEZE_DURATION_RE.findall(stderr))
    for line in stderr.splitlines():
        start_match = _FREEZE_START_RE.search(line)
        if start_match:
            open_start = float(start_match.group(1))
            continue
        if open_start is None:
            continue
        end_match = _FREEZE_END_RE.search(line)
        if end_match:
            end = float(end_match.group(1))
            spans.append((open_start, end, max(0.0, end - open_start)))
            open_start = None
            continue
        duration_match = _FREEZE_DURATION_RE.search(line)
        if duration_match:
            duration = float(duration_match.group(1))
            spans.append((open_start, open_start + duration, duration))
            open_start = None
    if open_start is not None and total_seconds > open_start:
        spans.append((open_start, total_seconds, total_seconds - open_start))
    elif open_start is not None and not end_events and not duration_events and total_seconds <= 0:
        spans.append((open_start, open_start, 0.0))
    return spans


def detect_visual_defects(
    path: Path,
    *,
    black_min_seconds: float = 0.3,
    freeze_min_seconds: float = 2.0,
    total_seconds: float = 0.0,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Run combined ``blackdetect`` and ``freezedetect`` over the video stream."""
    stderr = run_ffmpeg(
        [
            "-i", str(path),
            "-vf", f"blackdetect=d={black_min_seconds}:pix_th=0.10,freezedetect=n=0.001:d={freeze_min_seconds}",
            "-an",
            "-f", "null", "-",
        ],
        timeout=900,
    )
    blacks = tuple(duration for _, _, duration in parse_black_spans(stderr))
    freezes = tuple(
        duration for _, _, duration in parse_freeze_spans(stderr, total_seconds=total_seconds)
    )
    return blacks, freezes


def detect_glitch_frames(
    path: Path,
    *,
    fps: float | None = None,
    width: int = 54,
    height: int = 96,
) -> tuple[GlitchFrame, ...]:
    """Detect 1-frame black flashes and 1-frame visual spikes at low resolution.

    A spike at frame i has ``m = min(d(i, i-1), d(i, i+1)) > 3`` and
    ``m > 1.6 * d(i-1, i+1)``, i.e. frame i deviates strongly from *both*
    neighbours while the neighbours resemble each other.
    """
    import numpy as np

    raw = run_ffmpeg_raw(
        [
            "-i", str(path),
            "-an",
            "-vf", f"scale={width}:{height}:flags=area",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "pipe:1",
        ],
        timeout=900,
    )
    frame_size = width * height * 3
    count = len(raw) // frame_size
    if count < 3:
        return ()
    frames = np.frombuffer(raw[: count * frame_size], dtype=np.uint8).reshape(
        count, height, width, 3
    ).astype(np.float32)
    means = frames.mean(axis=(1, 2, 3))
    rate = fps or _video_fps(path)
    results: list[GlitchFrame] = []
    for index in range(count):
        if means[index] < 8.0:
            results.append(GlitchFrame(index, index / rate, "black_flash", float(means[index])))
        if 0 < index < count - 1:
            d_prev = float(np.abs(frames[index] - frames[index - 1]).mean())
            d_next = float(np.abs(frames[index] - frames[index + 1]).mean())
            d_skip = float(np.abs(frames[index - 1] - frames[index + 1]).mean())
            m = min(d_prev, d_next)
            if m > 3.0 and m > 1.6 * d_skip:
                results.append(GlitchFrame(index, index / rate, "visual_spike", m))
    return tuple(results)


def _video_fps(path: Path) -> float:
    payload = probe_json(path)
    streams = payload.get("streams") or []
    video = next((s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"), {})
    raw = str(video.get("avg_frame_rate") or video.get("r_frame_rate") or "30/1")
    if "/" in raw:
        num, _, den = raw.partition("/")
        denom = _float(den, 1.0)
        return _float(num, 30.0) / denom if denom else 30.0
    return _float(raw, 30.0) or 30.0


def measure_loudness(path: Path) -> dict[str, float]:
    """Integrated LUFS and true peak (dBTP) from ffmpeg's ``ebur128`` summary."""
    return loudness_json(path)


def analyze_video(
    path: Path,
    *,
    black_min_seconds: float = 0.3,
    freeze_min_seconds: float = 2.0,
) -> ArtifactAnalysis:
    """Run the full artifact probe suite on one MP4."""
    streams = probe_streams(path)
    blacks, freezes = detect_visual_defects(
        path,
        black_min_seconds=black_min_seconds,
        freeze_min_seconds=freeze_min_seconds,
        total_seconds=streams.video_duration_seconds,
    )
    loudness = measure_loudness(path)
    glitches = detect_glitch_frames(path)
    return ArtifactAnalysis(
        streams=streams,
        defects=DefectProbe(
            black_durations=blacks,
            freeze_durations=freezes,
            integrated_lufs=loudness.get("integrated_lufs"),
            true_peak_db=loudness.get("true_peak_db"),
            glitch_frames=glitches,
        ),
    )


__all__ = [
    "ArtifactAnalysis",
    "DefectProbe",
    "GlitchFrame",
    "StreamProbe",
    "analyze_video",
    "detect_glitch_frames",
    "detect_visual_defects",
    "measure_loudness",
    "parse_black_spans",
    "parse_freeze_spans",
    "probe_streams",
]
