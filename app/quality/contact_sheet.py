"""Visual QA contact sheet: labeled start/mid/end frames for every shot.

Each shot contributes three 270x480 tiles (start, mid, end) with a Shorts
safe-zone guide so typography collisions and reserved-area intrusions can be
caught by eye as well as by the automated safe-zone validator.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.core.ffmpeg import probe_json, run_ffmpeg_raw
from app.core.types import Shot
from app.quality.safe_zone import (
    BOTTOM_RESERVE_RATIO,
    LEFT_MARGIN_RATIO,
    RIGHT_RESERVE_RATIO,
    TOP_RESERVE_RATIO,
)

_TILE_WIDTH = 270
_TILE_HEIGHT = 480
_PADDING = 12
_HEADER = 44
_LABEL_HEIGHT = 34
_FONT_PATHS = (
    Path(__file__).resolve().parents[1] / "video_generation" / "templates" / "fonts" / "Inter-SemiBold.otf",
    Path("/usr/share/fonts/opentype/inter/Inter-SemiBold.otf"),
)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _FONT_PATHS:
        if candidate.is_file():
            try:
                return ImageFont.truetype(str(candidate), size)
            except OSError:
                continue
    return ImageFont.load_default()


def _video_fps(video_path: Path) -> float:
    payload = probe_json(video_path)
    streams = payload.get("streams") or []
    video = next((s for s in streams if isinstance(s, dict) and s.get("codec_type") == "video"), {})
    raw = str(video.get("avg_frame_rate") or video.get("r_frame_rate") or "30/1")
    if "/" in raw:
        num, _, den = raw.partition("/")
        try:
            return float(num) / max(1.0, float(den))
        except ValueError:
            return 30.0
    try:
        return float(raw) or 30.0
    except ValueError:
        return 30.0


def _extract_frames(
    video_path: Path,
    timestamps: Sequence[float],
    width: int,
    height: int,
) -> list[Image.Image]:
    """Decode once with a ``select`` filter and split the raw RGB stream."""
    fps = _video_fps(video_path)
    indices = sorted({max(0, int(round(ts * fps))) for ts in timestamps})
    expression = "+".join(f"eq(n\\,{index})" for index in indices)
    raw = run_ffmpeg_raw(
        [
            "-i", str(video_path),
            "-vf", f"select='{expression}',scale={width}:{height}:flags=lanczos",
            "-vsync", "0",
            "-an",
            "-f", "rawvideo",
            "-pix_fmt", "rgb24",
            "pipe:1",
        ],
        timeout=600,
    )
    frame_size = width * height * 3
    count = len(raw) // frame_size
    frames = [
        Image.frombytes("RGB", (width, height), raw[pos : pos + frame_size])
        for pos in range(0, count * frame_size, frame_size)
    ]
    if len(frames) != len(indices):
        raise ValueError(f"expected {len(indices)} frames, decoded {len(frames)} from {video_path}")
    index_to_frame = dict(zip(indices, frames, strict=True))
    return [index_to_frame[max(0, int(round(ts * fps)))] for ts in timestamps]


def _draw_guide(draw: ImageDraw.ImageDraw, width: int, height: int) -> None:
    left = round(width * LEFT_MARGIN_RATIO)
    top = round(height * TOP_RESERVE_RATIO)
    right = round(width * (1.0 - RIGHT_RESERVE_RATIO))
    bottom = round(height * (1.0 - BOTTOM_RESERVE_RATIO))
    draw.rectangle((left, top, right, bottom), outline=(56, 189, 248), width=2)
    draw.line((left, top, left + 20, top), fill=(244, 114, 182), width=3)


def generate_contact_sheet(
    video_path: Path,
    shots: Sequence[Shot],
    output_path: Path,
    *,
    guide: bool = True,
    tile_width: int = _TILE_WIDTH,
    tile_height: int = _TILE_HEIGHT,
    columns: int = 3,
) -> Path:
    """Extract start/mid/end frames per shot into one labeled JPEG sheet."""
    video_path = Path(video_path)
    output_path = Path(output_path)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    if not shots:
        raise ValueError("no shots to build a contact sheet")
    columns = max(1, columns)
    label_font = _font(14)
    title_font = _font(18)
    requests: list[tuple[str, float]] = []
    for shot in shots:
        duration = max(0.1, shot.duration_seconds)
        for tag, fraction in (("start", 0.05), ("mid", 0.50), ("end", 0.90)):
            requests.append((f"{shot.shot_id} {shot.beat_label} | {tag}", shot.start_seconds + duration * fraction))
    frames = _extract_frames(video_path, [ts for _, ts in requests], tile_width, tile_height)
    tiles: list[tuple[str, Image.Image]] = []
    for (label, timestamp), frame in zip(requests, frames, strict=True):
        draw = ImageDraw.Draw(frame, "RGBA")
        draw.rectangle((0, 0, tile_width, _LABEL_HEIGHT), fill=(7, 13, 26, 220))
        draw.text(
            (8, 8),
            f"{label} {timestamp:.1f}s",
            fill=(248, 250, 252, 255),
            font=label_font,
        )
        if guide:
            _draw_guide(draw, tile_width, tile_height)
        tiles.append((label.replace(" | ", "-"), frame))

    rows = (len(tiles) + columns - 1) // columns
    sheet_width = columns * tile_width + (columns + 1) * _PADDING
    sheet_height = _HEADER + rows * (tile_height + _PADDING) + _PADDING
    sheet = Image.new("RGB", (sheet_width, sheet_height), (11, 18, 32))
    draw = ImageDraw.Draw(sheet)
    draw.text(
        (_PADDING, 12),
        f"Phase G visual QA - {video_path.name} ({len(shots)} shots, start / mid / end)",
        fill=(226, 232, 240),
        font=title_font,
    )
    for index, (_, tile) in enumerate(tiles):
        row, col = divmod(index, columns)
        x = _PADDING + col * (tile_width + _PADDING)
        y = _HEADER + row * (tile_height + _PADDING)
        sheet.paste(tile, (x, y))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output_path, format="JPEG", quality=92)
    return output_path


__all__ = ["generate_contact_sheet"]
