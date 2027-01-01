"""Local HyperFrames code-rendering backend.

Turns a :class:`~app.core.types.Storyboard` plus its visual/audio assets into a
self-contained HyperFrames HTML project and renders it with the local CLI. No
GPU, no model weights, no paid API: the composition is deterministic HTML + GSAP
timelines driven by the storyboard's exact shot timings.
"""

from __future__ import annotations

import html
import json
import os
import re
import shutil
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.core.enums import SourceLicense
from app.core.errors import ProviderDisabledError, ProviderError
from app.core.ffmpeg import probe_json
from app.core.logging import get_logger
from app.core.paths import PROJECT_ROOT
from app.core.providers.base import VideoClipResult
from app.core.types import CaptionSet, Narration, Shot, Storyboard
from app.quality.safe_zone import (
    DEFAULT_STYLE,
    VALID_STYLES,
    SafeZoneBox,
    overlay_boxes_from_manifest,
    portrait_layout,
)

_logger = get_logger("video_generation.hyperframes")

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
MINIMUM_NODE = (22, 19, 0)
BINARY_ENV_VARS = ("YAF_HYPERFRAMES_BINARY", "HYPERFRAMES_BINARY")
GSAP_ENV_VARS = ("YAF_HYPERFRAMES_GSAP_BUNDLE", "HYPERFRAMES_GSAP_BUNDLE")
STYLE_ENV_VAR = "YAF_VIDEO_TEMPLATE_STYLE"


@dataclass(frozen=True, slots=True)
class SceneSpec:
    composition_id: str
    shot_id: str
    start_seconds: float
    duration_seconds: float
    beat_label: str
    headline: str
    caption: str
    motion: str
    visual_path: Path | None
    accent: str
    accent_2: str
    surface: str
    headline_size: int
    eyebrow_size: int

    def to_dict(self) -> dict[str, object]:
        return {
            "composition_id": self.composition_id,
            "shot_id": self.shot_id,
            "start_seconds": self.start_seconds,
            "duration_seconds": self.duration_seconds,
            "beat_label": self.beat_label,
            "headline": self.headline,
            "caption": self.caption,
            "motion": self.motion,
            "visual_path": str(self.visual_path) if self.visual_path else None,
            "accent": self.accent,
            "accent_2": self.accent_2,
            "surface": self.surface,
            "headline_size": self.headline_size,
            "eyebrow_size": self.eyebrow_size,
        }


@dataclass(frozen=True, slots=True)
class CaptionSpec:
    element_id: str
    start_seconds: float
    duration_seconds: float
    text: str
    font_size: int
    words: tuple[tuple[str, float, float], ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "element_id": self.element_id,
            "start_seconds": self.start_seconds,
            "duration_seconds": self.duration_seconds,
            "text": self.text,
            "font_size": self.font_size,
            "words": [[word, start, end] for word, start, end in self.words],
        }


@dataclass(frozen=True, slots=True)
class AudioSpec:
    element_id: str
    path: Path
    start_seconds: float
    duration_seconds: float
    volume: float
    track_index: int

    def to_dict(self) -> dict[str, object]:
        return {
            "element_id": self.element_id,
            "path": str(self.path),
            "start_seconds": self.start_seconds,
            "duration_seconds": self.duration_seconds,
            "volume": self.volume,
            "track_index": self.track_index,
        }


@dataclass(frozen=True, slots=True)
class HyperFramesManifest:
    storyboard: Storyboard
    scenes: tuple[SceneSpec, ...]
    captions: tuple[CaptionSpec, ...]
    audio: tuple[AudioSpec, ...] = ()
    width: int = 1080
    height: int = 1920
    fps: int = 30
    duration_seconds: float = 0.0
    palette: tuple[str, ...] = ("#0F172A", "#38BDF8", "#F472B6")
    style: str = DEFAULT_STYLE

    def to_dict(self) -> dict[str, object]:
        return {
            "storyboard": self.storyboard.to_dict(),
            "scenes": [scene.to_dict() for scene in self.scenes],
            "captions": [caption.to_dict() for caption in self.captions],
            "audio": [track.to_dict() for track in self.audio],
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "duration_seconds": self.duration_seconds,
            "palette": list(self.palette),
            "style": self.style,
        }


@dataclass(frozen=True, slots=True)
class HyperFramesProject:
    directory: Path
    index_path: Path
    manifest_path: Path
    manifest: HyperFramesManifest


def _version_tuple(text: str) -> tuple[int, int, int]:
    numbers = [int(part) for part in re.findall(r"\d+", text)]
    while len(numbers) < 3:
        numbers.append(0)
    return (numbers[0], numbers[1], numbers[2])


def _node_version(node: Path | None) -> tuple[int, int, int]:
    candidate = node if node and node.is_file() else None
    if candidate is None:
        found = shutil.which("node")
        candidate = Path(found) if found else None
    if candidate is None:
        return (0, 0, 0)
    try:
        completed = subprocess.run(
            [str(candidate), "--version"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return (0, 0, 0)
    if completed.returncode != 0:
        return (0, 0, 0)
    return _version_tuple(completed.stdout.strip())


def _binary_candidates() -> list[Path]:
    candidates: list[Path] = []
    for env_var in BINARY_ENV_VARS:
        explicit = os.environ.get(env_var, "").strip()
        if explicit:
            path = Path(explicit)
            if path.is_file():
                candidates.append(path)
            found = shutil.which(explicit)
            if found:
                candidates.append(Path(found))
    found = shutil.which("hyperframes")
    if found:
        candidates.append(Path(found))

    roots = [
        Path.home() / ".nvm" / "versions" / "node",
        PROJECT_ROOT.parent / ".nvm" / "versions" / "node",
        PROJECT_ROOT.parent.parent / ".nvm" / "versions" / "node",
        Path("/system/conda/node/nvm/versions/node"),
        Path("/usr/local/nvm/versions/node"),
    ]
    nvm_candidates: list[tuple[tuple[int, ...], Path]] = []
    for root in roots:
        if not root.is_dir():
            continue
        for version_dir in root.iterdir():
            binary = version_dir / "bin" / "hyperframes"
            if not binary.is_file():
                continue
            key = _version_tuple(version_dir.name)
            nvm_candidates.append((key, binary))
    nvm_candidates.sort(key=lambda item: item[0], reverse=True)
    candidates.extend(binary for _, binary in nvm_candidates)
    return candidates


def find_hyperframes_binary() -> Path | None:
    """Locate a HyperFrames CLI backed by Node >= 22.19."""
    seen: set[Path] = set()
    for candidate in _binary_candidates():
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            continue
        sibling_node = candidate.parent / "node"
        node = sibling_node if sibling_node.is_file() else None
        if _node_version(node) >= MINIMUM_NODE:
            return candidate
    return None


def find_gsap_bundle(binary: Path | None = None) -> Path | None:
    """Find the GSAP bundle shipped with the installed HyperFrames CLI."""
    for env_var in GSAP_ENV_VARS:
        explicit = os.environ.get(env_var, "").strip()
        if explicit:
            candidate = Path(explicit).expanduser()
            if candidate.is_file():
                return candidate
            raise ProviderError(
                "hyperframes",
                f"{env_var} points to a missing GSAP bundle: {candidate}",
            )
    cli = binary or find_hyperframes_binary()
    roots: list[Path] = []
    if cli is not None:
        resolved = Path(cli).resolve()
        roots.append(resolved.parents[1])
        roots.append(resolved.parents[2])
    global_root = shutil.which("npm")
    if global_root:
        roots.append(Path(global_root).resolve().parents[1] / "lib" / "node_modules" / "hyperframes")
    for root in roots:
        matches = sorted(root.glob("dist/vendor/npm/gsap@*/dist/gsap.min.js"), reverse=True)
        if matches:
            return matches[0]
    return None


def hyperframes_env(binary: Path) -> dict[str, str]:
    """Build a clean subprocess environment with the CLI's Node first on PATH."""
    env = {key: value for key, value in os.environ.items() if not key.startswith("YAF_")}
    existing = env.get("PATH", "")
    env["PATH"] = f"{binary.parent}{os.pathsep}{existing}" if existing else str(binary.parent)
    return env


def run_hyperframes(
    args: Sequence[str],
    *,
    project_dir: Path,
    binary: Path | None = None,
    timeout: int = 1800,
) -> str:
    """Run the HyperFrames CLI and return stdout, raising on failure."""
    cli = binary or find_hyperframes_binary()
    if cli is None:
        raise ProviderDisabledError(
            "hyperframes CLI not found (needs Node >= 22.19); install it with "
            "'npm install -g hyperframes' or set YAF_HYPERFRAMES_BINARY"
        )
    command = [str(cli), *args]
    try:
        completed = subprocess.run(
            command,
            cwd=str(project_dir),
            env=hyperframes_env(cli),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ProviderError("hyperframes", f"render timed out after {timeout}s") from exc
    except OSError as exc:
        raise ProviderError("hyperframes", f"could not launch CLI: {exc}") from exc
    if completed.returncode != 0:
        detail = "\n".join(
            line for line in (*(completed.stderr or "").splitlines(), *(completed.stdout or "").splitlines())[-30:]
        )
        raise ProviderError("hyperframes", f"CLI failed (exit {completed.returncode}): {detail}")
    return completed.stdout or ""


def _safe_id(value: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip()).strip("-")
    return slug or "shot"


def _hex_to_rgb(value: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"#?([0-9a-fA-F]{6})", value.strip())
    if not match:
        return (15, 23, 42)
    raw = match.group(1)
    return (int(raw[0:2], 16), int(raw[2:4], 16), int(raw[4:6], 16))


def _beat_title(label: str) -> str:
    cleaned = label.strip().replace("_", " ")
    return cleaned.title() if cleaned else "Shot"


def resolve_style(style: str | None = None, *, extra: Mapping[str, Any] | None = None) -> str:
    """Resolve the template style from explicit arg, provider extra, env or config."""
    candidates: list[object] = [style, (extra or {}).get("style"), os.environ.get(STYLE_ENV_VAR)]
    try:
        from app.core.config import get_config

        candidates.append(get_config().video_model.style)
    except Exception:  # noqa: BLE001 - config is optional when calling helpers directly
        pass
    for candidate in candidates:
        if candidate is None or candidate == "":
            continue
        value = str(candidate).strip()
        if value in VALID_STYLES:
            return value
        _logger.warning("unknown HyperFrames style", extra={"style": value, "default": DEFAULT_STYLE})
        return DEFAULT_STYLE
    return DEFAULT_STYLE


def _beat_group(label: str) -> str:
    key = label.strip().lower().replace("-", "_")
    if key in {"hook", "intro", "opening"}:
        return "hook"
    if key in {"payoff", "cta", "outro", "conclusion", "closing", "twist"}:
        return "payoff"
    return "core"


def _sidecar_word_timestamps(narration: Narration | None) -> list[tuple[float, float]]:
    if narration is None:
        return []
    wav = Path(narration.audio_path)
    sidecar = wav.with_name(f"{wav.stem}.timestamps.json")
    if not sidecar.is_file():
        return []
    try:
        payload = json.loads(sidecar.read_text(encoding="utf-8"))
        entries = payload.get("word_timestamps") or []
        return [(float(item[0]), float(item[1])) for item in entries if len(item) >= 2]
    except (OSError, ValueError, TypeError):
        return []


def _caption_words(
    text: str,
    start: float,
    duration: float,
    timings: Sequence[tuple[float, float]],
    cursor: int,
) -> tuple[tuple[tuple[str, float, float], ...], int]:
    """Pair each word with Kokoro's exact timestamps, or spread evenly as fallback."""
    words = text.split()
    if not words:
        return (), cursor
    if cursor + len(words) <= len(timings):
        span = timings[cursor : cursor + len(words)]
        if all(end > start_word for start_word, end in span):
            return tuple(
                (word, round(start_word, 3), round(end, 3))
                for word, (start_word, end) in zip(words, span, strict=True)
            ), cursor + len(words)
    per = duration / len(words)
    return tuple(
        (word, round(start + index * per, 3), round(start + (index + 1) * per, 3))
        for index, word in enumerate(words)
    ), cursor


def _layout(width: int, height: int, style: str = DEFAULT_STYLE) -> dict[str, int]:
    if height >= width:
        return portrait_layout(width, height, style)
    safe_x = max(120, int(width * 0.1))
    return {
        "safe_x": safe_x,
        "safe_left": safe_x,
        "safe_right": width - safe_x,
        "safe_width": width - 2 * safe_x,
        "accent_top": max(100, int(height * 0.11)),
        "content_top": int(height * 0.3),
        "caption_bottom": max(90, int(height * 0.09)),
        "caption_width": min(1400, width - 240),
    }


def _font_sizes(text: str, width: int, height: int) -> tuple[int, int, int]:
    portrait = height >= width
    headline_base = 96 if portrait else 112
    caption_base = 56 if portrait else 48
    eyebrow_base = 30 if portrait else 28
    length = len(text.strip())
    if length > 90:
        headline_size = 44
    elif length > 56:
        headline_size = 56
    elif length > 32:
        headline_size = 68
    elif length > 18:
        headline_size = 80
    else:
        headline_size = headline_base
    if length > 110:
        caption_size = 32
    elif length > 72:
        caption_size = 38
    elif length > 42:
        caption_size = 44
    elif length > 30:
        caption_size = 48
    else:
        caption_size = caption_base
    return headline_size, caption_size, eyebrow_base


def _visual_map(visuals: Any) -> dict[str, Path]:
    if visuals is None:
        return {}
    if isinstance(visuals, Mapping):
        return {str(shot_id): Path(path) for shot_id, path in visuals.items() if path}
    result: dict[str, Path] = {}
    for item in visuals:
        shot_id = getattr(item, "shot_id", None)
        path = getattr(item, "path", None)
        if shot_id and path:
            result[str(shot_id)] = Path(path)
    return result


def slice_storyboard(
    storyboard: Storyboard,
    *,
    max_shots: int | None = None,
    end_seconds: float | None = None,
) -> Storyboard:
    """Return a prefix of ``storyboard`` cut cleanly at ``end_seconds``."""
    shots = list(storyboard.shots)
    if max_shots is not None:
        shots = shots[:max(0, max_shots)]
    if end_seconds is not None:
        cut: list[Shot] = []
        for shot in shots:
            remaining = round(end_seconds - shot.start_seconds, 3)
            if remaining <= 0:
                break
            if remaining < shot.duration_seconds:
                shot = shot.model_copy(update={"duration_seconds": remaining})
            cut.append(shot)
            if shot.start_seconds + shot.duration_seconds >= end_seconds:
                break
        shots = cut
    return storyboard.model_copy(update={"shots": tuple(shots)})


def build_manifest(
    storyboard: Storyboard,
    visuals: Any = None,
    *,
    narration_path: Path | str | None = None,
    music_path: Path | str | None = None,
    music_gain_db: float = -20.0,
    fps: int | None = None,
    caption_set: CaptionSet | None = None,
    style: str | None = None,
    word_timestamps: Sequence[tuple[float, float]] | None = None,
    narration: Narration | None = None,
) -> HyperFramesManifest:
    """Build the deterministic scene/caption/audio manifest from a storyboard."""
    if not storyboard.shots:
        raise ProviderError("hyperframes", "storyboard has no shots to render")
    style_value = resolve_style(style)
    images = _visual_map(visuals)
    palette = tuple(storyboard.palette) or ("#0F172A", "#38BDF8", "#F472B6")
    surface = palette[0] or "#0F172A"
    duration = round(max(shot.start_seconds + shot.duration_seconds for shot in storyboard.shots), 3)
    scenes: list[SceneSpec] = []
    captions: list[CaptionSpec] = []
    audio: list[AudioSpec] = []
    timings = list(word_timestamps) if word_timestamps is not None else (
        list(narration.word_timestamps) if narration is not None else []
    )
    if not timings:
        timings = _sidecar_word_timestamps(narration)

    for index, shot in enumerate(storyboard.shots):
        cid = _safe_id(f"scene-{index + 1:02d}-{shot.shot_id}")
        visual = images.get(shot.shot_id)
        if visual is not None and not visual.is_file():
            raise ProviderError("hyperframes", f"visual for {shot.shot_id} not found: {visual}")
        accent = palette[1 + index % max(1, len(palette) - 1)] if len(palette) > 1 else "#38BDF8"
        accent_2 = palette[1 + (index + 1) % max(1, len(palette) - 1)] if len(palette) > 1 else "#F472B6"
        headline = shot.on_screen_text.strip() or shot.caption.strip() or _beat_title(shot.beat_label)
        caption_text = shot.caption.strip() or shot.on_screen_text.strip()
        headline_size, caption_size, eyebrow_size = _font_sizes(headline, storyboard.width, storyboard.height)
        scenes.append(
            SceneSpec(
                composition_id=cid,
                shot_id=shot.shot_id,
                start_seconds=round(shot.start_seconds, 3),
                duration_seconds=round(shot.duration_seconds, 3),
                beat_label=shot.beat_label,
                headline=headline,
                caption=caption_text,
                motion=shot.motion,
                visual_path=visual,
                accent=accent,
                accent_2=accent_2,
                surface=surface,
                headline_size=headline_size,
                eyebrow_size=eyebrow_size,
            )
        )
        if caption_text and caption_set is None:
            start = round(shot.start_seconds + min(0.12, shot.duration_seconds * 0.1), 3)
            end = round(shot.start_seconds + shot.duration_seconds, 3)
            next_start = (
                storyboard.shots[index + 1].start_seconds
                if index + 1 < len(storyboard.shots)
                else duration
            )
            end = round(min(end, next_start), 3)
            if end > start:
                _, caption_font, _ = _font_sizes(caption_text, storyboard.width, storyboard.height)
                words, _ = _caption_words(caption_text, start, end - start, timings, 0)
                captions.append(
                    CaptionSpec(
                        element_id=f"cap-{index + 1:02d}",
                        start_seconds=start,
                        duration_seconds=round(end - start, 3),
                        text=caption_text,
                        font_size=caption_font,
                        words=words,
                    )
                )

    if caption_set is not None and caption_set.cues:
        built: list[CaptionSpec] = []
        cursor = 0
        for cue in caption_set.cues:
            if cue.duration <= 0:
                continue
            words, cursor = _caption_words(cue.text, cue.start_seconds, cue.duration, timings, cursor)
            built.append(
                CaptionSpec(
                    element_id=f"cap-{cue.index:03d}",
                    start_seconds=round(cue.start_seconds, 3),
                    duration_seconds=round(cue.duration, 3),
                    text=cue.text,
                    font_size=_font_sizes(cue.text, storyboard.width, storyboard.height)[1],
                    words=words,
                )
            )
        captions = built

    for element_id, raw_path, track_index, volume in (
        ("narration", narration_path, 10, 1.0),
        ("music", music_path, 11, round(max(0.0, min(3.98, 10 ** (music_gain_db / 20))), 3)),
    ):
        if raw_path is None:
            continue
        path = Path(raw_path)
        if not path.is_file():
            raise ProviderError("hyperframes", f"audio for {element_id} not found: {path}")
        audio.append(
            AudioSpec(
                element_id=element_id,
                path=path,
                start_seconds=0.0,
                duration_seconds=duration,
                volume=volume,
                track_index=track_index,
            )
        )

    return HyperFramesManifest(
        storyboard=storyboard,
        scenes=tuple(scenes),
        captions=tuple(captions),
        audio=tuple(audio),
        width=storyboard.width,
        height=storyboard.height,
        fps=fps or storyboard.fps,
        duration_seconds=duration,
        palette=palette,
        style=style_value,
    )


def _scene_animation(scene: SceneSpec, style: str = DEFAULT_STYLE) -> str:
    seconds = scene.duration_seconds
    cid = scene.composition_id
    beat = _beat_group(scene.beat_label)
    motion = scene.motion if scene.motion in {"static", "pan", "zoom_in", "zoom_out", "parallax"} else "zoom_in"
    if motion == "zoom_in":
        bg_start, bg_end = "{scale:1.04, x:0, y:0}", "{scale:1.13, x:0, y:0, ease:'none'}"
    elif motion == "zoom_out":
        bg_start, bg_end = "{scale:1.13, x:0, y:0}", "{scale:1.04, x:0, y:0, ease:'none'}"
    elif motion == "pan":
        bg_start, bg_end = "{scale:1.11, x:-24, y:0}", "{scale:1.11, x:24, y:0, ease:'none'}"
    elif motion == "parallax":
        bg_start, bg_end = "{scale:1.06, x:-18, y:12}", "{scale:1.13, x:18, y:-12, ease:'none'}"
    else:
        bg_start, bg_end = "{scale:1.02, x:0, y:0}", "{scale:1.05, x:0, y:0, ease:'none'}"
    lines = [
        f"    tl.fromTo('#{cid}-bg', {bg_start}, {{...{bg_end}, duration:{seconds}, immediateRender:false}}, 0);",
    ]
    if style == "kinetic_dark":
        lines.extend(
            [
                f"    tl.fromTo('#{cid}-grid', {{x:0, y:0, opacity:0.22}}, "
                f"{{x:-36, y:-24, opacity:0.34, duration:{seconds}, ease:'none', immediateRender:false}}, 0);",
                f"    tl.fromTo('#{cid}-glow', {{x:0, y:0, scale:0.92, opacity:0.16}}, "
                f"{{x:60, y:-40, scale:1.14, opacity:0.30, duration:{seconds}, ease:'none', immediateRender:false}}, 0);",
                # Text must be visible on frame 1: animate transforms only, never
                # from opacity 0 (a delayed fade-from-0 blinks out mid-entrance).
                f"    tl.fromTo('#{cid}-card', {{y:26, scale:0.97}}, "
                f"{{y:0, scale:1, duration:{min(0.55, seconds / 3):.3f}, "
                f"ease:'power3.out', immediateRender:false}}, 0);",
                f"    tl.fromTo('#{cid}-eyebrow', {{x:-16}}, "
                f"{{x:0, duration:{min(0.32, seconds / 4):.3f}, "
                f"ease:'power2.out', immediateRender:false}}, 0.08);",
                f"    tl.fromTo('#{cid}-headline', {{y:20}}, "
                f"{{y:0, duration:{min(0.42, seconds / 3):.3f}, "
                f"ease:'power3.out', immediateRender:false}}, 0.20);",
                f"    tl.fromTo('#{cid}-accent', {{scaleX:0.05, transformOrigin:'left center'}}, "
                f"{{scaleX:1, duration:{min(0.48, seconds / 3):.3f}, "
                f"ease:'power3.out', immediateRender:false}}, 0.32);",
                f"    tl.fromTo('#{cid}-progress', {{scaleX:0, transformOrigin:'left center'}}, "
                f"{{scaleX:1, duration:{seconds}, ease:'none', immediateRender:false}}, 0);",
            ]
        )
        return "\n".join(lines)

    accent_start = "{scaleX:0.1, transformOrigin:'left center'}"
    # No opacity-0 entrances: the headline must read on frame 1 (Shorts hook),
    # so the content settles in with transform-only motion.
    if beat == "hook":
        content_start, content_end = "{scale:0.92, y:20}", "scale:1, y:0"
    elif beat == "core":
        content_start, content_end = "{x:-28}", "x:0"
    else:
        content_start, content_end = "{scale:0.95, y:18}", "scale:1, y:0"
    lines.extend(
        [
            f"    tl.fromTo('#{cid}-accent', {accent_start}, "
            f"{{scaleX:1, duration:{min(0.6, seconds / 3):.3f}, ease:'power3.out', immediateRender:false}}, 0);",
            f"    tl.fromTo('#{cid}-content', {content_start}, "
            f"{{{content_end}, duration:{min(0.5, seconds / 3):.3f}, "
            f"ease:'power3.out', immediateRender:false}}, 0);",
            f"    tl.fromTo('#{cid}-eyebrow', {{y:8}}, "
            f"{{y:0, duration:{min(0.3, seconds / 4):.3f}, "
            f"ease:'power2.out', immediateRender:false}}, 0.06);",
        ]
    )
    if beat == "core":
        lines.append(
            f"    tl.fromTo('#{cid}-progress-fill', {{scaleX:0, transformOrigin:'left center'}}, "
            f"{{scaleX:1, duration:{seconds}, ease:'none', immediateRender:false}}, 0);"
        )
    return "\n".join(lines)


def _render_scene(scene: SceneSpec, manifest: HyperFramesManifest) -> str:
    style = manifest.style if manifest.style in VALID_STYLES else DEFAULT_STYLE
    layout = _layout(manifest.width, manifest.height, style)
    template = (TEMPLATES_DIR / f"scene_{style}.html").read_text(encoding="utf-8")
    asset_name = f"{scene.composition_id}-visual{scene.visual_path.suffix.lower()}" if scene.visual_path else ""
    if scene.visual_path:
        media = f'    <img id="{scene.composition_id}-bg" class="scene-bg" src="assets/{asset_name}" alt="" />'
    else:
        media = f'    <div id="{scene.composition_id}-bg" class="scene-bg code-bg"></div>'
    beat = _beat_group(scene.beat_label)
    accent_width = min(layout["safe_width"], 720 if beat == "hook" else (260 if beat == "core" else 420))
    replacements = {
        "__HF_WIDTH__": str(manifest.width),
        "__HF_HEIGHT__": str(manifest.height),
        "__HF_SAFE_LEFT__": str(layout["safe_left"]),
        "__HF_SAFE_RIGHT__": str(layout["safe_right"]),
        "__HF_SAFE_WIDTH__": str(layout["safe_width"]),
        "__HF_ACCENT_TOP__": str(layout["accent_top"]),
        "__HF_CONTENT_TOP__": str(layout["content_top"]),
        "__HF_CAPTION_BOTTOM__": str(layout["caption_bottom"]),
        "__HF_ACCENT_WIDTH__": str(accent_width),
        "__HF_HOOK_HEADLINE_SIZE__": str(min(120, round(scene.headline_size * 1.16))),
        "__HF_SURFACE__": scene.surface,
        "__HF_ACCENT__": scene.accent,
        "__HF_ACCENT_2__": scene.accent_2,
        "__HF_EYEBROW_SIZE__": str(scene.eyebrow_size),
        "__HF_HEADLINE_SIZE__": str(scene.headline_size),
        "__HF_COMPOSITION_ID__": scene.composition_id,
        "__HF_BEAT__": beat,
        "__HF_MEDIA__": media,
        "__HF_EYEBROW__": html.escape(_beat_title(scene.beat_label)),
        "__HF_HEADLINE__": html.escape(scene.headline),
        "__HF_ANIMATION__": _scene_animation(scene, style),
    }
    for key, value in replacements.items():
        template = template.replace(key, value)
    return template


def _render_captions(manifest: HyperFramesManifest) -> str:
    style = manifest.style if manifest.style in VALID_STYLES else DEFAULT_STYLE
    layout = _layout(manifest.width, manifest.height, style)
    accent = manifest.palette[1] if len(manifest.palette) > 1 else "#38BDF8"
    template = (TEMPLATES_DIR / "captions.html").read_text(encoding="utf-8")
    groups: list[str] = []
    animation: list[str] = []
    for caption in manifest.captions:
        text_id = f"{caption.element_id}-text"
        if caption.words:
            spans = " ".join(
                f'<span class="word" id="{text_id}-w{index:02d}">{html.escape(word)}</span>'
                for index, (word, _, _) in enumerate(caption.words)
            )
        else:
            spans = html.escape(caption.text)
        groups.append(
            f'    <div id="{caption.element_id}" class="clip caption-wrap" '
            f'data-start="{caption.start_seconds}" data-duration="{caption.duration_seconds}" '
            f'data-track-index="0">\n'
            f'      <div class="caption" id="{text_id}" style="font-size:{caption.font_size}px">'
            f"{spans}</div>\n"
            f"    </div>"
        )
        end = round(caption.start_seconds + caption.duration_seconds, 3)
        # Short fades only: a 0.25s fade-in washes the caption out while the
        # first word highlight (exact Kokoro timing) is already firing.
        fade_in = min(0.08, caption.duration_seconds / 4)
        animation.append(
            f"    tl.fromTo('#{text_id}', {{opacity:0, y:16}}, "
            f"{{opacity:1, y:0, duration:{fade_in:.3f}, ease:'power2.out', immediateRender:false}}, "
            f"{caption.start_seconds});"
        )
        for index, (_, word_start, word_end) in enumerate(caption.words):
            wid = f"{text_id}-w{index:02d}"
            active_start = round(max(caption.start_seconds, word_start), 3)
            active_end = round(min(end, max(word_start + 0.04, word_end)), 3)
            pop = round(min(0.16, max(0.04, (active_end - active_start) / 2)), 3)
            # Scale stays small (1.06): 1.14 expanded the word over both
            # neighbouring spaces, rendering "Thinkvoicescost" as one blob.
            animation.append(
                f"    tl.fromTo('#{wid}', {{color:'#FFFFFF', scale:1}}, "
                f"{{color:'{accent}', scale:1.06, duration:{pop:.3f}, ease:'power2.out', immediateRender:false}}, "
                f"{active_start});"
            )
            release = round(max(active_start + pop, active_end - pop), 3)
            animation.append(
                f"    tl.to('#{wid}', {{color:'#FFFFFF', scale:1, duration:{pop:.3f}, ease:'power2.in'}}, {release});"
            )
        if caption.duration_seconds > 0.45:
            fade_out_start = round(end - 0.08, 3)
            animation.append(
                f"    tl.to('#{text_id}', {{opacity:0, duration:0.08, ease:'power2.in'}}, {fade_out_start});"
            )
        animation.append(f"    tl.set('#{text_id}', {{opacity:0}}, {end});")
    replacements = {
        "__HF_WIDTH__": str(manifest.width),
        "__HF_HEIGHT__": str(manifest.height),
        "__HF_SAFE_LEFT__": str(layout["safe_left"]),
        "__HF_SAFE_RIGHT__": str(layout["safe_right"]),
        "__HF_SAFE_WIDTH__": str(layout["safe_width"]),
        "__HF_CAPTION_BOTTOM__": str(layout["caption_bottom"]),
        "__HF_CAPTION_WIDTH__": str(layout["caption_width"]),
        "__HF_ACCENT__": accent,
        "__HF_STYLE__": style,
        "__HF_GROUPS__": "\n".join(groups),
        "__HF_ANIMATION__": "\n".join(animation),
    }
    for key, value in replacements.items():
        template = template.replace(key, value)
    return template


def build_project(manifest: HyperFramesManifest, project_dir: Path) -> HyperFramesProject:
    """Materialise a self-contained HyperFrames project on disk."""
    gsap = find_gsap_bundle()
    if gsap is None:
        raise ProviderError(
            "hyperframes",
            "bundled GSAP not found; refusing to fall back to a CDN. Install the "
            "HyperFrames CLI (which ships gsap.min.js) or set "
            "YAF_HYPERFRAMES_GSAP_BUNDLE to a local gsap.min.js file.",
        )
    project_dir = Path(project_dir)
    assets_dir = project_dir / "assets"
    compositions_dir = project_dir / "compositions"
    assets_dir.mkdir(parents=True, exist_ok=True)
    compositions_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(gsap, assets_dir / "gsap.min.js")
    font_dir = TEMPLATES_DIR / "fonts"
    if font_dir.is_dir():
        shutil.copytree(font_dir, assets_dir / "fonts", dirs_exist_ok=True)
    gsap_src = "assets/gsap.min.js"

    audio_by_id: dict[str, str] = {}
    for track in manifest.audio:
        name = f"{track.element_id}{track.path.suffix.lower()}"
        shutil.copy2(track.path, assets_dir / name)
        audio_by_id[track.element_id] = f"assets/{name}"

    hosts: list[str] = []
    for scene in manifest.scenes:
        if scene.visual_path:
            asset_name = f"{scene.composition_id}-visual{scene.visual_path.suffix.lower()}"
            shutil.copy2(scene.visual_path, assets_dir / asset_name)
        (compositions_dir / f"{scene.composition_id}.html").write_text(
            _render_scene(scene, manifest), encoding="utf-8"
        )
        hosts.append(
            f'    <div id="{scene.composition_id}" class="clip" '
            f'data-composition-id="{scene.composition_id}" '
            f'data-composition-src="compositions/{scene.composition_id}.html" '
            f'data-start="{scene.start_seconds}" data-duration="{scene.duration_seconds}" '
            f'data-track-index="0" data-track-kind="graphics" '
            f'data-width="{manifest.width}" data-height="{manifest.height}"></div>'
        )
    if manifest.captions:
        (compositions_dir / "captions.html").write_text(_render_captions(manifest), encoding="utf-8")
        hosts.append(
            f'    <div id="captions" data-composition-id="captions" '
            f'data-composition-src="compositions/captions.html" '
            f'data-start="0" data-duration="{manifest.duration_seconds}" '
            f'data-track-index="1" data-track-kind="captions" '
            f'data-width="{manifest.width}" data-height="{manifest.height}"></div>'
        )

    audio_tags: list[str] = []
    for track in manifest.audio:
        audio_tags.append(
            f'    <audio id="{track.element_id}" src="{audio_by_id[track.element_id]}" '
            f'data-start="{track.start_seconds}" data-duration="{track.duration_seconds}" '
            f'data-track-index="{track.track_index}" data-volume="{track.volume}"></audio>'
        )

    root_attrs = (
        f'data-composition-id="main" data-start="0" data-duration="{manifest.duration_seconds}" '
        f'data-fps="{manifest.fps}" data-width="{manifest.width}" data-height="{manifest.height}"'
    )
    index = (TEMPLATES_DIR / "shorts_9x16.html").read_text(encoding="utf-8")
    replacements = {
        "__HF_WIDTH__": str(manifest.width),
        "__HF_HEIGHT__": str(manifest.height),
        "__HF_GSAP_SRC__": gsap_src,
        "__HF_STYLE__": manifest.style,
        "__HF_SURFACE__": manifest.palette[0] or "#0F172A",
        "__HF_ROOT_ATTRS__": root_attrs,
        "__HF_HOSTS__": "\n".join(hosts),
        "__HF_AUDIO__": "\n".join(audio_tags),
    }
    for key, value in replacements.items():
        index = index.replace(key, value)

    index_path = project_dir / "index.html"
    index_path.write_text(index, encoding="utf-8")
    (project_dir / "hyperframes.json").write_text(
        json.dumps(
            {
                "$schema": "https://hyperframes.heygen.com/schema/hyperframes.json",
                "paths": {"blocks": "compositions", "components": "compositions/components", "assets": "assets"},
                "authoringSkill": "hyperframes",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    manifest_path = project_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2), encoding="utf-8")
    return HyperFramesProject(
        directory=project_dir,
        index_path=index_path,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def manifest_overlay_boxes(manifest: HyperFramesManifest) -> list[SafeZoneBox]:
    """Compute real caption/headline bounding boxes for the Shorts safe-zone check."""
    if manifest.height < manifest.width:
        return []
    return overlay_boxes_from_manifest(
        manifest.to_dict(),
        width=manifest.width,
        height=manifest.height,
    )


def _rational_to_float(value: str) -> float:
    try:
        if "/" in value:
            numerator, denominator = value.split("/", 1)
            return float(numerator) / max(1.0, float(denominator))
        return float(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _probe_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return 0.0
    return result if result == result and abs(result) != float("inf") else 0.0


def _probe_int(value: Any) -> int:
    return int(_probe_float(value))


def probe_video(
    path: Path,
    *,
    project_dir: Path | None = None,
    manifest_path: Path | None = None,
    quality: str = "looks",
    generation_seconds: float = 0.0,
) -> VideoClipResult:
    """Probe a rendered MP4 and return its concrete video metadata."""
    info = probe_json(path)
    streams = info.get("streams") or []
    if not isinstance(streams, list):
        raise ProviderError("hyperframes", f"ffprobe returned malformed streams for {path}")
    video = next((stream for stream in streams if isinstance(stream, dict) and stream.get("codec_type") == "video"), None)
    if video is None:
        raise ProviderError("hyperframes", f"render produced no video stream: {path}")
    fmt = info.get("format")
    fmt = fmt if isinstance(fmt, dict) else {}
    duration = _probe_float(fmt.get("duration")) or _probe_float(video.get("duration"))
    raw: dict[str, object] = {
        "project_dir": str(project_dir) if project_dir else None,
        "manifest_path": str(manifest_path) if manifest_path else None,
        "quality": quality,
        "video_codec": video.get("codec_name", ""),
        "has_audio": any(isinstance(s, dict) and s.get("codec_type") == "audio" for s in streams),
    }
    return VideoClipResult(
        video_path=path,
        provider="hyperframes",
        model_id="hyperframes-code-render-v1",
        duration_seconds=round(duration, 3),
        fps=max(1, int(round(_rational_to_float(str(video.get("avg_frame_rate") or 30))))),
        width=_probe_int(video.get("width")),
        height=_probe_int(video.get("height")),
        license=SourceLicense.GENERATED,
        generation_seconds=round(generation_seconds, 3),
        raw=raw,
    )


def render_project(
    project_dir: Path,
    output_path: Path,
    *,
    fps: int = 30,
    quality: str = "looks",
    binary: Path | None = None,
    timeout: int = 1800,
    project: HyperFramesProject | None = None,
) -> VideoClipResult:
    """Render a materialised project to H.264/AAC MP4 and probe the result."""
    output_path = Path(output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    args = [
        "render",
        "--output", str(output_path),
        "--fps", str(fps),
        "--quality", quality,
        "--format", "mp4",
        "--no-browser-gpu",
        "--strict",
        "--quiet",
    ]
    run_hyperframes(args, project_dir=project_dir, binary=binary, timeout=timeout)
    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise ProviderError("hyperframes", f"render produced no output at {output_path}")
    result = probe_video(
        output_path,
        project_dir=project_dir,
        manifest_path=project.manifest_path if project else None,
        quality=quality,
        generation_seconds=time.monotonic() - started,
    )
    _logger.info(
        "hyperframes render complete",
        extra={"path": str(output_path), "seconds": result.duration_seconds, "quality": quality},
    )
    return result


def render_storyboard(
    storyboard: Storyboard,
    visuals: Any = None,
    *,
    output_path: Path | str,
    narration_path: Path | str | None = None,
    music_path: Path | str | None = None,
    music_gain_db: float = -20.0,
    fps: int | None = None,
    quality: str = "looks",
    project_dir: Path | str | None = None,
    binary: Path | None = None,
    timeout: int = 1800,
    caption_set: CaptionSet | None = None,
    style: str | None = None,
    word_timestamps: Sequence[tuple[float, float]] | None = None,
    narration: Narration | None = None,
) -> VideoClipResult:
    """Build and render a full storyboard composition in one local HyperFrames pass."""
    manifest = build_manifest(
        storyboard,
        visuals,
        narration_path=narration_path,
        music_path=music_path,
        music_gain_db=music_gain_db,
        fps=fps,
        caption_set=caption_set,
        style=style,
        word_timestamps=word_timestamps,
        narration=narration,
    )
    output = Path(output_path).resolve()
    directory = Path(project_dir) if project_dir else output.parent / f"{output.stem}-hyperframes"
    project = build_project(manifest, directory)
    return render_project(
        directory,
        output,
        fps=manifest.fps,
        quality=quality,
        binary=binary,
        timeout=timeout,
        project=project,
    )


__all__ = [
    "AudioSpec",
    "CaptionSpec",
    "GSAP_ENV_VARS",
    "HyperFramesManifest",
    "HyperFramesProject",
    "SceneSpec",
    "STYLE_ENV_VAR",
    "build_manifest",
    "build_project",
    "find_gsap_bundle",
    "find_hyperframes_binary",
    "hyperframes_env",
    "manifest_overlay_boxes",
    "probe_video",
    "render_project",
    "render_storyboard",
    "resolve_style",
    "run_hyperframes",
    "slice_storyboard",
]
