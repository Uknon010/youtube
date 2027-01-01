"""Thin, typed wrapper around the ffmpeg/ffprobe binaries.

One place owns binary discovery, so every other module can assume ffmpeg exists.
Resolution order:

1. an explicitly configured path (``YAF_FFMPEG_BINARY``),
2. ``PATH``,
3. the ``imageio-ffmpeg`` wheel (a zero-sudo fallback).

If none of those work, :func:`require_ffmpeg` raises with an actionable message
instead of letting a confusing ``FileNotFoundError`` surface from a subprocess.
"""

from __future__ import annotations

import functools
import json
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from app.core.errors import FFmpegError

DEFAULT_TIMEOUT = 1800


@functools.lru_cache(maxsize=1)
def ffmpeg_path() -> str | None:
    return _resolve("ffmpeg", env_var="YAF_FFMPEG_BINARY")


@functools.lru_cache(maxsize=1)
def ffprobe_path() -> str | None:
    resolved = _resolve("ffprobe", env_var="YAF_FFPROBE_BINARY")
    if resolved:
        return resolved
    if ffmpeg_path():
        sibling = Path(ffmpeg_path()).with_name("ffprobe")
        if sibling.exists():
            return str(sibling)
    return None


def _resolve(binary: str, env_var: str) -> str | None:
    import os

    configured = os.environ.get(env_var, "").strip()
    if configured:
        return configured if Path(configured).exists() or shutil.which(configured) else None
    found = shutil.which(binary)
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    try:
        candidate = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - optional dependency, any failure means unavailable
        return None
    return candidate if Path(candidate).exists() else None


def require_ffmpeg() -> str:
    """Return the ffmpeg path or raise with installation guidance."""
    path = ffmpeg_path()
    if not path:
        raise FFmpegError(
            "ffmpeg not found. Install it with 'sudo apt-get install -y ffmpeg' "
            "or 'pip install imageio-ffmpeg'."
        )
    return path


def require_ffprobe() -> str:
    path = ffprobe_path()
    if not path:
        raise FFmpegError(
            "ffprobe not found. Install the full ffmpeg package "
            "('sudo apt-get install -y ffmpeg')."
        )
    return path


def run_ffmpeg(args: Sequence[str], *, timeout: int = DEFAULT_TIMEOUT) -> str:
    """Run ffmpeg with ``-hide_banner -nostdin -y`` and return stderr (ffmpeg logs there)."""
    command = [require_ffmpeg(), "-hide_banner", "-nostdin", "-y", *args]
    return _run(command, timeout=timeout, label="ffmpeg")


def run_ffmpeg_raw(args: Sequence[str], *, timeout: int = DEFAULT_TIMEOUT) -> bytes:
    """Run ffmpeg and return raw stdout bytes (for rawvideo pipes)."""
    command = [require_ffmpeg(), "-hide_banner", "-nostdin", "-loglevel", "error", "-y", *args]
    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FFmpegError(f"ffmpeg binary not found: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"ffmpeg timed out after {timeout}s") from exc
    if completed.returncode != 0:
        tail = (completed.stderr or b"").decode("utf-8", "replace").strip().splitlines()[-12:]
        raise FFmpegError(f"ffmpeg failed with exit code {completed.returncode}", completed.returncode, "\n".join(tail))
    return completed.stdout or b""


def run_ffprobe(args: Sequence[str], *, timeout: int = 120) -> str:
    command = [require_ffprobe(), "-hide_banner", "-print_format", "json", *args]
    return _run(command, timeout=timeout, label="ffprobe")


def _run(command: Sequence[str], *, timeout: int, label: str) -> str:
    try:
        completed = subprocess.run(
            list(command),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise FFmpegError(f"{label} binary not found: {command[0]}") from exc
    except subprocess.TimeoutExpired as exc:
        raise FFmpegError(f"{label} timed out after {timeout}s") from exc
    if completed.returncode != 0:
        tail = "\n".join((completed.stderr or "").strip().splitlines()[-12:])
        raise FFmpegError(f"{label} failed with exit code {completed.returncode}", completed.returncode, tail)
    return completed.stdout or completed.stderr or ""


def probe_json(path: Path) -> dict:
    """Run ffprobe and return the parsed JSON payload."""
    raw = run_ffprobe(["-show_format", "-show_streams", str(path)])
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise FFmpegError(f"ffprobe returned invalid JSON for {path}: {exc}") from exc


def loudness_json(path: Path) -> dict[str, float]:
    """Integrated loudness / peak / LRA via ffmpeg's ``ebur128`` filter."""
    stderr = run_ffmpeg(
        [
            "-i", str(path),
            "-af", "ebur128=peak=true",
            "-f", "null",
            "-",
        ],
        timeout=600,
    )
    return _parse_ebur128(stderr)


def _parse_ebur128(stderr: str) -> dict[str, float]:
    summary: dict[str, float] = {}
    tail = stderr[stderr.rfind("Summary:") :] if "Summary:" in stderr else stderr
    mapping = {
        "I:": "integrated_lufs",
        "LRA:": "lra",
        "Peak:": "true_peak_db",
        "Threshold:": "threshold_lufs",
    }
    for line in tail.splitlines():
        for prefix, key in mapping.items():
            if prefix in line:
                try:
                    value = float(line.split(prefix)[1].strip().split()[0])
                except (IndexError, ValueError):
                    continue
                summary.setdefault(key, value)
    return summary


def escape_filter_text(text: str) -> str:
    """Escape text destined for an ffmpeg filter argument."""
    replacements = {
        "\\": "\\\\",
        ":": "\\:",
        "'": "\\'",
        "[": "\\[",
        "]": "\\]",
        ",": "\\,",
        "%": "\\%",
    }
    return "".join(replacements.get(char, char) for char in text)


def concat_demuxer(entries: Sequence[tuple[Path, float]]) -> Path:
    """Write an ffmpeg concat list file for ``(path, duration)`` pairs."""
    lines = ["ffconcat version 1.0"]
    for path, duration in entries:
        lines.append(f"file '{Path(path).as_posix()}'")
        lines.append(f"duration {duration:.6f}")
    if entries:
        lines.append(f"file '{Path(entries[-1][0]).as_posix()}'")
    target = Path(entries[0][0]).parent / "concat.txt"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def build_command_preview(args: Mapping[str, object] | Sequence[str]) -> str:
    return " ".join(str(value) for value in args) if not isinstance(args, Mapping) else str(dict(args))


__all__ = [
    "build_command_preview",
    "concat_demuxer",
    "escape_filter_text",
    "ffmpeg_path",
    "ffprobe_path",
    "loudness_json",
    "probe_json",
    "require_ffmpeg",
    "require_ffprobe",
    "run_ffmpeg",
    "run_ffmpeg_raw",
    "run_ffprobe",
]