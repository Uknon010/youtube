#!/usr/bin/env python3
"""Environment verification for youtube-ai-factory.

Run standalone:  python scripts/verify_env.py
Reports OS, Python, ffmpeg, disk, memory, GPU and provider registrations.
Exits non-zero only when a Phase-1 hard requirement (ffmpeg) is missing.
"""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import load_config  # noqa: E402
from app.core.enums import Capability  # noqa: E402


def main() -> int:
    config = load_config(dotenv=False)
    failures: list[str] = []

    def check(name: str, ok: bool, detail: str, hard: bool = False) -> None:
        print(f"{'OK  ' if ok else 'FAIL':<5} {name:<18} {detail}")
        if not ok and hard:
            failures.append(name)

    print("== environment " + "=" * 64)
    check("os", True, f"{platform.system()} {platform.release()} ({platform.machine()})")
    check("python", sys.version_info >= (3, 11), f"{platform.python_version()}", hard=True)

    ffmpeg = shutil.which("ffmpeg") or _imageio_ffmpeg()
    check("ffmpeg", bool(ffmpeg), ffmpeg or "missing (apt-get install ffmpeg)", hard=True)
    ffprobe = shutil.which("ffprobe")
    check("ffprobe", bool(ffprobe), ffprobe or "missing (apt-get install ffmpeg)")

    try:
        import PIL

        check("pillow", True, PIL.__version__)
    except ImportError:
        check("pillow", False, "missing (pip install Pillow)", hard=True)

    try:
        import pydantic

        check("pydantic", True, pydantic.__version__)
    except ImportError:
        check("pydantic", False, "missing", hard=True)

    import shutil as _sh

    total, used, free = _sh.disk_usage(Path.cwd())
    check("disk", free / (1024**3) > 5, f"{free / (1024**3):.0f}GB free of {total / (1024**3):.0f}GB")

    print("== providers " + "=" * 66)
    from app.bootstrap import ensure_providers

    ensure_providers()
    from app.core.providers.registry import available

    for capability in Capability:
        names = available(capability)
        chosen = getattr(config.providers, capability.value)
        check(
            f"providers.{capability.value}",
            bool(names) and chosen in names,
            f"selected={chosen} available={','.join(names) or 'none'}",
            hard=True,
        )

    print("== phase-1 policy " + "=" * 58)
    check("video backend is mock", config.video_model.backend == "mock", config.video_model.backend)
    check("weights download off", not config.video_model.download_weights, "download_weights=false")
    check("publishing disabled", not config.pipeline.enable_publishing, "enable_publishing=false")
    check("no youtube credentials", not (config.youtube.client_id or config.youtube.refresh_token), "unset (expected)")
    check("data dir writable", _writable(config.paths.data_root), str(config.paths.data_root), hard=True)

    print("=" * 79)
    if failures:
        print(f"FAILED: {', '.join(failures)}")
        return 1
    print("environment OK for Phase 1")
    return 0


def _imageio_ffmpeg() -> str | None:
    try:
        import imageio_ffmpeg

        path = imageio_ffmpeg.get_ffmpeg_exe()
        return path if Path(path).exists() else None
    except Exception:  # noqa: BLE001
        return None


def _writable(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write-probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


if __name__ == "__main__":
    raise SystemExit(main())