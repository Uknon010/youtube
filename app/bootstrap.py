"""Provider bootstrap: import every module that registers implementations.

The registry is populated at import time, so any entry point that *lists* or
*resolves* providers must import the implementation packages first. Pipeline
stages do this implicitly through their own imports; CLI and tooling use
:func:`ensure_providers`.

Kept explicit (rather than auto-discovery) because import order and side
effects should be visible, and cycles should be impossible by construction.
"""

from __future__ import annotations

import importlib

_MODULES: tuple[str, ...] = (
    "app.scripting",       # registers llm: mock
    "app.research",        # registers research: mock, wikipedia, rss, wikipedia+mock
    "app.voice",           # registers tts: mock, piper, elevenlabs
    "app.visuals",         # registers image: mock, sd15, sdxl, comfyui, stability
    "app.video_generation",  # registers video: mock, ltx, hunyuan, wan, api
    "app.editing",         # registers editor: ffmpeg, mock; music: mock, library
    "app.publishing",      # registers publishing: mock, youtube
    "app.analytics",       # registers analytics: mock, youtube
    "app.storage",         # registers storage: local
)


def ensure_providers() -> None:
    """Idempotently import every provider-registration module."""
    for module_name in _MODULES:
        importlib.import_module(module_name)


__all__ = ["ensure_providers"]