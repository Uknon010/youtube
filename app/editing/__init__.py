"""Editing stage: ffmpeg editor, music beds, timeline assembly."""

from __future__ import annotations

from app.editing.ffmpeg_editor import FFmpegEditor, MockEditor, build_timeline
from app.editing.music import LibraryMusicProvider, MockMusicProvider, assert_usable
from app.editing.service import EditingService, build_editing_service

__all__ = [
    "EditingService",
    "FFmpegEditor",
    "LibraryMusicProvider",
    "MockEditor",
    "MockMusicProvider",
    "assert_usable",
    "build_editing_service",
    "build_timeline",
]