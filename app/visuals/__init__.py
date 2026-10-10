"""Visual asset stage."""

from __future__ import annotations

from app.visuals.backends import (
    ComfyUIImageProvider,
    SD15ImageProvider,
    SDXLImageProvider,
    StabilityImageProvider,
)
from app.visuals.ingested import IngestedImageProvider, ingest_asset
from app.visuals.mock_image import MockImageProvider
from app.visuals.service import VisualService, build_visual_service

__all__ = [
    "ComfyUIImageProvider",
    "IngestedImageProvider",
    "ingest_asset",
    "MockImageProvider",
    "SD15ImageProvider",
    "SDXLImageProvider",
    "StabilityImageProvider",
    "VisualService",
    "build_visual_service",
]