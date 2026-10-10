"""Video-generation stage: pluggable backends (LTX / Hunyuan / Wan / API / mock)."""

from __future__ import annotations

from app.video_generation.backends import (
    DiffusionVideoProvider,
    HostedApiVideoProvider,
    HunyuanVideoProvider,
    LTXVideoProvider,
    WanVideoProvider,
    default_specs,
)
from app.video_generation.compute import (
    BACKEND_FACTORIES,
    ComputeBackend,
    ComputeCapabilities,
    LocalComputeBackend,
    RemoteNotebookComputeBackend,
    build_compute_backend,
    colab_backend,
    kaggle_backend,
    lightning_backend,
    runpod_backend,
)
from app.video_generation.ingested import IngestedVideoProvider
from app.video_generation.mock import MockVideoProvider
from app.video_generation.service import (
    VideoGenerationService,
    build_video_generation_service,
)

__all__ = [
    "BACKEND_FACTORIES",
    "ComputeBackend",
    "ComputeCapabilities",
    "DiffusionVideoProvider",
    "HostedApiVideoProvider",
    "HunyuanVideoProvider",
    "IngestedVideoProvider",
    "LocalComputeBackend",
    "LTXVideoProvider",
    "MockVideoProvider",
    "RemoteNotebookComputeBackend",
    "VideoGenerationService",
    "WanVideoProvider",
    "build_compute_backend",
    "build_video_generation_service",
    "colab_backend",
    "default_specs",
    "kaggle_backend",
    "lightning_backend",
    "runpod_backend",
]