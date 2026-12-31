"""Video-generation stage: pluggable backends (mock / HyperFrames / LTX / Hunyuan / Wan / API)."""

from __future__ import annotations

from app.video_generation.backends import (
    DiffusionVideoProvider,
    HostedApiVideoProvider,
    HunyuanVideoProvider,
    HyperFramesVideoProvider,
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
from app.video_generation.hyperframes import (
    HyperFramesManifest,
    build_manifest,
    build_project,
    find_hyperframes_binary,
    render_storyboard,
    slice_storyboard,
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
    "HyperFramesManifest",
    "HyperFramesVideoProvider",
    "IngestedVideoProvider",
    "LocalComputeBackend",
    "LTXVideoProvider",
    "MockVideoProvider",
    "RemoteNotebookComputeBackend",
    "VideoGenerationService",
    "WanVideoProvider",
    "build_compute_backend",
    "build_manifest",
    "build_project",
    "build_video_generation_service",
    "colab_backend",
    "default_specs",
    "find_hyperframes_binary",
    "kaggle_backend",
    "lightning_backend",
    "render_storyboard",
    "runpod_backend",
    "slice_storyboard",
]