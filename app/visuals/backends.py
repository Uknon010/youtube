"""Diffusion image backends (Phase 2+, GPU + weights required).

They are registered now and raise a precise ``NotImplementedYetError`` so the
plumbing is proven by tests before any checkpoint is downloaded. Each backend
implements the same :class:`ImageProvider` contract, so enabling one is a config
change only.
"""

from __future__ import annotations

from pathlib import Path

from app.core.enums import Capability
from app.core.errors import NotImplementedYetError, ProviderDisabledError
from app.core.logging import get_logger
from app.core.providers.base import ImageProvider, ImageRequest, ImageResult
from app.core.providers.registry import register

_logger = get_logger("visuals.backends")

_NOT_IMPLEMENTED = NotImplementedYetError


class _DiffusionImageProvider(ImageProvider):
    """Shared guard rails for local diffusion backends."""

    name = "diffusion"
    default_model = ""

    def __init__(self, *, checkpoint: str = "", device: str = "cuda", allow_download: bool = False) -> None:
        self.checkpoint = checkpoint
        self.device = device
        self.allow_download = allow_download
        self._pipeline = None

    def _guard(self) -> None:
        if self.checkpoint and Path(self.checkpoint).exists():
            return
        raise ProviderDisabledError(
            f"{self.name} needs a local checkpoint on disk. Set YAF_IMAGE_MODEL_CHECKPOINT "
            f"(currently {self.checkpoint!r}) or pass allow_download=True once you accept the "
            "multi-GB download."
        )

    def load(self) -> None:
        """Import diffusers and instantiate the pipeline (Phase 2 work)."""
        raise _NOT_IMPLEMENTED(
            f"{self.name} pipeline construction is Phase 2 work; "
            "implement load()/generate() against the diffusers API."
        )

    def generate(self, request: ImageRequest) -> ImageResult:
        self._guard()
        raise _NOT_IMPLEMENTED(f"{self.name} generation is not implemented yet")

    def health(self) -> tuple[bool, str]:
        if self._pipeline is not None:
            return True, f"{self.name} pipeline loaded"
        if not self.checkpoint:
            return False, "no checkpoint configured"
        if not Path(self.checkpoint).exists():
            return False, f"checkpoint not found at {self.checkpoint}"
        return True, f"{self.name} ready to load (not yet loaded)"


@register(Capability.IMAGE, "sd15", description="Stable Diffusion 1.5 via diffusers (GPU)")
class SD15ImageProvider(_DiffusionImageProvider):
    """Cheapest usable diffusion image model; good Phase 2 first target."""

    name = "sd15"
    default_model = "runwayml/stable-diffusion-v1-5"


@register(Capability.IMAGE, "sdxl", description="Stable Diffusion XL base via diffusers (GPU)")
class SDXLImageProvider(_DiffusionImageProvider):
    """Higher quality stills; needs ~8GB VRAM in fp16."""

    name = "sdxl"
    default_model = "stabilityai/stable-diffusion-xl-base-1.0"


@register(Capability.IMAGE, "comfyui", description="ComfyUI HTTP API (local, any checkpoint)")
class ComfyUIImageProvider(_DiffusionImageProvider):
    """Talks to a running ComfyUI server; the most flexible long-term choice."""

    name = "comfyui"

    def __init__(self, *, base_url: str = "http://127.0.0.1:8188", checkpoint: str = "", device: str = "cuda") -> None:
        super().__init__(checkpoint=checkpoint, device=device)
        self.base_url = base_url.rstrip("/")

    def generate(self, request: ImageRequest) -> ImageResult:
        raise _NOT_IMPLEMENTED(
            "ComfyUI integration is Phase 2 work: POST the graph to /prompt and poll /history."
        )

    def health(self) -> tuple[bool, str]:
        try:
            import requests

            response = requests.get(f"{self.base_url}/system_stats", timeout=3)
            return response.ok, f"ComfyUI at {self.base_url} responded {response.status_code}"
        except Exception as exc:  # noqa: BLE001 - health probe must never raise
            return False, f"ComfyUI unreachable at {self.base_url} ({exc})"


@register(Capability.IMAGE, "stability", description="Stability AI platform API (paid key)")
class StabilityImageProvider(_DiffusionImageProvider):
    """Hosted image API. Requires a key; free credits exist but it is not ₹0 forever."""

    name = "stability"

    def __init__(self, *, api_key: str = "", base_url: str = "https://api.stability.ai/v2") -> None:
        super().__init__()
        self.api_key = api_key
        self.base_url = base_url

    def generate(self, request: ImageRequest) -> ImageResult:
        raise ProviderDisabledError("Stability API needs STABILITY_API_KEY; use the mock or a local backend.")

    def health(self) -> tuple[bool, str]:
        return (bool(self.api_key), "STABILITY_API_KEY present" if self.api_key else "STABILITY_API_KEY not set")


__all__ = [
    "ComfyUIImageProvider",
    "SD15ImageProvider",
    "SDXLImageProvider",
    "StabilityImageProvider",
]