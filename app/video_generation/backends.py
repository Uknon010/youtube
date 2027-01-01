"""Pluggable video-generation backends: LTX, Hunyuan, Wan, and hosted APIs.

This module is the concrete expression of the roadmap's most important decision:
*the video backend is a provider, not a hard-coded model.*

Every backend implements :class:`~app.core.providers.base.VideoProvider` and is
constructed from a single :class:`VideoModelSpec`. Nothing else in the codebase
knows which model is in use. Consequences:

* LTX, Hunyuan and Wan differ only in the value of ``spec.backend``/``checkpoint``,
  plus their own ``load_pipeline``/``generate`` implementations,
* a hosted API is just another backend with no weights at all,
* ``VideoGenerationService`` is model-agnostic, so a new model needs no pipeline
  changes - only a new provider class registered here.

All four are **registered but not implemented** on purpose. Phase 1 downloads no
weights and runs no GPU inference; the backends fail with an explicit, actionable
error instead of pretending to work. Phase 2 implements ``load_pipeline`` +
``generate`` and flips ``YAF_VIDEO_PROVIDER`` to switch models.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from app.core.enums import Capability, ComputeProvider
from app.core.errors import NotImplementedYetError, ProviderDisabledError
from app.core.ffmpeg import ffmpeg_path, ffprobe_path
from app.core.ids import stable_hash
from app.core.logging import get_logger
from app.core.providers.base import (
    VideoClipRequest,
    VideoClipResult,
    VideoModelSpec,
    VideoProvider,
)
from app.core.providers.registry import register
from app.core.types import CaptionSet, Narration, Shot, Storyboard
from app.video_generation.hyperframes import (
    build_manifest,
    build_project,
    find_hyperframes_binary,
    render_project,
    resolve_style,
)
from app.video_generation.hyperframes import render_storyboard as render_hyperframes_storyboard

_logger = get_logger("video_generation.backends")


class DiffusionVideoProvider(VideoProvider):
    """Base class for local diffusers-based text-to-video backends.

    Subclasses only need to describe themselves via ``backend_id``/``default_model``
    and (in Phase 2) implement :meth:`load_pipeline` and :meth:`generate`.
    """

    #: Registry name, e.g. ``ltx``.
    backend_id: str = "diffusion"
    #: diffusers pipeline class path, used by the Phase 2 implementation.
    pipeline_class: str = ""
    #: Upstream repository, recorded for provenance in the asset manifest.
    reference: str = ""
    #: Rough VRAM requirement, surfaced by ``main.py doctor``.
    min_vram_gb: int = 0
    requires_gpu = True

    def __init__(self, spec: VideoModelSpec | None = None) -> None:
        self.spec = spec or default_specs().get(self.backend_id) or VideoModelSpec(
            model_id=self.backend_id, backend=self.backend_id
        )
        self._pipeline = None

    def load_pipeline(self) -> object:  # pragma: no cover - Phase 2
        """Instantiate the diffusers pipeline (Phase 2 implementation point)."""
        raise NotImplementedYetError(
            f"{self.backend_id} pipeline loading is Phase 2 work. "
            f"Expected diffusers class: {self.pipeline_class or 'unknown'}"
        )

    def generate(self, request: VideoClipRequest) -> VideoClipResult:  # pragma: no cover - Phase 2
        """Run the text-to-video pipeline (Phase 2 implementation point)."""
        raise NotImplementedYetError(
            f"{self.backend_id} generation is Phase 2 work; see docs/ARCHITECTURE.md "
            "section 'Video backend swap'."
        )

    def prepare(self, spec: VideoModelSpec) -> None:
        """Download weights only when explicitly allowed.

        Guard order matters: no GPU -> no download -> no wasted bandwidth.
        """
        self.spec = spec
        if not spec.allow_weight_download:
            return
        checkpoint = Path(spec.checkpoint) if spec.checkpoint else None
        if checkpoint and checkpoint.exists():
            return
        if not spec.device.startswith("cuda"):
            raise ProviderDisabledError(
                f"{self.backend_id} refuses to download weights onto a non-CUDA device "
                f"(device={spec.device!r}). Set YAF_VIDEO_DIFFUSION_OFFLOAD=false only on a GPU host."
            )
        _logger.info(
            "weight download requested",
            extra={"backend": self.backend_id, "checkpoint": spec.checkpoint, "model": spec.model_id},
        )
        self.download_weights(spec)

    def download_weights(self, spec: VideoModelSpec) -> Path:  # pragma: no cover - Phase 2
        """Fetch the checkpoint from HuggingFace into the local cache."""
        raise NotImplementedYetError(
            f"{self.backend_id} weight download is Phase 2 work (snapshot_download)."
        )

    def teardown(self) -> None:
        self._pipeline = None
        try:
            import gc

            import torch  # type: ignore[import-not-found]

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - teardown must never raise
            pass

    def health(self) -> tuple[bool, str]:
        checkpoint = self.spec.checkpoint
        if not checkpoint:
            return False, f"{self.backend_id}: no checkpoint configured"
        if not Path(checkpoint).exists():
            return False, f"{self.backend_id}: checkpoint not found at {checkpoint}"
        if not self.spec.device.startswith("cuda"):
            return False, f"{self.backend_id}: device {self.spec.device!r} is not CUDA"
        return True, f"{self.backend_id}: checkpoint present on {self.spec.device}"

    def describe(self) -> dict[str, object]:
        return {
            "backend": self.backend_id,
            "model": self.spec.model_id,
            "checkpoint": self.spec.checkpoint,
            "min_vram_gb": self.min_vram_gb,
            "reference": self.reference,
            "diffusion_offload": self.spec.extra.get("diffusion_offload", False),
            "compute": self.spec.compute.value,
        }

    @staticmethod
    def seed_for(request: VideoClipRequest) -> int:
        if request.seed is not None:
            return int(request.seed)
        return stable_hash(request.prompt, "video") % (2**31)


# --------------------------------------------------------------------------- #
# LTX
# --------------------------------------------------------------------------- #
@register(
    Capability.VIDEO,
    "ltx",
    description="LTX-Video (Lightricks) text-to-video via diffusers - 768x1344 @ 24fps",
)
class LTXVideoProvider(DiffusionVideoProvider):
    """Lightricks LTX-Video.

    Chosen as the default Phase 2 target because it is fast, openly licensed for
    research/commercial use and produces 9:16-friendly resolutions (768x1344)
    at a comfortable 24-30 fps on a single 24GB GPU.
    """

    backend_id = "ltx"
    pipeline_class = "diffusers.LTXVideoPipeline"
    reference = "https://huggingface.co/Lightricks/LTX-Video"
    min_vram_gb = 16
    capabilities = frozenset({"text_to_video", "image_conditioning"})


# --------------------------------------------------------------------------- #
# Hunyuan
# --------------------------------------------------------------------------- #
@register(
    Capability.VIDEO,
    "hunyuan",
    description="HunyuanVideo (Tencent) text-to-video via diffusers - larger, cinematic",
)
class HunyuanVideoProvider(DiffusionVideoProvider):
    """Tencent HunyuanVideo.

    Higher fidelity and motion coherence than LTX at the cost of substantially more
    VRAM and latency. Selected by ``YAF_VIDEO_PROVIDER=hunyuan`` with no code
    change; the pipeline switches the default spec accordingly.
    """

    backend_id = "hunyuan"
    pipeline_class = "diffusers.HunyuanVideoPipeline"
    reference = "https://github.com/Tencent-Hunyuan/HunyuanVideo"
    min_vram_gb = 40
    capabilities = frozenset({"text_to_video"})


# --------------------------------------------------------------------------- #
# Wan
# --------------------------------------------------------------------------- #
@register(
    Capability.VIDEO,
    "wan",
    description="Wan2.1 (Alibaba) text-to-video via diffusers - strong prompt adherence",
)
class WanVideoProvider(DiffusionVideoProvider):
    """Alibaba Wan2.1.

    Notably good text adherence, which matters because on-screen text is baked in
    by the caption stage rather than the model. Swap-in replacement for LTX when
    prompt fidelity matters more than latency.
    """

    backend_id = "wan"
    pipeline_class = "diffusers.WanPipeline"
    reference = "https://github.com/Wan-Video/Wan2.1"
    min_vram_gb = 24
    capabilities = frozenset({"text_to_video", "image_conditioning"})


# --------------------------------------------------------------------------- #
# Hosted API
# --------------------------------------------------------------------------- #
@register(
    Capability.VIDEO,
    "api",
    description="Hosted video-generation API (no local weights, needs a token)",
)
class HostedApiVideoProvider(VideoProvider):
    """External video API (Replicate / fal / a self-hosted inference server).

    The escape hatch that keeps the zero-GPU path open: no weights, no CUDA, but
    usage-based pricing. Enabled with ``YAF_VIDEO_PROVIDER=api`` plus a base URL
    and token.
    """

    name = "api"
    capabilities = frozenset({"text_to_video", "image_conditioning", "no_weights"})
    reference = "provider-agnostic"

    def __init__(self, spec: VideoModelSpec | None = None) -> None:
        self.spec = spec or VideoModelSpec(model_id="hosted", backend="api")

    def generate(self, request: VideoClipRequest) -> VideoClipResult:
        if not self.spec.base_url:
            raise ProviderDisabledError(
                "hosted video API selected but YAF_COMPUTE_BASE_URL is empty"
            )
        raise NotImplementedYetError(
            "hosted video API adapter is Phase 2 work: POST the prompt to "
            f"{self.spec.base_url}, poll for completion, download the clip."
        )

    def health(self) -> tuple[bool, str]:
        return bool(self.spec.base_url), (
            f"hosted API at {self.spec.base_url}" if self.spec.base_url else "YAF_COMPUTE_BASE_URL not set"
        )


@register(
    Capability.VIDEO,
    "hyperframes",
    description="Local HTML/GSAP code rendering via HyperFrames (CPU, no weights, $0)",
)
class HyperFramesVideoProvider(VideoProvider):
    """Deterministic 9:16 code rendering from storyboard timing and local assets."""

    name = "hyperframes"
    model_id = "hyperframes-code-render-v1"
    capabilities = frozenset(
        {"text_to_video", "still_to_clip", "image_conditioning", "full_storyboard", "code_render", "no_weights"}
    )
    requires_gpu = False

    def __init__(self, spec: VideoModelSpec | None = None) -> None:
        self.spec = spec or default_specs()["hyperframes"]

    def _quality(self, request: VideoClipRequest | None = None) -> str:
        if request is not None and request.extra.get("quality"):
            return str(request.extra["quality"])
        return str((self.spec.extra or {}).get("quality") or "looks")

    def _style(self, request: VideoClipRequest | None = None) -> str:
        spec_extra = self.spec.extra or {}
        request_style = request.extra.get("style") if request is not None else None
        return resolve_style(request_style, extra=spec_extra)

    @staticmethod
    def _storyboard_from_request(request: VideoClipRequest) -> Storyboard:
        seconds = max(0.5, round(request.num_frames / max(request.fps, 1), 3))
        shot_id = request.output_path.stem or "shot"
        extra = request.extra or {}
        raw_shot = extra.get("shot")
        if isinstance(raw_shot, Shot):
            shot = raw_shot
        elif isinstance(raw_shot, dict):
            shot = Shot.model_validate(raw_shot)
        else:
            headline = request.prompt.strip().splitlines()[0][:72] if request.prompt.strip() else "Storyboard Shot"
            shot = Shot(
                shot_id=shot_id,
                beat_label="hook",
                start_seconds=0.0,
                duration_seconds=seconds,
                visual_prompt=request.prompt or headline,
                on_screen_text=headline,
                motion="zoom_in",
            )
        shot = shot.model_copy(
            update={
                "shot_id": shot_id,
                "start_seconds": 0.0,
                "duration_seconds": seconds,
            }
        )
        portrait = request.height >= request.width
        exact = (request.width * 16 == request.height * 9) or (request.width * 9 == request.height * 16)
        width, height = (request.width, request.height) if exact else ((1080, 1920) if portrait else (1920, 1080))
        raw_palette = extra.get("palette")
        if isinstance(raw_palette, (list, tuple)) and raw_palette:
            palette = tuple(str(color) for color in raw_palette)
        else:
            palette = ("#0F172A", "#38BDF8", "#F472B6")
        topic = str(extra.get("topic") or request.prompt[:120] or "storyboard shot")
        return Storyboard(
            topic=topic,
            shots=(shot,),
            orientation="portrait" if height >= width else "landscape",
            width=width,
            height=height,
            fps=max(1, request.fps),
            global_style=str(extra.get("global_style") or "bold flat vector, high contrast, vertical"),
            palette=palette,
        )

    def generate(self, request: VideoClipRequest) -> VideoClipResult:
        storyboard = self._storyboard_from_request(request)
        visuals: dict[str, Path] = {}
        if request.image_conditioning is not None:
            conditioning = Path(request.image_conditioning)
            if not conditioning.is_file():
                raise ProviderDisabledError(
                    f"hyperframes image conditioning not found: {conditioning}"
                )
            visuals[storyboard.shots[0].shot_id] = conditioning
        manifest = build_manifest(storyboard, visuals, fps=max(1, request.fps), style=self._style(request))
        project_dir = request.output_path.parent / f"{request.output_path.stem}-hyperframes"
        project = build_project(manifest, project_dir)
        return render_project(
            project_dir,
            request.output_path,
            fps=manifest.fps,
            quality=self._quality(request),
            project=project,
        )

    def render_storyboard(
        self,
        storyboard: Storyboard,
        visuals: Any = None,
        *,
        output_path: Path | str,
        narration_path: Path | str | None = None,
        music_path: Path | str | None = None,
        music_gain_db: float = -20.0,
        fps: int | None = None,
        quality: str | None = None,
        project_dir: Path | str | None = None,
        caption_set: CaptionSet | None = None,
        style: str | None = None,
        word_timestamps: tuple[tuple[float, float], ...] = (),
        narration: Narration | None = None,
    ) -> VideoClipResult:
        """Render the whole storyboard in one HyperFrames composition."""
        return render_hyperframes_storyboard(
            storyboard,
            visuals,
            output_path=output_path,
            narration_path=narration_path,
            music_path=music_path,
            music_gain_db=music_gain_db,
            fps=fps,
            quality=quality or self._quality(),
            project_dir=project_dir,
            caption_set=caption_set,
            style=resolve_style(style or (self.spec.extra or {}).get("style")),
            word_timestamps=word_timestamps or None,
            narration=narration,
        )

    def prepare(self, spec: VideoModelSpec) -> None:
        self.spec = spec

    def health(self) -> tuple[bool, str]:
        binary = find_hyperframes_binary()
        if binary is None:
            return False, "hyperframes CLI not found (needs Node >= 22.19; set YAF_HYPERFRAMES_BINARY)"
        if not ffmpeg_path() or not ffprobe_path():
            return False, "hyperframes needs ffmpeg and ffprobe on PATH"
        try:
            from app.video_generation.hyperframes import find_gsap_bundle, run_hyperframes

            if find_gsap_bundle(binary) is None:
                return (
                    False,
                    "hyperframes bundled GSAP not found; install the CLI or set "
                    "YAF_HYPERFRAMES_GSAP_BUNDLE",
                )
            version_output = run_hyperframes(["--version"], project_dir=Path.cwd(), binary=binary, timeout=30)
        except Exception as exc:  # noqa: BLE001 - health probes never raise
            return False, f"hyperframes CLI unavailable: {exc}"
        version = next((line.strip() for line in version_output.splitlines() if "hyperframes" in line.lower()), "")
        return True, f"{version or 'hyperframes CLI'} at {binary} (CPU, no weights)"

    def describe(self) -> dict[str, object]:
        binary = find_hyperframes_binary()
        return {
            "backend": self.name,
            "model": self.spec.model_id,
            "quality": self._quality(),
            "style": self._style(),
            "binary": str(binary) if binary else None,
            "requires_gpu": self.requires_gpu,
        }


def default_specs() -> dict[str, VideoModelSpec]:
    """Per-backend spec templates; the video stage fills in resolution/fps/seed."""
    return {
        "mock": VideoModelSpec(
            model_id="kenburns-v1",
            backend="mock",
            device="cpu",
            num_frames=97,
            fps=24,
            width=768,
            height=1344,
        ),
        "hyperframes": VideoModelSpec(
            model_id="hyperframes-code-render-v1",
            backend="hyperframes",
            device="cpu",
            num_frames=1800,
            fps=30,
            width=1080,
            height=1920,
            steps=0,
            guidance_scale=0.0,
            extra={"quality": "looks", "style": "editorial_bold"},
        ),
        "ltx": VideoModelSpec(
            model_id="Lightricks/LTX-Video",
            backend="ltx",
            device="cuda",
            num_frames=97,
            fps=24,
            width=768,
            height=1344,
            steps=28,
            guidance_scale=3.0,
            compute=ComputeProvider.LOCAL,
            extra={"default_spec": True},
        ),
        "hunyuan": VideoModelSpec(
            model_id="hunyuanvideo",
            backend="hunyuan",
            device="cuda",
            num_frames=129,
            fps=16,
            width=768,
            height=1344,
            steps=50,
            compute=ComputeProvider.LOCAL,
        ),
        "wan": VideoModelSpec(
            model_id="Wan-AI/Wan2.1-T2V-1.3B",
            backend="wan",
            device="cuda",
            num_frames=81,
            fps=16,
            width=832,
            height=480,
            steps=30,
            compute=ComputeProvider.LOCAL,
        ),
        "api": VideoModelSpec(
            model_id="hosted",
            backend="api",
            device="cpu",
            num_frames=81,
            fps=24,
            width=768,
            height=1344,
        ),
    }


__all__ = [
    "DiffusionVideoProvider",
    "HostedApiVideoProvider",
    "HunyuanVideoProvider",
    "HyperFramesVideoProvider",
    "LTXVideoProvider",
    "WanVideoProvider",
    "default_specs",
]