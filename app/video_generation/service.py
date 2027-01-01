"""Video-generation stage service.

One clip per storyboard shot flagged ``use_generated_video``, rendered through
whichever :class:`VideoProvider` config selects. The service contains no
model-specific logic, which is what keeps LTX / Hunyuan / Wan / hosted APIs
interchangeable: it builds a :class:`VideoModelSpec` from config, hands it to the
provider, and records the result.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.core.config import Config
from app.core.enums import Capability
from app.core.errors import ProviderDisabledError, ProviderError
from app.core.logging import get_logger
from app.core.providers.base import (
    VideoClipRequest,
    VideoClipResult,
    VideoModelSpec,
    VideoProvider,
)
from app.core.providers.registry import get_typed
from app.core.types import CaptionSet, Narration, Shot, Storyboard, VideoClip, VisualAsset
from app.video_generation.backends import default_specs
from app.video_generation.compute import build_compute_backend, seed_for_shot
from app.video_generation.hyperframes import resolve_style

_logger = get_logger("video_generation.service")


class VideoGenerationService:
    """Renders motion clips for selected shots via the configured backend."""

    def __init__(self, provider: VideoProvider, config: Config, spec: VideoModelSpec | None = None) -> None:
        self.provider = provider
        self.config = config
        self.spec = spec or self._spec_from_config()
        if hasattr(self.provider, "spec"):
            self.provider.spec = self.spec

    def _spec_from_config(self) -> VideoModelSpec:
        backend = self.config.effective_video_backend
        template = default_specs().get(backend, VideoModelSpec(model_id=backend, backend=backend))
        extra = dict(template.extra)
        extra.update(self.config.video_model.extra)
        if backend == "hyperframes":
            fps = max(1, self.config.media.fps)
            extra["style"] = resolve_style(self.config.video_model.style, extra=extra)
            return VideoModelSpec(
                model_id=self.config.video_model.checkpoint or template.model_id,
                backend=backend,
                device="cpu",
                dtype=self.config.video_model.dtype,
                num_frames=max(fps, int(self.config.media.max_duration_seconds * fps)),
                fps=fps,
                width=self.config.media.width,
                height=self.config.media.height,
                steps=0,
                guidance_scale=0.0,
                seed=self.config.video_model.seed,
                extra=extra,
            )
        device = "cpu" if backend == "mock" else self.config.video_model.device
        return VideoModelSpec(
            model_id=self.config.video_model.resolved_checkpoint() or template.model_id,
            backend=backend,
            device=device,
            dtype=self.config.video_model.dtype,
            num_frames=self.config.video_model.num_frames,
            fps=self.config.video_model.fps,
            width=self.config.video_model.width,
            height=self.config.video_model.height,
            steps=self.config.video_model.steps,
            guidance_scale=self.config.video_model.guidance_scale,
            seed=self.config.video_model.seed,
            checkpoint=self.config.video_model.checkpoint,
            allow_weight_download=self.config.video_model.download_weights,
            extra=extra,
        )

    def render_clips(
        self,
        storyboard: Storyboard,
        visuals: tuple[VisualAsset, ...],
        *,
        job_id: str,
        captions: CaptionSet | None = None,
        narration: Narration | None = None,
    ) -> tuple[VideoClip, ...]:
        """Generate a clip for every shot that requests one.

        Still images are passed as conditioning when the backend supports it, so
        the generated motion is anchored to the storyboard frame.
        """
        if self.provider.supports("full_storyboard"):
            targets = list(storyboard.shots)
        else:
            targets = [shot for shot in storyboard.shots if shot.use_generated_video]
        if not targets:
            _logger.info("no shots request generated video", extra={"job_id": job_id})
            return ()

        if self.config.video_model.max_shots > 0:
            targets = targets[: self.config.video_model.max_shots]

        if self.provider.supports("full_storyboard"):
            return self._render_full_storyboard_clips(
                storyboard, targets, visuals, job_id=job_id, captions=captions, narration=narration
            )

        by_shot = {asset.shot_id: asset for asset in visuals}
        target_dir = self.config.paths.sub("clips", job_id, "")
        clips: list[VideoClip] = []

        for shot in targets:
            conditioning: Path | None = None
            asset = by_shot.get(shot.shot_id)
            if asset is not None and self.provider.supports("image_conditioning"):
                conditioning = Path(asset.path)

            seconds = min(shot.duration_seconds, self.spec.duration_seconds)
            frames = max(8, int(seconds * self.spec.fps))
            output = target_dir / f"{shot.shot_id}.mp4"
            request = VideoClipRequest(
                prompt=shot.visual_prompt,
                output_path=output,
                negative_prompt=shot.negative_prompt,
                width=self.spec.width,
                height=self.spec.height,
                num_frames=frames,
                fps=self.spec.fps,
                seed=seed_for_shot(storyboard.topic, shot.shot_id),
                steps=self.spec.steps,
                guidance_scale=self.spec.guidance_scale,
                image_conditioning=conditioning,
                spec=self.spec,
                extra={
                    "shot": shot.to_dict(),
                    "topic": storyboard.topic,
                    "palette": list(storyboard.palette),
                    "global_style": storyboard.global_style,
                },
            )
            result = self.provider.generate(request)
            clips.append(
                VideoClip(
                    shot_id=shot.shot_id,
                    path=str(result.video_path),
                    duration_seconds=result.duration_seconds,
                    fps=result.fps,
                    width=result.width,
                    height=result.height,
                    provider=result.provider,
                    model=result.model_id,
                    prompt=shot.visual_prompt,
                    seed=result.seed,
                )
            )
            _logger.info(
                "clip generated",
                extra={
                    "job_id": job_id,
                    "shot": shot.shot_id,
                    "provider": result.provider,
                    "seconds": result.duration_seconds,
                    "conditioned": conditioning is not None,
                },
            )

        index = target_dir / "index.json"
        index.write_text(json.dumps([clip.to_dict() for clip in clips], indent=2), encoding="utf-8")
        _logger.info("clips generated", extra={"job_id": job_id, "clips": len(clips)})
        return tuple(clips)

    def _render_full_storyboard_clips(
        self,
        storyboard: Storyboard,
        targets: list[Shot],
        visuals: tuple[VisualAsset, ...],
        *,
        job_id: str,
        captions: CaptionSet | None = None,
        narration: Narration | None = None,
    ) -> tuple[VideoClip, ...]:
        """Render selected shots in one full-timeline pass and keep it intact.

        Code-rendering backends own the exact storyboard timing, overlays and
        kinetic captions in a single HyperFrames composition. Splitting that MP4
        per shot would re-encode it with libx264, so the editing stage consumes
        the finished file directly as a passthrough source and only muxes audio
        (or burns an optional subtitle overlay when explicitly requested).
        """
        renderer = getattr(self.provider, "render_storyboard", None)
        if renderer is None:
            raise ProviderError(self.provider.name, "provider does not implement render_storyboard")
        cursor = 0.0
        relative_shots = []
        for shot in targets:
            relative_shots.append(shot.model_copy(update={"start_seconds": round(cursor, 3)}))
            cursor += shot.duration_seconds
        relative = storyboard.model_copy(update={"shots": tuple(relative_shots)})

        target_dir = self.config.paths.sub("clips", job_id, "")
        target_dir.mkdir(parents=True, exist_ok=True)
        full_output = target_dir / f"{job_id}-hyperframes.mp4"
        project_dir = target_dir / f"{job_id}-hyperframes"
        renderer_kwargs: dict[str, object] = {
            "output_path": full_output,
            "fps": self.spec.fps,
            "project_dir": project_dir,
        }
        if captions is not None:
            renderer_kwargs["caption_set"] = captions
        if self.spec.extra.get("style"):
            renderer_kwargs["style"] = self.spec.extra["style"]
        if narration is not None:
            renderer_kwargs["narration"] = narration
            renderer_kwargs["word_timestamps"] = tuple(narration.word_timestamps)
        rendered: VideoClipResult = renderer(relative, visuals, **renderer_kwargs)

        clip = VideoClip(
            shot_id="full-storyboard",
            path=str(rendered.video_path),
            duration_seconds=rendered.duration_seconds,
            fps=rendered.fps,
            width=rendered.width,
            height=rendered.height,
            provider=rendered.provider,
            model=rendered.model_id,
            prompt=storyboard.topic,
            seed=rendered.seed,
            full_storyboard=True,
        )
        clips = [clip]
        index = target_dir / "index.json"
        index.write_text(json.dumps([clip.to_dict() for clip in clips], indent=2), encoding="utf-8")
        _logger.info(
            "full-storyboard clip generated (passthrough)",
            extra={"job_id": job_id, "clips": len(clips), "provider": rendered.provider},
        )
        return tuple(clips)

    def render_storyboard(
        self,
        storyboard: Storyboard,
        visuals: tuple[VisualAsset, ...] = (),
        *,
        job_id: str,
        output_path: Path | None = None,
        include_audio: bool = True,
        captions: CaptionSet | None = None,
        style: str | None = None,
        word_timestamps: tuple[tuple[float, float], ...] = (),
    ) -> VideoClipResult:
        """Render the whole storyboard to one finished MP4 with captions and audio."""
        renderer = getattr(self.provider, "render_storyboard", None)
        if renderer is None:
            raise ProviderError(self.provider.name, "provider does not implement render_storyboard")
        target = output_path or self.config.paths.job_dir(job_id) / f"{job_id}-hyperframes.mp4"
        narration = self.config.paths.sub("audio", job_id, "narration.wav") if include_audio else None
        music = self.config.paths.sub("audio", job_id, "music_bed.wav") if include_audio else None
        kwargs: dict[str, object] = {
            "output_path": target,
            "narration_path": narration if narration and narration.is_file() else None,
            "music_path": music if music and music.is_file() else None,
            "music_gain_db": self.config.media.music_gain_db,
            "fps": self.spec.fps,
            "project_dir": target.parent / f"{target.stem}-hyperframes",
        }
        if captions is not None:
            kwargs["caption_set"] = captions
        if style is not None or self.spec.extra.get("style"):
            kwargs["style"] = resolve_style(style or self.spec.extra.get("style"))
        if word_timestamps:
            kwargs["word_timestamps"] = word_timestamps
        return renderer(storyboard, visuals, **kwargs)

    def ensure_ready(self) -> None:
        """Fail fast when the backend cannot run in this environment.

        Phase 1's mock backend and code-rendering backends are CPU-only and
        always ready; diffusion backends check GPU + checkpoint presence here
        so a job never dies half-way through a render.
        """
        healthy, message = self.provider.health()
        if not healthy:
            raise ProviderDisabledError(
                f"video backend '{self.provider.name}' is not usable: {message}"
            )
        if getattr(self.provider, "requires_gpu", False):
            compute = build_compute_backend(self.config.compute)
            compute.require_gpu()
            self.provider.prepare(self.spec)


def build_video_generation_service(config: Config) -> VideoGenerationService:
    """Resolve the configured backend; spec wiring happens in the service."""
    backend = config.effective_video_backend
    provider = get_typed(Capability.VIDEO, backend, VideoProvider)
    return VideoGenerationService(provider=provider, config=config)


__all__ = ["VideoGenerationService", "build_video_generation_service"]