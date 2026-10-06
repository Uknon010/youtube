"""Visual asset stage: turn a storyboard into renderable images.

One image per shot, always at the storyboard's resolution, with a stable seed so
a resumed job reproduces byte-identical frames. Video clips override the still for
shots flagged ``use_generated_video`` in a later stage.
"""

from __future__ import annotations

import json
from pathlib import Path

from app.core.config import Config
from app.core.enums import Capability
from app.core.ids import stable_hash
from app.core.logging import get_logger
from app.core.paths import Paths
from app.core.providers.base import ImageProvider, ImageRequest
from app.core.providers.registry import get_typed
from app.core.types import Storyboard, VisualAsset
from app.visuals.backends import ComfyUIImageProvider  # noqa: F401 - registers backends

_logger = get_logger("visuals.service")


class VisualService:
    """Renders storyboard frames through the configured image provider."""

    def __init__(self, provider: ImageProvider, config: Config) -> None:
        self.provider = provider
        self.config = config

    def render(self, storyboard: Storyboard, *, job_id: str, seed: int | None = None) -> tuple[VisualAsset, ...]:
        paths: Paths = self.config.paths
        target_dir = paths.sub("visuals", job_id, "")
        assets: list[VisualAsset] = []
        for shot in storyboard.shots:
            shot_seed = (seed if seed is not None else self.config.pipeline.seed)
            if shot_seed is None:
                shot_seed = stable_hash(storyboard.topic, shot.shot_id) % (2**31)
            output = target_dir / f"{shot.shot_id}.png"
            result = self.provider.generate(
                ImageRequest(
                    prompt=shot.visual_prompt,
                    output_path=output,
                    negative_prompt=shot.negative_prompt,
                    width=storyboard.width,
                    height=storyboard.height,
                    seed=int(shot_seed),
                    style=shot.visual_style,
                    extra={"caption": shot.on_screen_text, "label": shot.beat_label},
                )
            )
            assets.append(
                VisualAsset(
                    shot_id=shot.shot_id,
                    path=str(result.image_path),
                    width=result.width,
                    height=result.height,
                    provider=result.provider,
                    model=result.model,
                    prompt=shot.visual_prompt,
                    seed=result.seed,
                )
            )
            _logger.debug(
                "shot rendered",
                extra={"shot": shot.shot_id, "path": str(result.image_path), "provider": result.provider},
            )

        (target_dir / "index.json").write_text(
            json.dumps([asset.to_dict() for asset in assets], indent=2), encoding="utf-8"
        )
        _logger.info(
            "visuals rendered",
            extra={"shots": len(assets), "dir": str(target_dir), "provider": self.provider.name},
        )
        return tuple(assets)


def build_visual_service(config: Config, provider: ImageProvider | None = None) -> VisualService:
    chosen = provider or get_typed(Capability.IMAGE, config.providers.image, ImageProvider)
    return VisualService(chosen, config)


__all__ = ["VisualService", "build_visual_service"]