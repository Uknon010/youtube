"""Thumbnail stage.

Thumbnails are the highest-leverage 60KB in the whole pipeline, so they get their
own stage with its own copy generation (via the LLM), a strong-contrast layout,
and a deliberate absence of anything that looks like a frame grab: text must be
readable at 210px wide on a phone.

The default renderer is Pillow-based and free. A diffusion/Img2Img backend can be
plugged in later through the same stage boundary.
"""

from __future__ import annotations

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from app.core.config import Config
from app.core.enums import Capability
from app.core.logging import get_logger
from app.core.providers.base import LLMMessage, LLMProvider, LLMRequest
from app.core.providers.registry import get_typed
from app.core.types import Storyboard, Thumbnail
from app.scripting.prompts import LLMThumbnailCopy, SYSTEM_TELEVISION
from app.visuals.mock_image import _load_font, gradient_png, palette_for_theme

_logger = get_logger("thumbnails.generator")

W, H = 1280, 720
_SAFE = 0.06


class ThumbnailGenerator:
    """Renders a 1280x720 thumbnail with headline + subhead + palette."""

    def __init__(self, llm: LLMProvider, config: Config) -> None:
        self.llm = llm
        self.config = config

    def generate(
        self,
        *,
        topic: str,
        title: str,
        storyboard: Storyboard,
        output_path: Path,
    ) -> Thumbnail:
        copy = self._copy(topic, title)
        image = self._render(copy, storyboard)
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output, format="PNG", optimize=True)
        _logger.info(
            "thumbnail rendered",
            extra={"path": str(output), "headline": copy.headline, "size": f"{W}x{H}"},
        )
        return Thumbnail(
            path=str(output),
            width=W,
            height=H,
            provider="pillow",
            headline=copy.headline,
            subhead=copy.subhead,
            palette=tuple(copy.palette),
        )

    # ------------------------------------------------------------------ #
    def _copy(self, topic: str, title: str) -> LLMThumbnailCopy:
        request = LLMRequest(
            messages=[
                LLMMessage(role="system", content=SYSTEM_TELEVISION),
                LLMMessage(
                    role="user",
                    content=(
                        f"TASK: thumbnail_copy\n"
                        f"topic: {topic}\n"
                        f"title: {title}\n\n"
                        "Write a YouTube Shorts thumbnail.\n"
                        "headline: at most 4 words, UPPERCASE, punchy, no clickbait lies.\n"
                        "subhead: at most 5 words, lowercase, complements the headline.\n"
                        "palette: 3 hex colours with strong contrast.\n"
                        "Return JSON: headline, subhead, palette[]."
                    ),
                ),
            ],
            temperature=0.7,
            json_mode=True,
            seed=self.config.pipeline.seed,
        )
        return self.llm.structured(request, LLMThumbnailCopy)

    def _render(self, copy: LLMThumbnailCopy, storyboard: Storyboard) -> Image.Image:
        palette = _hex_palette(copy.palette) or palette_for_theme(storyboard.global_style)
        base = gradient_png(W, H, palette)
        base = ImageEnhance.Contrast(base).enhance(1.15)

        overlay = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)
        band_top = int(H * 0.42)
        draw.rectangle([0, band_top, W, H], fill=(8, 12, 22, 200))

        headline = (copy.headline or storyboard.topic.upper()).upper()
        subhead = copy.subhead or ""
        font_head = _load_font(int(W * 0.085))
        font_sub = _load_font(int(W * 0.042))

        head_lines = _wrap(headline, font_head, int(W * (1 - 2 * _SAFE)))
        y = band_top + int(H * 0.05)
        for line in head_lines:
            draw.text((int(W * _SAFE), y), line, font=font_head, fill=(255, 255, 255, 255), stroke_width=6, stroke_fill=(10, 14, 24, 255))
            y += int(W * 0.105)
        if subhead:
            draw.text((int(W * _SAFE), y + int(H * 0.03)), subhead.lower(), font=font_sub, fill=tuple(palette[2]) + (255,))

        accent_h = int(H * 0.016)
        draw.rectangle([0, band_top, W, band_top + accent_h], fill=tuple(palette[2]) + (255,))
        return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def _hex_palette(values: list[str]) -> list[tuple[int, int, int]]:
    parsed: list[tuple[int, int, int]] = []
    for value in values[:3]:
        cleaned = value.strip().lstrip("#")
        if len(cleaned) == 6:
            try:
                parsed.append(tuple(int(cleaned[i : i + 2], 16) for i in (0, 2, 4)))
            except ValueError:
                continue
    return parsed


def _wrap(text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if font.getlength(candidate) <= max_width or not current:
            current = candidate
        else:
            lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines[:3]


def build_thumbnail_generator(config: Config, llm: LLMProvider | None = None) -> ThumbnailGenerator:
    provider = llm or get_typed(Capability.LLM, config.providers.llm, LLMProvider)
    return ThumbnailGenerator(provider, config)


def write_thumbnail_metadata(thumbnail: Thumbnail, output_dir: Path) -> Path:
    target = output_dir / "thumbnail.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(thumbnail.to_dict(), indent=2), encoding="utf-8")
    return target


__all__ = ["ThumbnailGenerator", "build_thumbnail_generator", "write_thumbnail_metadata"]