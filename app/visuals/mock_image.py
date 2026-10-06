"""Local, CPU-only image generation for storyboard frames and thumbnails.

This is *not* a diffusion model and does not pretend to be. It renders abstract,
original, deterministic artwork with Pillow: layered gradients, seeded geometric
shapes and a shot-specific accent, plus a caption-safe safe area.

Why it exists: the pipeline needs real 9:16 raster assets with the right
dimensions, framing and variety to validate editing, motion, caption timing and
quality gates at zero cost. Swapping in SDXL/Flux through :class:`ImageProvider`
changes nothing else.
"""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from app.core.enums import Capability, SourceLicense
from app.core.ids import stable_hash
from app.core.logging import get_logger
from app.core.providers.base import ImageProvider, ImageRequest, ImageResult
from app.core.providers.registry import register

_logger = get_logger("visuals.mock")

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
    "/usr/share/fonts/liberation/LiberationSans-Bold.ttf",
)


@register(Capability.IMAGE, "mock", description="Pillow procedural artwork (CPU, no weights)")
class MockImageProvider(ImageProvider):
    """Procedural vertical artwork derived from the prompt text."""

    name = "mock"

    def generate(self, request: ImageRequest) -> ImageResult:
        width, height = request.width, request.height
        seed = request.seed if request.seed is not None else stable_hash(request.prompt)
        palette = _palette_from(seed, request.style)
        image = _render_panel(
            prompt=request.prompt,
            width=width,
            height=height,
            seed=seed,
            palette=palette,
            caption_hint=request.extra.get("caption", ""),
            label=str(request.extra.get("label", "")),
        )
        output = Path(request.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        image.save(output, format="PNG", optimize=True)
        _logger.debug(
            "image rendered",
            extra={"path": str(output), "seed": seed, "size": f"{width}x{height}"},
        )
        return ImageResult(
            image_path=output,
            provider=self.name,
            model="procedural-v1",
            width=width,
            height=height,
            seed=seed,
            license=SourceLicense.GENERATED,
        )

    def health(self) -> tuple[bool, str]:
        return True, "mock image provider ready (Pillow procedural)"


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #
def _palette_from(seed: int, style: str = "") -> tuple[tuple[int, int, int], ...]:
    """Pick a deterministic, high-contrast 5-colour palette from the seed."""
    hue = (seed % 360) / 360.0
    base = _hsv(hue, 0.55, 0.16)
    accent = _hsv((hue + 0.08) % 1.0, 0.75, 0.95)
    accent2 = _hsv((hue + 0.55) % 1.0, 0.65, 0.90)
    neutral = (240, 244, 250)
    mid = _hsv(hue, 0.25, 0.55)
    return (base, mid, accent, accent2, neutral)


def _hsv(h: float, s: float, v: float) -> tuple[int, int, int]:
    import colorsys

    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (int(r * 255), int(g * 255), int(b * 255))


def _render_panel(
    *,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    palette: tuple[tuple[int, int, int], ...],
    caption_hint: str = "",
    label: str = "",
) -> Image.Image:
    rng = random.Random(seed)
    image = _vertical_gradient(width, height, palette[0], palette[1])
    draw = ImageDraw.Draw(image, "RGBA")

    band_count = 3 + rng.randrange(3)
    for index in range(band_count):
        top = int(height * (index / band_count))
        bottom = int(height * ((index + 1) / band_count))
        color = palette[(index + 2) % len(palette)] + (18 + index * 6,)
        draw.rectangle([0, top, width, bottom], fill=color)

    ring_count = 5 + rng.randrange(6)
    for index in range(ring_count):
        radius = rng.randint(int(width * 0.12), int(width * 0.72))
        cx = rng.randint(int(width * 0.15), int(width * 0.85))
        cy = rng.randint(int(height * 0.18), int(height * 0.82))
        color = palette[(index + 2) % len(palette)] + (40 + rng.randrange(70),)
        width_px = 3 + rng.randrange(10)
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            outline=color,
            width=width_px,
        )

    polygon_count = 3 + rng.randrange(4)
    for _ in range(polygon_count):
        points = [
            (rng.randint(0, width), rng.randint(0, height))
            for _ in range(rng.randint(3, 6))
        ]
        draw.polygon(points, fill=palette[rng.randrange(2, 5)] + (rng.randrange(20, 60),))

    image = image.filter(ImageFilter.GaussianBlur(radius=0.6))
    draw = ImageDraw.Draw(image, "RGBA")
    _draw_caption_band(draw, width, height, palette, caption_hint)
    if label:
        _draw_badge(draw, width, height, palette, label)
    return image


def _vertical_gradient(width: int, height: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> Image.Image:
    image = Image.new("RGB", (width, height))
    pixels = image.load()
    span = max(height - 1, 1)
    for y in range(height):
        ratio = y / span
        r = int(top[0] + (bottom[0] - top[0]) * ratio)
        g = int(top[1] + (bottom[1] - top[1]) * ratio)
        b = int(top[2] + (bottom[2] - top[2]) * ratio)
        for x in range(width):
            pixels[x, y] = (r, g, b)
    return image


def _draw_caption_band(draw: ImageDraw.ImageDraw, width: int, height: int, palette, text: str) -> None:
    band_top = int(height * 0.78)
    draw.rectangle([0, band_top, width, height], fill=(8, 12, 22, 190))
    if not text:
        return
    font = _load_font(max(18, width // 22))
    draw.text(
        (int(width * 0.08), band_top + int(height * 0.035)),
        text[:26].upper(),
        font=font,
        fill=palette[4] + (235,),
    )


def _draw_badge(draw: ImageDraw.ImageDraw, width: int, height: int, palette, label: str) -> None:
    font = _load_font(max(16, width // 30))
    text = label[:18].upper()
    box = draw.textbbox((0, 0), text, font=font)
    pad = int(width * 0.03)
    x0 = int(width * 0.06)
    y0 = int(height * 0.06)
    x1 = x0 + (box[2] - box[0]) + 2 * pad
    y1 = y0 + (box[3] - box[1]) + pad
    draw.rounded_rectangle([x0, y0, x1, y1], radius=pad, fill=palette[2] + (235,))
    draw.text((x0 + pad, y0 + pad // 2), text, font=font, fill=(12, 16, 28, 255))


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in _FONT_CANDIDATES:
        if Path(candidate).is_file():
            try:
                return ImageFont.truetype(candidate, size)
            except OSError:
                continue
    return ImageFont.load_default()


def gradient_png(width: int, height: int, colors: tuple[tuple[int, int, int], ...]) -> Image.Image:
    """Public helper for the thumbnail generator."""
    image = _vertical_gradient(width, height, colors[0], colors[1])
    draw = ImageDraw.Draw(image, "RGBA")
    for index in range(6):
        radius = int(min(width, height) * (0.12 + index * 0.09))
        cx = int(width * (0.2 + 0.14 * index))
        cy = int(height * (0.25 + 0.1 * ((index * 3) % 5)))
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], outline=colors[2] + (60,), width=6)
    return image


def palette_for_theme(theme: str) -> tuple[tuple[int, int, int], ...]:
    """Palette selection used by the thumbnail generator."""
    seed = stable_hash(theme, "thumbnail")
    return _palette_from(seed)


__all__ = ["MockImageProvider", "gradient_png", "palette_for_theme"]