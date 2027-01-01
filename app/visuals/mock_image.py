"""Local, CPU-only image generation for storyboard frames and thumbnails.

This is *not* a diffusion model and does not pretend to be. It renders abstract,
original, deterministic artwork with Pillow: layered gradients, seeded geometric
shapes and a shot-specific accent. Panels are deliberately text-free
backgrounds: typography is owned by the render templates (HyperFrames HTML,
thumbnails), which place it inside the Shorts safe zone. Baking headline text
into the still (previously a bottom caption band and a top badge) duplicated
the template headline and landed inside the reserved top/bottom Shorts areas.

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

# Shared by the thumbnail generator (its own text rendering). Scene panels
# themselves no longer draw text with it — see the module docstring.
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
        # NOTE: request.extra caption/label are intentionally NOT baked into
        # the still (see module docstring); templates own all typography.
        image = _render_panel(
            prompt=request.prompt,
            width=width,
            height=height,
            seed=seed,
            palette=palette,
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