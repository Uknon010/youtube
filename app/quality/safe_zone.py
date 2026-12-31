"""9:16 YouTube Shorts safe-zone geometry and validation.

YouTube overlays the bottom ~20% of a Short with the title, channel handle and
caption, and the right ~15% with engagement buttons (like, comment, share, ...).
Text that lands there is obscured on a phone. These fractions are conservative
so kinetic captions and headlines remain readable on every Shorts surface.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from app.core.types import CheckResult

BOTTOM_RESERVE_RATIO = 0.20
RIGHT_RESERVE_RATIO = 0.15
TOP_RESERVE_RATIO = 0.07
LEFT_MARGIN_RATIO = 0.04
CAPTION_LINE_HEIGHT = 1.15
CAPTION_PADDING_Y = 32


@dataclass(frozen=True, slots=True)
class SafeZoneBox:
    """Bounding box of one text/overlay element in canvas pixels."""

    element_id: str
    x: float
    y: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height

    def to_dict(self) -> dict[str, float | str]:
        return {
            "element_id": self.element_id,
            "x": round(self.x, 1),
            "y": round(self.y, 1),
            "width": round(self.width, 1),
            "height": round(self.height, 1),
        }


def shorts_safe_bounds(width: int, height: int) -> tuple[float, float, float, float]:
    """Return ``(x_min, y_min, x_max, y_max)`` allowed for Shorts text."""
    return (
        width * LEFT_MARGIN_RATIO,
        height * TOP_RESERVE_RATIO,
        width * (1.0 - RIGHT_RESERVE_RATIO),
        height * (1.0 - BOTTOM_RESERVE_RATIO),
    )


def portrait_layout(width: int, height: int) -> dict[str, int]:
    """Shared geometry for the HyperFrames 9:16 scene and caption templates."""
    safe_x = max(150, int(width * 0.16))
    return {
        "safe_x": safe_x,
        "accent_top": max(220, int(height * 0.15)),
        "content_top": int(height * 0.34),
        "caption_bottom": max(672, int(height * 0.35)),
        "caption_width": min(720, max(240, width - 2 * safe_x - 40)),
    }


def caption_box(
    element_id: str,
    text: str,
    *,
    font_size: int,
    width: int,
    height: int,
    top: float | None = None,
    bottom_from_edge: float | None = None,
    max_chars_per_line: int = 27,
) -> SafeZoneBox:
    """Estimate a wrapped caption box from font size and text length."""
    layout = portrait_layout(width, height)
    box_width = float(layout["caption_width"])
    chars = max(1, int(max_chars_per_line * (box_width / 720.0)))
    lines = max(1, (len(text) + chars - 1) // chars)
    box_height = font_size * CAPTION_LINE_HEIGHT * lines + CAPTION_PADDING_Y
    x = (width - box_width) / 2.0
    if top is not None:
        y = top
    else:
        y = height - (bottom_from_edge if bottom_from_edge is not None else layout["caption_bottom"]) - box_height
    return SafeZoneBox(element_id=element_id, x=x, y=y, width=box_width, height=box_height)


def validate_shorts_safe_zone(
    boxes: Sequence[SafeZoneBox],
    *,
    width: int = 1080,
    height: int = 1920,
    name: str = "shorts_safe_zone",
) -> CheckResult:
    """Fail when any caption/overlay box overlaps the Shorts reserved areas."""
    x_min, y_min, x_max, y_max = shorts_safe_bounds(width, height)
    violations: list[str] = []
    for box in boxes:
        problems: list[str] = []
        if box.x < x_min:
            problems.append(f"left {box.x:.0f}<{x_min:.0f}")
        if box.right > x_max:
            problems.append(f"right {box.right:.0f}>{x_max:.0f}")
        if box.y < y_min:
            problems.append(f"top {box.y:.0f}<{y_min:.0f}")
        if box.bottom > y_max:
            problems.append(f"bottom {box.bottom:.0f}>{y_max:.0f}")
        if problems:
            violations.append(f"{box.element_id}({', '.join(problems)})")
    passed = not violations
    return CheckResult(
        name=name,
        passed=passed,
        severity="blocker",
        message="" if passed else "overlay outside Shorts safe zone: " + "; ".join(violations[:5]),
        measured=float(len(violations)),
        expected=f"x in [{x_min:.0f}, {x_max:.0f}], y in [{y_min:.0f}, {y_max:.0f}]",
        suggestion="move captions upward/inward or reduce caption width",
    )


__all__ = [
    "BOTTOM_RESERVE_RATIO",
    "LEFT_MARGIN_RATIO",
    "RIGHT_RESERVE_RATIO",
    "TOP_RESERVE_RATIO",
    "SafeZoneBox",
    "caption_box",
    "portrait_layout",
    "shorts_safe_bounds",
    "validate_shorts_safe_zone",
]
