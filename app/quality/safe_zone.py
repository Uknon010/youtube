"""9:16 YouTube Shorts safe-zone geometry and validation.

YouTube Shorts reserves roughly the bottom 21% for the title, channel handle and
caption description, and the right 16% for engagement buttons (like, comment,
share, ...). The left edge also needs a ~6% margin and the top a ~7% reserve for
the Shorts chrome. Text is laid out asymmetrically inside the remaining region
(left-safe, right-reserved) so it stays readable on every Shorts surface.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from app.core.types import CheckResult

BOTTOM_RESERVE_RATIO = 0.21
RIGHT_RESERVE_RATIO = 0.16
TOP_RESERVE_RATIO = 0.073
LEFT_MARGIN_RATIO = 0.06
CAPTION_LINE_HEIGHT = 1.18
CAPTION_PADDING_Y = 36
CAPTION_PADDING_X = 60
HEADLINE_LINE_HEIGHT = 1.06
EYEBROW_PADDING_Y = 24
EYEBROW_MARGIN_BOTTOM = 28
COLLISION_GAP_PX = 0.0
VALID_STYLES: tuple[str, ...] = ("editorial_bold", "kinetic_dark")
DEFAULT_STYLE = "editorial_bold"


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


def portrait_layout(width: int, height: int, style: str = DEFAULT_STYLE) -> dict[str, int]:
    """Shared asymmetric geometry for the 9:16 scene and caption templates."""
    safe_left = max(64, round(width * LEFT_MARGIN_RATIO))
    safe_right = width - max(172, round(width * RIGHT_RESERVE_RATIO))
    safe_width = max(240, safe_right - safe_left)
    content_ratio = 0.20 if style == "kinetic_dark" else 0.24
    return {
        "safe_x": safe_left,
        "safe_left": safe_left,
        "safe_right": safe_right,
        "safe_width": safe_width,
        "accent_top": max(145, int(height * 0.082)),
        "content_top": max(220, int(height * content_ratio)),
        "caption_bottom": max(420, int(height * 0.23)),
        "caption_width": min(720, max(240, safe_width - 40)),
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
    style: str = DEFAULT_STYLE,
) -> SafeZoneBox:
    """Estimate a wrapped caption box from font size and text length."""
    layout = portrait_layout(width, height, style)
    box_width = float(min(layout["caption_width"], layout["safe_width"]))
    glyph_width = font_size * 0.60
    chars = min(max_chars_per_line, max(8, int((box_width - CAPTION_PADDING_X) / max(1.0, glyph_width))))
    lines = max(1, math.ceil(len(text) / chars))
    box_height = font_size * CAPTION_LINE_HEIGHT * lines + CAPTION_PADDING_Y
    x = (layout["safe_left"] + layout["safe_right"] - box_width) / 2.0
    if top is not None:
        y = top
    else:
        y = height - (bottom_from_edge if bottom_from_edge is not None else layout["caption_bottom"]) - box_height
    return SafeZoneBox(element_id=element_id, x=x, y=y, width=box_width, height=box_height)


def scene_content_box(
    element_id: str,
    headline: str,
    eyebrow: str,
    *,
    font_size: int,
    eyebrow_size: int,
    width: int,
    height: int,
    style: str = DEFAULT_STYLE,
    beat: str = "core",
) -> SafeZoneBox:
    """Estimate real eyebrow + wrapped headline height for a scene card."""
    layout = portrait_layout(width, height, style)
    inner_width = layout["safe_width"] - 92
    headline_chars = max(6, int(inner_width / max(1.0, font_size * 0.60)))
    headline_lines = max(1, math.ceil(len(headline) / headline_chars))
    headline_height = headline_lines * font_size * HEADLINE_LINE_HEIGHT
    eyebrow_chars = max(6, int((inner_width - 60) / max(1.0, eyebrow_size * 0.65)))
    eyebrow_lines = max(1, math.ceil(len(eyebrow) / eyebrow_chars))
    eyebrow_height = eyebrow_lines * eyebrow_size * 1.25 + EYEBROW_PADDING_Y
    padding_y = 0 if beat == "hook" else (48 if style == "kinetic_dark" else (90 if beat == "payoff" else 84))
    total_height = eyebrow_height + EYEBROW_MARGIN_BOTTOM + headline_height + padding_y
    return SafeZoneBox(
        element_id=element_id,
        x=float(layout["safe_left"]),
        y=float(layout["content_top"]),
        width=float(layout["safe_width"]),
        height=float(total_height),
    )


def overlay_boxes_from_manifest(
    payload: dict,
    *,
    width: int,
    height: int,
) -> list[SafeZoneBox]:
    """Build safe-zone boxes from a HyperFrames ``manifest.json`` payload."""
    style = str(payload.get("style") or DEFAULT_STYLE)
    if style not in VALID_STYLES:
        style = DEFAULT_STYLE
    layout = portrait_layout(width, height, style)
    boxes: list[SafeZoneBox] = [
        caption_box(
            str(item.get("element_id", f"caption-{index:03d}")),
            str(item.get("text", "")),
            font_size=int(item.get("font_size", 56)),
            width=width,
            height=height,
            bottom_from_edge=layout["caption_bottom"],
            style=style,
        )
        for index, item in enumerate(payload.get("captions", []), start=1)
    ]
    for scene in payload.get("scenes", []):
        beat = str(scene.get("beat_label") or "core").strip().lower().replace("-", "_")
        if beat in {"hook", "intro", "opening"}:
            group = "hook"
        elif beat in {"payoff", "cta", "outro", "conclusion", "closing", "twist"}:
            group = "payoff"
        else:
            group = "core"
        eyebrow = beat.replace("_", " ").title() if beat else "Shot"
        boxes.append(
            scene_content_box(
                f"scene-content-{scene.get('composition_id', len(boxes))}",
                str(scene.get("headline", "")),
                eyebrow,
                font_size=int(scene.get("headline_size", 80)),
                eyebrow_size=int(scene.get("eyebrow_size", 30)),
                width=width,
                height=height,
                style=style,
                beat=group,
            )
        )
    return boxes


def _is_headline(box: SafeZoneBox) -> bool:
    return "scene-content" in box.element_id or "headline" in box.element_id


def _is_caption(box: SafeZoneBox) -> bool:
    return "caption" in box.element_id or box.element_id.startswith("cap-")


def validate_shorts_safe_zone(
    boxes: Sequence[SafeZoneBox],
    *,
    width: int = 1080,
    height: int = 1920,
    name: str = "shorts_safe_zone",
) -> CheckResult:
    """Fail on Shorts reserved-area overlaps or headline/caption collisions."""
    x_min, y_min, x_max, y_max = shorts_safe_bounds(width, height)
    violations: list[str] = []
    bounds_violations: list[str] = []
    collisions: list[str] = []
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
            bounds_violations.append(f"{box.element_id}({', '.join(problems)})")

    headlines = [box for box in boxes if _is_headline(box)]
    captions = [box for box in boxes if _is_caption(box)]
    for headline in headlines:
        for caption in captions:
            v_overlap = min(headline.bottom, caption.bottom) - max(headline.y, caption.y)
            h_overlap = min(headline.right, caption.right) - max(headline.x, caption.x)
            if v_overlap > COLLISION_GAP_PX and h_overlap > COLLISION_GAP_PX:
                collisions.append(f"{headline.element_id}~{caption.element_id}(overlap {v_overlap:.0f}px)")

    violations = bounds_violations + collisions
    passed = not violations
    parts: list[str] = []
    if bounds_violations:
        parts.append("overlay outside Shorts safe zone: " + "; ".join(bounds_violations[:5]))
    if collisions:
        parts.append("headline/caption collision: " + "; ".join(collisions[:5]))
    return CheckResult(
        name=name,
        passed=passed,
        severity="blocker",
        message="" if passed else " | ".join(parts),
        measured=float(len(violations)),
        expected=f"x in [{x_min:.0f}, {x_max:.0f}], y in [{y_min:.0f}, {y_max:.0f}], no headline/caption overlap",
        suggestion="move captions upward/inward or reduce headline/caption font size",
    )


__all__ = [
    "BOTTOM_RESERVE_RATIO",
    "COLLISION_GAP_PX",
    "DEFAULT_STYLE",
    "LEFT_MARGIN_RATIO",
    "RIGHT_RESERVE_RATIO",
    "TOP_RESERVE_RATIO",
    "VALID_STYLES",
    "SafeZoneBox",
    "caption_box",
    "overlay_boxes_from_manifest",
    "portrait_layout",
    "scene_content_box",
    "shorts_safe_bounds",
    "validate_shorts_safe_zone",
]
