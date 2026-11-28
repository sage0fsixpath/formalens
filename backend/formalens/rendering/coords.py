"""Coordinate transforms between PDF user space, normalised display boxes and pixel boxes.

PDF user space: points, origin bottom-left of the *unrotated* crop box.
Normalised display space: [0,1]², origin top-left of the page as displayed (PDF /Rotate applied, clockwise).
Pixel space: integer-ish pixels of an image rendered with rotation applied.

pypdfium2 behaviour (verified in tests/test_rendering.py): ``page.get_size()`` and ``page.render()`` apply
/Rotate, while text-page rectangles are returned in unrotated user space.
"""

from __future__ import annotations

from dataclasses import dataclass

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class PageGeometry:
    crop_left: float
    crop_bottom: float
    crop_right: float
    crop_top: float
    rotation: int  # 0, 90, 180, 270 clockwise

    def __post_init__(self) -> None:
        if self.rotation % 90 or not (0 <= self.rotation < 360):
            raise ValueError(f"rotation must be a multiple of 90 in [0, 360), got {self.rotation}")
        if self.crop_right <= self.crop_left or self.crop_top <= self.crop_bottom:
            raise ValueError("degenerate crop box")

    @property
    def unrotated_size(self) -> tuple[float, float]:
        return self.crop_right - self.crop_left, self.crop_top - self.crop_bottom

    @property
    def display_size(self) -> tuple[float, float]:
        w, h = self.unrotated_size
        return (h, w) if self.rotation in (90, 270) else (w, h)


def _rotate_point(u: float, v: float, rotation: int) -> tuple[float, float]:
    """Rotate a normalised top-left-origin point clockwise by ``rotation`` degrees."""
    if rotation == 0:
        return u, v
    if rotation == 90:
        return 1.0 - v, u
    if rotation == 180:
        return 1.0 - u, 1.0 - v
    if rotation == 270:
        return v, 1.0 - u
    raise ValueError(rotation)


def _unrotate_point(u: float, v: float, rotation: int) -> tuple[float, float]:
    return _rotate_point(u, v, (360 - rotation) % 360)


def _norm_box(a: tuple[float, float], b: tuple[float, float]) -> Box:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[0], b[0]), max(a[1], b[1])


def pdf_to_norm(box: Box, g: PageGeometry) -> Box:
    """PDF user-space box (left, bottom, right, top) → normalised display box (x0, y0, x1, y1)."""
    left, bottom, right, top = box
    w, h = g.unrotated_size
    u0, v0 = (left - g.crop_left) / w, (g.crop_top - top) / h
    u1, v1 = (right - g.crop_left) / w, (g.crop_top - bottom) / h
    p = _rotate_point(u0, v0, g.rotation)
    q = _rotate_point(u1, v1, g.rotation)
    x0, y0, x1, y1 = _norm_box(p, q)
    return _clamp(x0), _clamp(y0), _clamp(x1), _clamp(y1)


def norm_to_pdf(box: Box, g: PageGeometry) -> Box:
    """Inverse of :func:`pdf_to_norm` → (left, bottom, right, top) in PDF user space."""
    x0, y0, x1, y1 = box
    p = _unrotate_point(x0, y0, g.rotation)
    q = _unrotate_point(x1, y1, g.rotation)
    u0, v0, u1, v1 = _norm_box(p, q)
    w, h = g.unrotated_size
    return (g.crop_left + u0 * w, g.crop_top - v1 * h, g.crop_left + u1 * w, g.crop_top - v0 * h)


def norm_to_pixels(box: Box, width_px: int, height_px: int) -> tuple[int, int, int, int]:
    """Normalised box → integer pixel box (x0, y0, x1, y1), expanded outward so the evidence is fully covered."""
    import math

    x0, y0, x1, y1 = box
    return (
        max(0, math.floor(x0 * width_px)),
        max(0, math.floor(y0 * height_px)),
        min(width_px, math.ceil(x1 * width_px)),
        min(height_px, math.ceil(y1 * height_px)),
    )


def pixels_to_norm(box: tuple[float, float, float, float], width_px: int, height_px: int) -> Box:
    x0, y0, x1, y1 = box
    return x0 / width_px, y0 / height_px, x1 / width_px, y1 / height_px


def crop_to_page(box_in_crop: Box, crop_on_page: Box) -> Box:
    """Map a normalised box expressed relative to a crop region back to page-normalised coordinates."""
    cx0, cy0, cx1, cy1 = crop_on_page
    cw, ch = cx1 - cx0, cy1 - cy0
    x0, y0, x1, y1 = box_in_crop
    return cx0 + x0 * cw, cy0 + y0 * ch, cx0 + x1 * cw, cy0 + y1 * ch


def _clamp(c: float) -> float:
    return min(1.0, max(0.0, c))
