"""Deterministic scan-like degradation for stress testing (never applied to training data).

Steps, in order: slight skew (±1.5°, white fill) → paper tint and lower contrast → down-sampling to 50–60 % and back
(about 80 dpi effective for a 150 dpi page) → Gaussian blur → Gaussian noise → JPEG re-encoding (quality 30–45).
Field boxes are moved with the skew (bounding box of the rotated corners), so region metadata stays aligned.
"""

from __future__ import annotations

import io
import math
import random

import numpy as np
from PIL import Image, ImageFilter

Box = tuple[float, float, float, float]


def _rotate_box(box: Box, angle_deg: float, w: int, h: int) -> Box:
    """Box after PIL ``rotate(angle_deg)`` (counter-clockwise on screen, about the centre, same canvas size)."""
    t = math.radians(angle_deg)
    cx, cy = w / 2, h / 2
    xs, ys = [], []
    for x, y in (
        (box[0] * w, box[1] * h),
        (box[2] * w, box[1] * h),
        (box[0] * w, box[3] * h),
        (box[2] * w, box[3] * h),
    ):
        dx, dy = x - cx, y - cy
        xs.append(cx + dx * math.cos(t) + dy * math.sin(t))
        ys.append(cy - dx * math.sin(t) + dy * math.cos(t))
    clip = lambda v: min(1.0, max(0.0, v))  # noqa: E731
    return (clip(min(xs) / w), clip(min(ys) / h), clip(max(xs) / w), clip(max(ys) / h))


def scan_degrade(img: Image.Image, boxes: dict[str, Box], rng: random.Random) -> tuple[Image.Image, dict[str, Box]]:
    w, h = img.size
    angle = rng.uniform(-1.5, 1.5)
    out = img.convert("RGB").rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=(255, 255, 255))
    a = np.asarray(out, dtype=np.float32)
    tint = np.array([rng.uniform(238, 250), rng.uniform(232, 246), rng.uniform(220, 238)], dtype=np.float32)
    contrast = rng.uniform(0.75, 0.9)
    a = tint - (255.0 - a) * contrast * (tint / 255.0)  # ink darkness scaled, white → paper tint
    out = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    f = rng.uniform(0.5, 0.6)
    out = out.resize((round(w * f), round(h * f)), Image.Resampling.BILINEAR).resize((w, h), Image.Resampling.BILINEAR)
    out = out.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 0.9)))
    nrng = np.random.default_rng(rng.randrange(2**32))
    noisy = np.asarray(out, dtype=np.float64) + nrng.normal(0, rng.uniform(5, 9), size=(h, w, 1))
    out = Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out.save(buf, format="JPEG", quality=rng.randint(30, 45))
    buf.seek(0)
    with Image.open(buf) as j:
        out = j.convert("RGB")
    return out, {k: _rotate_box(b, angle, w, h) for k, b in boxes.items()}
