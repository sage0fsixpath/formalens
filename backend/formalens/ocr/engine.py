"""OCR engines behind a small interface. Default: RapidOCR (Apache-2.0, PP-OCR models via onnxruntime, CPU).

OCR output is never treated as verified: every span keeps the engine's recognition score, and spans below
``min_confidence`` are flagged ``low_confidence`` so downstream code can exclude or caveat them.
Note: the recognition score is the engine's own number, not a calibrated probability.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
from PIL import Image

from formalens.rendering.coords import pixels_to_norm
from formalens.schemas.common import AnnotationSource
from formalens.schemas.document import TextSpan


class OCREngine(Protocol):
    name: str

    def recognize(self, image: Image.Image) -> list[TextSpan]: ...


class RapidOCREngine:
    name = "rapidocr"

    def __init__(self, min_confidence: float = 0.6) -> None:
        self.min_confidence = min_confidence
        self._engine = None  # lazy: model load happens on first use

    def _get(self):  # type: ignore[no-untyped-def]
        if self._engine is None:
            from rapidocr import RapidOCR

            self._engine = RapidOCR()
        return self._engine

    def recognize(self, image: Image.Image) -> list[TextSpan]:
        img = image.convert("RGB")
        out = self._get()(np.asarray(img))
        if out.boxes is None or out.txts is None:
            return []
        spans = []
        w, h = img.size
        for quad, text, score in zip(out.boxes, out.txts, out.scores, strict=True):
            text = text.strip()
            if not text:
                continue
            xs, ys = quad[:, 0], quad[:, 1]
            x0, y0 = max(0.0, float(xs.min())), max(0.0, float(ys.min()))
            x1, y1 = min(float(w), float(xs.max())), min(float(h), float(ys.max()))
            if x1 <= x0 or y1 <= y0:
                continue
            spans.append(
                TextSpan(
                    text=text,
                    bbox=pixels_to_norm((x0, y0, x1, y1), w, h),
                    source=AnnotationSource.OCR,
                    confidence=float(score),
                    low_confidence=float(score) < self.min_confidence,
                )
            )
        return spans
