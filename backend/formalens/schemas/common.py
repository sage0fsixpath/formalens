"""Shared primitives.

Coordinate convention (see ARCHITECTURE.md): a normalised bounding box is ``[x0, y0, x1, y1]`` with all
values in ``[0, 1]``, origin at the top-left of the page *as displayed* (after applying the PDF /Rotate),
x to the right and y downward, with ``x0 < x1`` and ``y0 < y1``.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated

from pydantic import AfterValidator

_EPS = 1e-6


def _check_bbox(v: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = v
    for c in v:
        if not (-_EPS <= c <= 1 + _EPS):
            raise ValueError(f"bbox coordinate {c} outside [0, 1]")
    if not (x0 < x1 and y0 < y1):
        raise ValueError(f"degenerate bbox {v}: require x0 < x1 and y0 < y1")
    clamp = lambda c: min(1.0, max(0.0, c))  # noqa: E731
    return (clamp(x0), clamp(y0), clamp(x1), clamp(y1))


NormBBox = Annotated[tuple[float, float, float, float], AfterValidator(_check_bbox)]


class Domain(StrEnum):
    FINANCIAL = "financial"
    INDUSTRIAL = "industrial"
    INVOICE = "invoice"
    OPERATIONAL = "operational"
    SOFTWARE = "software"
    LOGISTICS = "logistics"
    GENERAL = "general"


class RegionType(StrEnum):
    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    LIST = "list"
    TABLE = "table"
    TABLE_ROW = "table_row"
    TABLE_CELL = "table_cell"
    CHART = "chart"
    FIGURE = "figure"
    DIAGRAM = "diagram"
    CAPTION = "caption"
    FORM_FIELD = "form_field"
    SCREENSHOT_REGION = "screenshot_region"
    HEADER = "header"
    FOOTER = "footer"
    TEXT_LINE = "text_line"
    OTHER = "other"


class AnnotationSource(StrEnum):
    """Where an annotation came from. Synthetic annotations are never labelled as human."""

    HUMAN_DATASET = "human_dataset"  # annotation shipped by a human-annotated public dataset
    VERIFIED_REFERENCE = "verified_reference"  # known by construction (synthetic generator source data)
    SYNTHETIC_GENERATED = "synthetic_generated"
    MODEL_PREDICTED = "model_predicted"
    HEURISTIC = "heuristic"
    EMBEDDED_PDF_TEXT = "embedded_pdf_text"
    OCR = "ocr"


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over union of two boxes in the same coordinate system."""
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    area = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])  # noqa: E731
    union = area(a) + area(b) - inter
    return inter / union if union > 0 else 0.0
