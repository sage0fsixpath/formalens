"""PDF and raster page rendering with resource limits (pypdfium2, Apache-2.0 / BSD-3)."""

from __future__ import annotations

import io
import math
from collections.abc import Iterator
from dataclasses import dataclass

import pypdfium2 as pdfium
from PIL import Image, ImageOps

from formalens.core.errors import CorruptDocument, ResourceLimitExceeded
from formalens.rendering.coords import PageGeometry, pdf_to_norm
from formalens.schemas.common import AnnotationSource
from formalens.schemas.document import FileKind, TextSpan

RESOLUTIONS = ("preview", "retrieval", "detail")


@dataclass
class RenderedPage:
    page_number: int
    geometry: PageGeometry | None  # None for raster inputs
    images: dict[str, Image.Image]
    dpis: dict[str, float | None]
    spans: list[TextSpan]
    error: str | None = None


def open_pdf(data: bytes, max_pages: int) -> pdfium.PdfDocument:
    try:
        doc = pdfium.PdfDocument(data)
    except pdfium.PdfiumError as e:
        raise CorruptDocument(f"cannot parse PDF: {e}") from e
    n = len(doc)
    if n == 0:
        doc.close()
        raise CorruptDocument("PDF has no pages")
    if n > max_pages:
        doc.close()
        raise ResourceLimitExceeded(f"PDF has {n} pages; limit is {max_pages}", pages=n, limit=max_pages)
    return doc


def page_geometry(page: pdfium.PdfPage) -> PageGeometry:
    left, bottom, right, top = page.get_cropbox()
    return PageGeometry(left, bottom, right, top, page.get_rotation() % 360)


def _safe_scale(page: pdfium.PdfPage, dpi: float, max_pixels: int) -> float:
    """Scale for ``dpi``, reduced if the render would exceed ``max_pixels`` (bomb guard for huge MediaBoxes)."""
    w, h = page.get_size()
    scale = dpi / 72.0
    if w * h * scale * scale > max_pixels:
        scale = math.sqrt(max_pixels / (w * h))
    return scale


def extract_text_spans(page: pdfium.PdfPage, geom: PageGeometry) -> list[TextSpan]:
    """Embedded text as line-level rectangles (PDFium text rects) with normalised display boxes."""
    tp = page.get_textpage()
    spans: list[TextSpan] = []
    try:
        for i in range(tp.count_rects()):
            rect = tp.get_rect(i)
            text = tp.get_text_bounded(*rect).strip()
            if not text:
                continue
            box = pdf_to_norm(rect, geom)
            if box[2] - box[0] <= 0 or box[3] - box[1] <= 0:
                continue
            spans.append(TextSpan(text=text, bbox=box, source=AnnotationSource.EMBEDDED_PDF_TEXT))
    finally:
        tp.close()
    return spans


def iter_pdf_pages(
    data: bytes, dpis: dict[str, int], max_pages: int, max_pixels: int, pages: set[int] | None = None
) -> Iterator[RenderedPage]:
    """Render pages (1-based numbers in ``pages`` restrict the set, used for per-page retries)."""
    doc = open_pdf(data, max_pages)
    try:
        for idx in range(len(doc)):
            number = idx + 1
            if pages is not None and number not in pages:
                continue
            try:
                page = doc[idx]
            except pdfium.PdfiumError as e:
                yield RenderedPage(number, None, {}, {}, [], error=f"cannot load page: {e}")
                continue
            try:
                geom = page_geometry(page)
                images: dict[str, Image.Image] = {}
                used: dict[str, float | None] = {}
                for name in RESOLUTIONS:
                    scale = _safe_scale(page, dpis[name], max_pixels)
                    bitmap = page.render(scale=scale, may_draw_forms=False)
                    images[name] = bitmap.to_pil().convert("RGB")
                    used[name] = round(scale * 72.0, 2)
                spans = extract_text_spans(page, geom)
            except (pdfium.PdfiumError, ValueError, OSError) as e:
                # One bad page must not fail the whole document; it is marked and can be retried.
                yield RenderedPage(number, None, {}, {}, [], error=f"{type(e).__name__}: {e}")
                continue
            finally:
                page.close()
            yield RenderedPage(number, geom, images, used, spans)
    finally:
        doc.close()


def iter_raster_pages(
    data: bytes, kind: FileKind, preview_px: int, retrieval_px: int, max_pages: int, max_pixels: int
) -> Iterator[RenderedPage]:
    """Raster inputs: EXIF orientation applied; multi-frame TIFFs become multiple pages. No embedded text."""
    previous = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        try:
            img = Image.open(io.BytesIO(data))
        except (Image.DecompressionBombError, Image.DecompressionBombWarning) as e:
            raise ResourceLimitExceeded(f"image exceeds pixel limit: {e}") from e
        except OSError as e:
            raise CorruptDocument(f"cannot decode image: {e}") from e
        n_frames = getattr(img, "n_frames", 1) if kind == FileKind.TIFF else 1
        if n_frames > max_pages:
            raise ResourceLimitExceeded(f"image has {n_frames} frames; limit is {max_pages}")
        for frame in range(n_frames):
            img.seek(frame)
            w, h = img.size
            if w * h > max_pixels:
                raise ResourceLimitExceeded(f"frame {frame + 1} is {w}x{h}px; limit is {max_pixels} pixels")
            try:
                full = ImageOps.exif_transpose(img).convert("RGB")
            except OSError as e:
                raise CorruptDocument(f"cannot decode image frame {frame + 1}: {e}") from e
            images = {
                "preview": _fit(full, preview_px),
                "retrieval": _fit(full, retrieval_px),
                "detail": full,
            }
            yield RenderedPage(frame + 1, None, images, {k: None for k in images}, [])
    finally:
        Image.MAX_IMAGE_PIXELS = previous


def _fit(img: Image.Image, max_side: int) -> Image.Image:
    """Downscale so the longest side is ``max_side`` (never upscale)."""
    w, h = img.size
    if max(w, h) <= max_side:
        return img.copy()
    s = max_side / max(w, h)
    return img.resize((max(1, round(w * s)), max(1, round(h * s))), Image.Resampling.LANCZOS)
