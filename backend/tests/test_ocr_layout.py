import io
import json

import pytest
from PIL import Image, ImageDraw, ImageFont

from formalens.ingestion.pipeline import ingest_bytes
from formalens.layout.heuristic import detect_regions
from formalens.schemas.common import AnnotationSource, RegionType
from formalens.schemas.document import TextSpan
from pdf_factory import make_pdf


class FakeOCR:
    """MOCK engine: returns fixed spans. Used to test pipeline wiring only, not OCR quality."""

    name = "fake"

    def __init__(self, spans):
        self.spans = spans
        self.calls = 0

    def recognize(self, image):
        self.calls += 1
        return self.spans


def _span(text, box, conf=None, src=AnnotationSource.EMBEDDED_PDF_TEXT, low=False):
    return TextSpan(text=text, bbox=box, source=src, confidence=conf, low_confidence=low)


def _png(w=800, h=600):
    b = io.BytesIO()
    Image.new("RGB", (w, h), "white").save(b, "PNG")
    return b.getvalue()


def test_ocr_runs_only_when_needed(store, settings):
    fake = FakeOCR([_span("TOTAL 99.00", (0.1, 0.1, 0.4, 0.15), 0.95, AnnotationSource.OCR)])
    rec = ingest_bytes(_png(), "scan.png", "ws", store, settings, ocr=fake).record
    assert fake.calls == 1
    p = rec.pages[0]
    assert p.ocr_engine == "fake" and p.ocr_mean_confidence == pytest.approx(0.95) and not p.needs_ocr
    spans = json.loads((store.document_dir("ws", rec.document_id) / "text" / "0001.json").read_text("utf-8"))
    assert spans[0]["source"] == "ocr"
    # PDF with reliable embedded text: OCR must not run.
    text_pdf = make_pdf([[(72, 700, "This page has plenty of embedded text already")]])
    rec2 = ingest_bytes(text_pdf, "t.pdf", "ws", store, settings, ocr=fake).record
    assert fake.calls == 1 and rec2.pages[0].ocr_engine is None


def test_regions_written_for_pdf(store, settings):
    pdf = make_pdf(
        [[(72, 720, "Quarterly report"), (72, 690, "Revenue grew in all divisions."), (72, 676, "Costs fell.")]]
    )
    rec = ingest_bytes(pdf, "r.pdf", "ws", store, settings).record
    regions = json.loads((store.document_dir("ws", rec.document_id) / "regions" / "0001.json").read_text("utf-8"))
    assert rec.pages[0].region_count == len(regions) >= 1
    assert all(r["source"] == "heuristic" for r in regions)


def test_layout_heading_paragraph_table():
    h = 0.012
    spans = [
        _span("Annual Revenue", (0.1, 0.05, 0.5, 0.05 + 2 * h)),  # tall line -> heading
        _span("Revenue grew strongly.", (0.1, 0.12, 0.6, 0.12 + h)),
        _span("Costs were stable.", (0.1, 0.12 + 1.2 * h, 0.55, 0.12 + 2.2 * h)),
        # 3x3 table
        *[
            _span(t, (x, y, x + 0.1, y + h))
            for y, row in zip(
                (0.3, 0.33, 0.36), (["Division", "2024", "2025"], ["A", "10", "12"], ["B", "8", "6"]), strict=True
            )
            for x, t in zip((0.1, 0.4, 0.7), row, strict=True)
        ],
    ]
    regions = detect_regions(spans, "doc", 1)
    types = [r.type for r in regions]
    assert types == [RegionType.HEADING, RegionType.PARAGRAPH, RegionType.TABLE]
    table = regions[2]
    assert table.text.splitlines()[1] == "A | 10 | 12"
    assert table.bbox == pytest.approx((0.1, 0.3, 0.8, 0.36 + h))


def test_layout_ignores_low_confidence_ocr():
    spans = [_span("garbage", (0.1, 0.1, 0.3, 0.12), 0.2, AnnotationSource.OCR, low=True)]
    assert detect_regions(spans, "doc", 1) == []


@pytest.mark.real_model
def test_rapidocr_reads_rendered_text():
    """REAL MODEL (RapidOCR, CPU). Checks text and box location on a synthetic image."""
    from formalens.ocr.engine import RapidOCREngine

    img = Image.new("RGB", (1000, 400), "white")
    ImageDraw.Draw(img).text(
        (100, 150), "INVOICE INV-2025-0042", fill="black", font=ImageFont.truetype("arial.ttf", 40)
    )
    spans = RapidOCREngine().recognize(img)
    hit = [s for s in spans if "INV-2025-0042" in s.text.replace(" ", "")]
    assert hit, [s.text for s in spans]
    x0, y0, x1, y1 = hit[0].bbox
    assert 0.05 < x0 < 0.15 and 0.3 < y0 < 0.45 and hit[0].confidence > 0.8
