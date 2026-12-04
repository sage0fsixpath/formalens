"""Extractive document summary (key facts, central sentences, kind guess, quality notes)."""

from formalens.answering.summary import guess_kind, key_sentences, summarise
from formalens.schemas.common import AnnotationSource, RegionType
from formalens.schemas.document import PageImage, PageRecord, Region, TextSpan


def region(text, y, page=1, kind=RegionType.PARAGRAPH):
    return Region(
        region_id=f"r{page}-{y}",
        document_id="d",
        page_number=page,
        type=kind,
        bbox=(0.1, y, 0.9, y + 0.05),
        text=text,
        source=AnnotationSource.HEURISTIC,
    )


def span(text, y, conf=None, low=False):
    src = AnnotationSource.OCR if conf is not None else AnnotationSource.EMBEDDED_PDF_TEXT
    return TextSpan(text=text, bbox=(0.1, y, 0.6, y + 0.02), source=src, confidence=conf, low_confidence=low)


POLICY = [
    region("Travel and expense policy", 0.05, kind=RegionType.HEADING),
    region(
        "Employees must book economy class travel for flights under six hours. Business class needs written "
        "approval from the finance director.",
        0.15,
    ),
    region(
        "Hotel costs are reimbursed up to 150 EUR per night in most cities. Receipts must be attached to every "
        "expense claim.",
        0.3,
    ),
    region(
        "Expense claims must be submitted within 30 days of the trip. Late expense claims are not reimbursed "
        "without approval from the finance director.",
        0.45,
    ),
    region("The office kitchen is cleaned every Friday afternoon by the facilities team and its staff.", 0.6),
    region("Page 1", 0.95),
]


def test_key_sentences_are_central_diverse_and_in_reading_order():
    ks = key_sentences(POLICY, k=3)
    assert len(ks) == 3 and len({k.text for k in ks}) == 3
    assert [k.bbox[1] for k in ks] == sorted(k.bbox[1] for k in ks)
    assert not any("kitchen" in k.text for k in ks)  # off-topic sentence is least central
    assert all(len(k.text.split()) >= 6 for k in ks)  # "Page 1" is not a sentence


def test_kind_guess_prefers_specific_heading():
    assert guess_kind([region("Tax Invoice", 0.05, kind=RegionType.HEADING)], []) == ("tax invoice", "tax invoice")
    assert guess_kind([], [span("Consolidated income statement", 0.1)]) == ("income statement", "income statement")
    assert guess_kind([], [span("Hello", 0.1)]) == (None, None)


def test_summarise_invoice_facts_and_low_resolution_note():
    spans = [
        span("Tax Invoice", 0.05, 0.95),
        span("Client Name : TECHGURUPLUS", 0.2, 0.9),
        span("Invoice No: 76/2017-1B", 0.25, 0.9),
        span("Date 25-10-2017", 0.3, 0.9),
        span("Grand Total 11,800.00", 0.8, 0.5, low=True),
    ]
    page = PageRecord(
        page_number=1,
        ocr_engine="rapidocr",
        ocr_mean_confidence=0.85,
        images={"detail": PageImage(path="p.png", width_px=600, height_px=800)},
    )
    s = summarise([page], {1: spans}, [region("Tax Invoice", 0.05, kind=RegionType.HEADING)])
    facts = {f.name: f.value for f in s.facts}
    assert s.kind == "tax invoice" and s.title == "Tax Invoice"
    assert facts["client"] == "TECHGURUPLUS" and facts["invoice_number"] == "76/2017-1B"
    assert facts["date"] == "25-10-2017" and facts["total"] == "11,800.00"
    assert s.key_sentences == [] and s.stats["low_confidence_lines"] == 1
    assert any("low-resolution" in n for n in s.notes) and any("85%" in n for n in s.notes)


def test_fragments_are_not_key_sentences():
    frags = [
        region("011-3483485734, 123323487348 State Name : Dalhi, State Code : DL", 0.2),
        region("GSTN : 07PDUJ34678K1Z4 S.No Deseriptice HSN Cods aty Rate Ampunt", 0.3),
    ]
    assert key_sentences(frags) == []
