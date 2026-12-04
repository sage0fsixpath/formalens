"""Extractive answering and label-proximity field extraction (unit level, hand-made spans)."""

import pytest

from formalens.answering.extractive import PageSpans, answer
from formalens.answering.fields import FieldSpec, FieldType, extract, extract_field
from formalens.schemas.common import AnnotationSource
from formalens.schemas.document import TextSpan


def span(text, x0, y0, x1=None, h=0.02, conf=None, low=False):
    x1 = x1 if x1 is not None else min(1.0, x0 + 0.012 * len(text))
    src = AnnotationSource.OCR if conf is not None else AnnotationSource.EMBEDDED_PDF_TEXT
    return TextSpan(text=text, bbox=(x0, y0, x1, y0 + h), source=src, confidence=conf, low_confidence=low)


INVOICE = [
    span("ACME Supplies Ltd", 0.08, 0.05),
    span("Invoice number:", 0.08, 0.15, 0.25),
    span("INV-2025-0042", 0.40, 0.15),
    span("Issue date: 2025-03-14", 0.08, 0.19),
    span("Payment terms", 0.08, 0.23, 0.22),
    span("Net 30", 0.08, 0.26),
    span("Total due", 0.08, 0.60, 0.18),
    span("USD 1,234.50", 0.70, 0.60),
    span("Thank you for your business", 0.08, 0.90),
]


@pytest.mark.parametrize(
    "spec, value, pos",
    [
        (FieldSpec("invoice_number", FieldType.ID), "INV-2025-0042", "right"),
        (FieldSpec("issue_date", FieldType.DATE), "2025-03-14", "same_span"),
        (FieldSpec("terms", FieldType.TEXT, ("payment terms",)), "Net 30", "below"),
        (FieldSpec("total", FieldType.MONEY, ("total due", "amount due")), "USD 1,234.50", "right"),
    ],
)
def test_extract_finds_values_by_position(spec, value, pos):
    fv = extract_field(spec, [(1, INVOICE)])
    assert (fv.value, fv.position, fv.page_number) == (value, pos, 1)
    assert fv.bbox is not None and fv.label_bbox is not None and 0 < fv.confidence <= 0.9


def test_extract_type_check_rejects_wrong_value_and_reports_missing():
    # "Payment terms" has text below it, but it is not a date: no value rather than a wrong one
    fv = extract_field(FieldSpec("due", FieldType.DATE, ("payment terms",)), [(1, INVOICE)])
    assert fv.value is None and fv.confidence == 0.0
    out = extract([FieldSpec("po_number", FieldType.ID)], [(1, INVOICE)])
    assert out[0].value is None and out[0].page_number is None


def test_extract_glued_label_and_ocr_confidence():
    spans = [span("Total:1,050.00", 0.1, 0.1, conf=0.8), span("Total: 99.00", 0.1, 0.5, conf=0.6, low=True)]
    fv = extract_field(FieldSpec("total", FieldType.MONEY), [(2, spans)])
    assert fv.value == "1,050.00" and fv.page_number == 2
    assert fv.confidence == pytest.approx(0.9 * 0.8) and fv.source == "ocr"


def test_extract_label_needs_word_boundary():
    spans = [span("Subtotal 10.00", 0.1, 0.1), span("Total 12.00", 0.1, 0.2)]
    assert extract_field(FieldSpec("total", FieldType.MONEY), [(1, spans)]).value == "12.00"


def _idf(_t):
    return 1.0


def test_answer_joins_row_and_cites():
    a = answer("What is the total due?", [PageSpans("d1", 1, 1, INVOICE)], _idf)
    assert not a.abstained and a.answer == "Total due USD 1,234.50"
    c = a.citations[0]
    assert (c.document_id, c.page_number) == ("d1", 1) and c.coverage == 1.0
    assert c.bbox[0] == pytest.approx(0.08) and c.bbox[2] > 0.7  # union of label and value boxes


def test_answer_abstains_without_support():
    a = answer("Who approved the purchase order?", [PageSpans("d1", 1, 1, INVOICE)], _idf)
    assert a.abstained and a.answer is None
    assert answer("the of", [PageSpans("d1", 1, 1, INVOICE)], _idf).abstained  # stop words only


def test_answer_prefers_higher_ranked_page_on_ties():
    p1 = PageSpans("d1", 3, 2, [span("Invoice number INV-1", 0.1, 0.1)])
    p2 = PageSpans("d2", 1, 1, [span("Invoice number INV-2", 0.1, 0.1)])
    assert answer("invoice number", [p1, p2], _idf).answer == "Invoice number INV-2"


def test_row_tolerates_scan_skew_but_not_the_next_row():
    from formalens.answering.layout import right_of

    label = span("Revenue", 0.077, 0.209, 0.149, h=0.017)
    value = span("56,485", 0.848, 0.220, 0.91)  # 1 degree of skew: lower by about one third of a line
    nxt = span("(30,000)", 0.848, 0.252, 0.91)  # next row in the same column
    assert right_of(label, [label, value, nxt]) == [value]
    assert extract_field(FieldSpec("revenue", FieldType.MONEY), [(1, [label, value, nxt])]).value == "56,485"


def test_locator_terms_pick_the_page_and_target_terms_pick_the_row():
    from formalens.answering.extractive import split_query

    assert split_query("What is the total due on invoice INV-2025-0042?")[0] == {"total", "due"}
    assert split_query("Who approves purchases above 5,000 USD?")[1] == set()
    other = PageSpans("d2", 1, 1, [span("Invoice number:", 0.08, 0.15, 0.25), span("INV-9", 0.4, 0.15)])
    a = answer("What is the total due on invoice INV-2025-0042?", [other, PageSpans("d1", 1, 2, INVOICE)], _idf)
    assert a.answer == "Total due USD 1,234.50" and a.citations[0].document_id == "d1"


def test_money_skips_percentages():
    spans = [span("VAT 20%", 0.1, 0.3, 0.2), span("1,640.00", 0.7, 0.3)]
    fv = extract_field(FieldSpec("tax", FieldType.MONEY, ("vat",)), [(1, spans)])
    assert (fv.value, fv.position) == ("1,640.00", "right")


def test_money_is_never_cut_out_of_a_code():
    spans = [span("GST No. ASDF23486DD", 0.1, 0.1, 0.4)]
    assert extract_field(FieldSpec("tax", FieldType.MONEY, ("gst",)), [(1, spans)]).value is None
    plain = [span("Total 15000", 0.1, 0.2), span("Total: (1,050.00) EUR", 0.1, 0.4)]
    assert extract_field(FieldSpec("total", FieldType.MONEY), [(1, plain[:1])]).value == "15000"
    assert extract_field(FieldSpec("total", FieldType.MONEY), [(1, plain[1:])]).value == "(1,050.00) EUR"


def test_neighbour_value_must_dominate_its_span():
    spans = [span("GST No. ASDF23486DD", 0.1, 0.10, 0.4), span("B-128, Rose Garden Road, New Delhi 110017", 0.1, 0.13)]
    assert extract_field(FieldSpec("tax", FieldType.MONEY, ("gst no",)), [(1, spans)]).value is None
