"""Extractive document summary: key facts quoted by label plus the most central sentences, all with citations.

Nothing is generated. The summary has three parts:

* ``kind``: a document-type guess from words in the headings and first lines ("tax invoice", "income statement",
  "agreement", …). It is a keyword heuristic and says which words it matched.
* ``facts``: values of common business fields (parties, dates, numbers, totals) found next to their printed
  labels by :mod:`formalens.answering.fields`.
* ``key_sentences``: for documents with prose, the sentences closest to the document's overall word profile
  (TF-IDF centroid), picked with maximal marginal relevance so they do not repeat each other, in reading order.

``notes`` explain quality problems a reader should know about (low OCR confidence, low-resolution images).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from formalens.answering.fields import FieldSpec, FieldType, FieldValue, extract
from formalens.retrieval.bm25 import tokenize
from formalens.schemas.document import PageRecord, Region, TextSpan

METHOD = "extractive:fields+centrality"

DEFAULT_FIELDS: tuple[FieldSpec, ...] = (
    FieldSpec("issuer", FieldType.TEXT, ("issued by", "seller", "supplier", "vendor")),
    FieldSpec("client", FieldType.TEXT, ("client name", "bill to", "billed to", "customer", "sold to", "buyer")),
    FieldSpec("invoice_number", FieldType.ID, ("invoice no", "invoice number", "invoice #", "inv no")),
    FieldSpec("date", FieldType.DATE, ("invoice date", "issue date", "date of issue", "dated", "date")),
    FieldSpec("due_date", FieldType.DATE, ("due date", "payment due")),
    FieldSpec("po_number", FieldType.ID, ("po number", "purchase order", "po no", "order no")),
    FieldSpec("tax_id", FieldType.ID, ("gstin", "gst no", "vat no", "vat number", "tax id", "ein", "tin")),
    FieldSpec("subtotal", FieldType.MONEY, ("subtotal", "sub total", "net amount", "total value")),
    FieldSpec("tax", FieldType.MONEY, ("vat", "sales tax", "cgst", "sgst", "igst", "tax amount", "tax")),
    FieldSpec("total", FieldType.MONEY, ("grand total", "total due", "amount due", "balance due", "total")),
    FieldSpec("payment_terms", FieldType.TEXT, ("payment terms",)),
    FieldSpec("fiscal_period", FieldType.TEXT, ("fiscal year", "year ended", "period ended", "reporting period")),
    FieldSpec("revenue", FieldType.MONEY, ("total revenue", "revenue", "net sales", "turnover")),
    FieldSpec("net_income", FieldType.MONEY, ("net income", "net profit", "profit for the year")),
)

# Most specific first: "tax invoice" before "invoice".
_KINDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tax invoice", ("tax invoice", "gst invoice")),
    ("credit note", ("credit note",)),
    ("purchase order", ("purchase order",)),
    ("invoice", ("invoice",)),
    ("receipt", ("receipt",)),
    ("quotation", ("quotation", "quote", "estimate")),
    ("income statement", ("income statement", "profit and loss", "statement of operations")),
    ("balance sheet", ("balance sheet", "statement of financial position")),
    ("bank statement", ("bank statement", "account statement")),
    ("annual report", ("annual report",)),
    ("contract", ("agreement", "contract", "terms and conditions")),
    ("policy", ("policy",)),
    ("report", ("report",)),
    ("letter", ("dear ",)),
    ("form", ("application form", "form")),
)
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
# Prose has function words; table headers, addresses and phone lines do not. English only for now.
_FUNCTION_WORDS = frozenset(
    [
        "the",
        "a",
        "an",
        "of",
        "to",
        "and",
        "or",
        "in",
        "on",
        "for",
        "with",
        "by",
        "from",
        "at",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "will",
        "shall",
        "must",
        "may",
        "can",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "which",
        "who",
        "not",
        "all",
        "any",
        "each",
        "per",
        "than",
    ]
)
LOW_RES_PX = 1000  # detail-render width below which OCR on small text gets unreliable


@dataclass(frozen=True)
class KeySentence:
    text: str
    page_number: int
    bbox: tuple[float, float, float, float]
    score: float


@dataclass
class Summary:
    kind: str | None
    kind_evidence: str | None
    title: str | None
    facts: list[FieldValue]
    key_sentences: list[KeySentence]
    stats: dict[str, float | int]
    notes: list[str] = field(default_factory=list)
    method: str = METHOD


def guess_kind(regions: Sequence[Region], spans: Sequence[TextSpan]) -> tuple[str | None, str | None]:
    """Keyword guess from headings/titles first, then the first 15 lines of the first page."""
    heads = [r.text or "" for r in regions if r.type.value in ("title", "heading") and r.page_number == 1]
    for pool in (heads, [s.text for s in spans[:15]]):
        text = " ".join(pool).casefold()
        for kind, words in _KINDS:
            for w in words:
                if w in text:
                    return kind, w.strip()
    return None, None


def _sentences(regions: Sequence[Region]) -> list[tuple[str, Region]]:
    out = []
    for r in regions:
        if r.type.value not in ("paragraph", "list") or not r.text:
            continue
        prose = " ".join(r.text.split())  # lines of one block → one running text
        for s in _SENT.split(prose):
            words = s.split()
            alpha = sum(any(c.isalpha() for c in w) for w in words)
            fn = sum(w.casefold().strip(",.;:()") in _FUNCTION_WORDS for w in words)
            if len(words) >= 6 and alpha >= 0.6 * len(words) and fn >= 2:
                out.append((s.strip(), r))
    return out


def key_sentences(regions: Sequence[Region], k: int | None = None, lam: float = 0.7) -> list[KeySentence]:
    sents = _sentences(regions)
    if len(sents) < 2:
        return [KeySentence(s, r.page_number, r.bbox, 1.0) for s, r in sents]
    toks = [Counter(tokenize(s)) for s, _ in sents]
    df = Counter(t for c in toks for t in c)
    n = len(sents)
    vecs = []
    for c in toks:
        v = {t: (1 + math.log(f)) * math.log(1 + n / df[t]) for t, f in c.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        vecs.append({t: x / norm for t, x in v.items()})
    centroid: dict[str, float] = {}
    for v in vecs:
        for t, x in v.items():
            centroid[t] = centroid.get(t, 0.0) + x
    cn = math.sqrt(sum(x * x for x in centroid.values())) or 1.0

    def cos(a: dict[str, float], b: dict[str, float]) -> float:
        return sum(x * b.get(t, 0.0) for t, x in a.items())

    rel = [cos(v, centroid) / cn for v in vecs]
    k = k or max(2, min(7, round(n / 6)))
    chosen: list[int] = []
    while len(chosen) < min(k, n):
        best = max(
            (i for i in range(n) if i not in chosen),
            key=lambda i: lam * rel[i] - (1 - lam) * max((cos(vecs[i], vecs[j]) for j in chosen), default=0.0),
        )
        chosen.append(best)
    chosen.sort(key=lambda i: (sents[i][1].page_number, sents[i][1].bbox[1], sents[i][1].bbox[0]))
    return [KeySentence(sents[i][0], sents[i][1].page_number, sents[i][1].bbox, round(rel[i], 4)) for i in chosen]


def summarise(
    pages: Sequence[PageRecord],
    spans_by_page: dict[int, list[TextSpan]],
    regions: Sequence[Region],
    specs: Sequence[FieldSpec] = DEFAULT_FIELDS,
) -> Summary:
    first = spans_by_page.get(1, [])
    kind, evidence = guess_kind(regions, first)
    heads = [r for r in regions if r.type.value in ("title", "heading") and r.text]
    title = (heads[0].text or "").split("\n")[0] if heads else (first[0].text if first else None)
    page_list = [(p.page_number, spans_by_page.get(p.page_number, [])) for p in pages]
    facts = [f for f in extract(specs, page_list) if f.value is not None]
    all_spans = [s for _, ss in page_list for s in ss]
    words = sum(len(s.text.split()) for s in all_spans)
    low = sum(s.low_confidence for s in all_spans)
    ocr = [p.ocr_mean_confidence for p in pages if p.ocr_mean_confidence is not None]
    stats: dict[str, float | int] = {
        "pages": len(pages),
        "lines": len(all_spans),
        "words": words,
        "low_confidence_lines": low,
    }
    if ocr:
        stats["ocr_mean_confidence"] = round(sum(ocr) / len(ocr), 4)
    notes = []
    small = [
        p.page_number
        for p in pages
        if p.ocr_engine and "detail" in p.images and p.images["detail"].width_px < LOW_RES_PX
    ]
    if small:
        notes.append(
            f"Page{'s' if len(small) > 1 else ''} {', '.join(map(str, small))} "
            f"{'are' if len(small) > 1 else 'is a'} low-resolution image{'s' if len(small) > 1 else ''} "
            f"(under {LOW_RES_PX} px wide), so OCR misreads letters. "
            "A higher-resolution scan or the original PDF reads better."
        )
    if ocr and stats["ocr_mean_confidence"] < 0.9:
        notes.append(
            f"Average OCR confidence is {stats['ocr_mean_confidence']:.0%}; check quoted values against the page."
        )
    if low:
        notes.append(f"{low} line(s) were read with low OCR confidence.")
    if not all_spans:
        notes.append("No text was found, so there is nothing to summarise.")
    return Summary(kind, evidence, title, facts, key_sentences(regions), stats, notes)
