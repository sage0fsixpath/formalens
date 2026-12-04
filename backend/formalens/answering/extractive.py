"""Extractive question answering over retrieved pages.

For each text line on the top retrieved pages, the line is joined with the spans to its right on the same row
(so "Total" + "1,234.00" printed in two columns becomes one candidate), and scored by the idf-weighted share of
query terms it contains ("coverage"). The best candidate is returned verbatim with its page and box. If no
candidate reaches ``min_coverage`` the system abstains (``answer=None``) instead of guessing.

``confidence`` is a heuristic: coverage times the OCR score when the text came from OCR. It is not calibrated.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from formalens.answering.layout import right_of, union
from formalens.retrieval.bm25 import tokenize
from formalens.schemas.document import TextSpan

METHOD = "extractive:row-coverage"


@dataclass(frozen=True)
class PageSpans:
    document_id: str
    page_number: int
    rank: int  # retrieval rank of the page, 1-based
    spans: Sequence[TextSpan]


@dataclass(frozen=True)
class Citation:
    document_id: str
    page_number: int
    text: str
    bbox: tuple[float, float, float, float]
    source: str
    coverage: float
    confidence: float


@dataclass
class Answer:
    answer: str | None
    confidence: float
    abstained: bool
    method: str = METHOD
    citations: list[Citation] = field(default_factory=list)


def _cite(page: PageSpans, parts: list[TextSpan], coverage: float) -> Citation:
    ocr = [p.confidence for p in parts if p.confidence is not None]
    conf = coverage * (min(ocr) if ocr else 1.0)
    if any(p.low_confidence for p in parts):
        conf *= 0.5
    return Citation(
        page.document_id,
        page.page_number,
        " ".join(p.text.strip() for p in parts),
        union([p.bbox for p in parts]),
        parts[0].source.value,
        round(coverage, 4),
        round(conf, 4),
    )


def answer(
    query: str,
    pages: Sequence[PageSpans],
    idf: Callable[[str], float],
    min_coverage: float = 0.5,
    n_citations: int = 3,
) -> Answer:
    q = set(tokenize(query))
    weights = {t: max(idf(t), 1e-3) for t in q}
    total = sum(weights.values())
    if not q or total <= 0:
        return Answer(None, 0.0, True)
    scored: list[tuple[float, int, int, Citation]] = []
    for page in pages:
        for span in page.spans:
            parts = [span, *right_of(span, page.spans)]
            toks = set(tokenize(" ".join(p.text for p in parts)))
            hit = q & toks
            if not hit:
                continue
            cov = sum(weights[t] for t in hit) / total
            extra = len(toks - q)  # candidates that add non-query content are likelier to contain the answer
            c = _cite(page, parts, cov)
            scored.append((-cov, -min(extra, 1), page.rank, c))
    scored.sort(key=lambda x: (x[0], x[1], x[2], len(x[3].text)))
    seen, cites = set(), []
    for *_, c in scored:
        key = (c.document_id, c.page_number, c.text)
        if key not in seen:
            seen.add(key)
            cites.append(c)
        if len(cites) == n_citations:
            break
    if not cites or cites[0].coverage < min_coverage:
        return Answer(None, cites[0].confidence if cites else 0.0, True, citations=cites)
    return Answer(cites[0].text, cites[0].confidence, False, citations=cites)
