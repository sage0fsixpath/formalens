"""Baseline text retrieval over ingested documents: BM25 at page granularity, with line-level evidence boxes.

Retrieval units are ``"<document_id>#p<page>"``. Each hit carries the best-matching text spans and their
normalised boxes so results can be highlighted on the page image (real coordinates from the PDF text layer).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from formalens.ingestion.storage import DocumentStore
from formalens.retrieval.bm25 import BM25Index, tokenize
from formalens.schemas.document import ProcessingStatus, TextSpan


@dataclass
class PageHit:
    unit_id: str
    document_id: str
    page_number: int
    score: float
    rank: int
    evidence: list[TextSpan] = field(default_factory=list)


class TextBaselineRetriever:
    def __init__(self, store: DocumentStore, workspace_id: str) -> None:
        self.store, self.workspace_id = store, workspace_id
        self.index = BM25Index()
        self._spans: dict[str, list[TextSpan]] = {}

    def build(self, document_ids: list[str] | None = None) -> int:
        for rec in self.store.list_documents(self.workspace_id):
            if document_ids is not None and rec.document_id not in document_ids:
                continue
            ddir = self.store.document_dir(self.workspace_id, rec.document_id)
            for page in rec.pages:
                if page.status == ProcessingStatus.FAILED:
                    continue
                path = ddir / "text" / f"{page.page_number:04d}.json"
                spans = (
                    [TextSpan.model_validate(s) for s in json.loads(path.read_text("utf-8"))] if path.exists() else []
                )
                uid = f"{rec.document_id}#p{page.page_number}"
                self._spans[uid] = spans
                self.index.add(uid, "\n".join(s.text for s in spans))
        return len(self.index)

    def spans(self, unit_id: str) -> list[TextSpan]:
        """All stored text spans of a built page unit (empty if the page has no text)."""
        return self._spans.get(unit_id, [])

    def search(self, query: str, k: int = 10, evidence_per_page: int = 3) -> list[PageHit]:
        q = set(tokenize(query))
        out = []
        for h in self.index.search(query, k):
            doc_id, page = h.doc_id.rsplit("#p", 1)
            spans = self._spans.get(h.doc_id, [])
            ranked = sorted(
                (s for s in spans if q & set(tokenize(s.text))),
                key=lambda s: -len(q & set(tokenize(s.text))),
            )
            out.append(PageHit(h.doc_id, doc_id, int(page), h.score, h.rank, ranked[:evidence_per_page]))
        return out
