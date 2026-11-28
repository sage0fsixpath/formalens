"""Visual page retrieval: ColQwen2 page embeddings + exact MaxSim.

Page embeddings are cached per document under ``embeddings/<model-slug>/<page>.npy``. The cache key is the
model id, so a different model never reuses stale vectors, and unchanged documents are never re-embedded.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image

from formalens.indexing.multivector import MultiVectorIndex
from formalens.ingestion.storage import DocumentStore
from formalens.schemas.document import ProcessingStatus


class MultiVectorEmbedder(Protocol):
    model_id: str

    def embed_images(self, images: list[Image.Image], batch_size: int = 1) -> list[np.ndarray]: ...

    def embed_queries(self, queries: list[str], batch_size: int = 8) -> list[np.ndarray]: ...


@dataclass
class VisualHit:
    unit_id: str
    document_id: str
    page_number: int
    score: float
    rank: int


def _slug(model_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "__", model_id)


class VisualPageRetriever:
    def __init__(self, store: DocumentStore, workspace_id: str, embedder: MultiVectorEmbedder) -> None:
        self.store, self.workspace_id, self.embedder = store, workspace_id, embedder
        self.index = MultiVectorIndex()
        self.embedded_pages = 0  # pages embedded in the last build (not served from cache)

    def build(self, document_ids: list[str] | None = None) -> int:
        self.embedded_pages = 0
        slug = _slug(self.embedder.model_id)
        for rec in self.store.list_documents(self.workspace_id):
            if document_ids is not None and rec.document_id not in document_ids:
                continue
            ddir = self.store.document_dir(self.workspace_id, rec.document_id)
            cache = ddir / "embeddings" / slug
            cache.mkdir(parents=True, exist_ok=True)
            for page in rec.pages:
                if page.status == ProcessingStatus.FAILED or "retrieval" not in page.images:
                    continue
                f = cache / f"{page.page_number:04d}.npy"
                if f.exists():
                    vecs = np.load(f, allow_pickle=False)
                else:
                    with Image.open(ddir / page.images["retrieval"].path) as im:
                        vecs = self.embedder.embed_images([im.convert("RGB")])[0]
                    np.save(f, vecs)
                    self.embedded_pages += 1
                self.index.add(f"{rec.document_id}#p{page.page_number}", vecs)
        return len(self.index)

    def search(self, query: str, k: int = 10) -> list[VisualHit]:
        q = self.embedder.embed_queries([query])[0]
        out = []
        for h in self.index.search(q, k):
            doc_id, page = h.unit_id.rsplit("#p", 1)
            out.append(VisualHit(h.unit_id, doc_id, int(page), h.score, h.rank))
        return out
