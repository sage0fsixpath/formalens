import numpy as np
import pytest

from formalens.indexing.multivector import MultiVectorIndex, maxsim_reference
from formalens.ingestion.pipeline import ingest_bytes
from formalens.retrieval.visual import VisualPageRetriever
from pdf_factory import make_pdf


def _unit(rng, n, dim=16):
    v = rng.standard_normal((n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_vectorised_maxsim_equals_reference():
    rng = np.random.default_rng(0)
    idx = MultiVectorIndex()
    docs = {f"d{i}": _unit(rng, n) for i, n in enumerate([1, 5, 17, 3])}
    for k, v in docs.items():
        idx.add(k, v)
    q = _unit(rng, 7)
    got = idx.scores(q)
    for i, v in enumerate(docs.values()):
        # stored as float16, so compare with the reference on float16-rounded vectors
        assert got[i] == pytest.approx(maxsim_reference(q, v.astype(np.float16).astype(np.float32)), abs=1e-4)


def test_search_order_restrict_remove_and_persist(tmp_path):
    idx = MultiVectorIndex()
    e = np.eye(4, dtype=np.float32)
    idx.add("a#p1", e[[0]])
    idx.add("a#p2", e[[1, 2]])
    idx.add("b#p1", e[[3]])
    q = e[[1, 2]]
    assert [h.unit_id for h in idx.search(q, k=2)] == ["a#p2", "a#p1"]
    assert [h.unit_id for h in idx.search(q, restrict=["b#p1"])] == ["b#p1"]
    idx.save(tmp_path / "ix")
    loaded = MultiVectorIndex.load(tmp_path / "ix")
    assert np.allclose(loaded.scores(q), idx.scores(q))
    assert idx.remove_prefix("a#") == 2 and idx.unit_ids == ["b#p1"]


def test_index_validation():
    idx = MultiVectorIndex()
    idx.add("x", np.ones((2, 4)))
    with pytest.raises(ValueError):
        idx.add("y", np.ones((2, 5)))
    with pytest.raises(ValueError):
        idx.add("x", np.ones((2, 4)))
    with pytest.raises(ValueError):
        idx.add("z", np.ones((0, 4)))


class FakeEmbedder:
    """MOCK embedder: deterministic vectors from image mean intensity; tests caching and wiring only."""

    model_id = "fake/model"

    def __init__(self):
        self.image_calls = 0

    def embed_images(self, images, batch_size=1):
        self.image_calls += len(images)
        return [np.array([[np.asarray(im).mean() / 255.0, 1.0]], dtype=np.float16) for im in images]

    def embed_queries(self, queries, batch_size=8):
        return [np.array([[1.0, 0.0]], dtype=np.float16) for _ in queries]


def test_visual_retriever_caches_embeddings(store, settings):
    rec = ingest_bytes(make_pdf([[(72, 700, "A")], [(72, 700, "B")]]), "x.pdf", "ws", store, settings).record
    emb = FakeEmbedder()
    r = VisualPageRetriever(store, "ws", emb)
    assert r.build() == 2 and emb.image_calls == 2 and r.embedded_pages == 2
    r2 = VisualPageRetriever(store, "ws", emb)
    assert r2.build() == 2 and emb.image_calls == 2 and r2.embedded_pages == 0  # served from cache
    hits = r2.search("anything")
    assert {h.document_id for h in hits} == {rec.document_id}
    assert sorted(h.page_number for h in hits) == [1, 2]


@pytest.mark.real_model
def test_colqwen2_ranks_matching_page_first(store, settings):
    """REAL MODEL (ColQwen2, GPU recommended, ~9 GB download). Two generated pages, two queries."""
    from formalens.embeddings.colqwen import ColQwen2Embedder

    settings.render_dpi_retrieval = 110
    inv = make_pdf([[(72, 700, "INVOICE INV-2025-0042"), (72, 670, "Total due 1,250.00 USD")]], font_size=20)
    man = make_pdf(
        [[(72, 700, "Gearbox maintenance manual"), (72, 670, "Replace lubricant every 500 hours")]], font_size=20
    )
    ids = {
        n: ingest_bytes(d, f"{n}.pdf", "ws", store, settings).record.document_id
        for n, d in (("inv", inv), ("man", man))
    }
    emb = ColQwen2Embedder()
    try:
        r = VisualPageRetriever(store, "ws", emb)
        r.build()
        assert r.search("What is the total due on the invoice?", k=1)[0].document_id == ids["inv"]
        assert r.search("How often should the gearbox lubricant be replaced?", k=1)[0].document_id == ids["man"]
    finally:
        emb.unload()
