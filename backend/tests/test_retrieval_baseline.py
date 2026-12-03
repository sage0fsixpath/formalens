import math

import pytest

from formalens.ingestion.pipeline import ingest_bytes
from formalens.retrieval.bm25 import BM25Index, tokenize
from formalens.retrieval.metrics import (
    average_precision,
    evaluate_run,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from formalens.retrieval.text_baseline import TextBaselineRetriever
from pdf_factory import make_pdf


def test_tokenizer_keeps_identifiers_and_parts():
    toks = tokenize("Invoice INV-2025-0042 total 1,250.00 USD in Q4")
    assert "inv-2025-0042" in toks and "2025" in toks and "0042" in toks
    assert "1,250.00" in toks and "q4" in toks and "in" not in toks


def test_bm25_ranks_and_matches_hand_computation():
    idx = BM25Index(k1=1.2, b=0.75)
    idx.add_many([("a", "revenue revenue decline"), ("b", "operating expenses"), ("c", "revenue growth")])
    hits = idx.search("revenue decline", k=3)
    assert [h.doc_id for h in hits] == ["a", "c"]
    # Hand-computed score for doc "c" (term "revenue": n=2, N=3; |c|=2; avgdl=7/3).
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    norm = 1.2 * (1 - 0.75 + 0.75 * 2 / (7 / 3))
    assert hits[1].score == pytest.approx(idf * 1 * 2.2 / (1 + norm))


def test_bm25_empty_and_ties():
    assert BM25Index().search("anything") == []
    idx = BM25Index()
    idx.add_many([("x", "same text"), ("y", "same text")])
    assert [h.doc_id for h in idx.search("same")] == ["x", "y"]


def test_metrics_known_values():
    ranking = ["d3", "d1", "d7", "d2"]
    rel = {"d1", "d2"}
    assert recall_at_k(ranking, rel, 2) == 0.5
    assert precision_at_k(ranking, rel, 2) == 0.5
    assert hit_rate_at_k(ranking, rel, 1) == 0.0
    assert reciprocal_rank(ranking, rel) == 0.5
    assert average_precision(ranking, rel) == pytest.approx((1 / 2 + 2 / 4) / 2)
    perfect = ndcg_at_k(["d1", "d2"], {"d1": 1, "d2": 1}, 2)
    assert perfect == pytest.approx(1.0)
    assert ndcg_at_k(ranking, {"d1": 1, "d2": 1}, 4) == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(5)) / (1 + 1 / math.log2(3))
    )
    with pytest.raises(ValueError):
        recall_at_k(ranking, set(), 1)


def test_ndcg_linear_gain_for_graded_relevance():
    rel = {"a": 2, "b": 1}
    # Linear gain (trec_eval): DCG = 1 + 2/log2(3), IDCG = 2 + 1/log2(3).
    assert ndcg_at_k(["b", "a"], rel, 2, gain_fn="linear") == pytest.approx(
        (1 + 2 / math.log2(3)) / (2 + 1 / math.log2(3))
    )
    # Exponential gain: DCG = 1 + 3/log2(3), IDCG = 3 + 1/log2(3).
    assert ndcg_at_k(["b", "a"], rel, 2) == pytest.approx((1 + 3 / math.log2(3)) / (3 + 1 / math.log2(3)))
    # Binary relevance: both agree.
    assert ndcg_at_k(["x", "a"], {"a": 1}, 2, gain_fn="linear") == ndcg_at_k(["x", "a"], {"a": 1}, 2)
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], rel, 1, gain_fn="log")


def test_evaluate_run_counts_missing_queries_as_zero():
    out = evaluate_run({"q1": ["a"]}, {"q1": {"a": 1}, "q2": {"b": 1}}, ks=(1,))
    assert out["recall@1"] == 0.5 and out["mrr"] == 0.5


def test_page_level_text_retrieval_end_to_end(store, settings):
    """Ingest real PDFs (generated), retrieve by BM25, and check evidence boxes are real span boxes."""
    docs = {
        "invoice.pdf": [[(72, 720, "INVOICE INV-2025-0042"), (72, 690, "Total due 1,250.00 USD")]],
        "policy.pdf": [
            [(72, 720, "Travel policy")],
            [(72, 720, "Purchases above 5,000 USD require CFO approval")],
        ],
    }
    ids = {name: ingest_bytes(make_pdf(p), name, "ws", store, settings).record.document_id for name, p in docs.items()}
    r = TextBaselineRetriever(store, "ws")
    assert r.build() == 3
    hits = r.search("Which purchases require CFO approval?", k=2)
    assert hits[0].document_id == ids["policy.pdf"] and hits[0].page_number == 2
    ev = hits[0].evidence[0]
    assert "CFO approval" in ev.text and 0 <= ev.bbox[0] < ev.bbox[2] <= 1
    inv = r.search("INV-2025-0042")
    assert inv[0].document_id == ids["invoice.pdf"]
