"""ViDoRe-format loader and evaluator, on a tiny generated parquet set (no download, no model)."""

import io
import math

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from formalens.indexing.multivector import maxsim_reference
from formalens.retrieval.vidore import (
    corpus_ids,
    iter_corpus,
    load_qrels,
    load_queries,
    maxsim_matrix,
    mean_metrics,
    paired_bootstrap,
    per_query_metrics,
    rank,
)


def _png(color: str) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(buf, "PNG")
    return buf.getvalue()


@pytest.fixture
def vidore_dir(tmp_path):
    for sub in ("corpus", "queries", "qrels"):
        (tmp_path / sub).mkdir()
    corpus = pa.table(
        {"corpus_id": [0, 1, 2], "image": [{"bytes": _png(c), "path": None} for c in ("red", "green", "blue")]}
    )
    pq.write_table(corpus.slice(0, 2), tmp_path / "corpus" / "test-00000.parquet")
    pq.write_table(corpus.slice(2, 1), tmp_path / "corpus" / "test-00001.parquet")
    pq.write_table(
        pa.table({"query_id": [0, 1, 2], "query": ["a", "b", "a-fr"], "language": ["english", "english", "french"]}),
        tmp_path / "queries" / "test.parquet",
    )
    pq.write_table(
        pa.table({"query_id": [0, 0, 1, 2], "corpus_id": [0, 2, 1, 0], "score": [2, 1, 1, 2]}),
        tmp_path / "qrels" / "test.parquet",
    )
    return tmp_path


def test_loaders(vidore_dir):
    q = load_queries(vidore_dir)
    assert q == {"0": "a", "1": "b"}
    assert len(load_queries(vidore_dir, None)) == 3
    assert load_qrels(vidore_dir, list(q)) == {"0": {"0": 2.0, "2": 1.0}, "1": {"1": 1.0}}
    assert corpus_ids(vidore_dir) == ["0", "1", "2"]
    pages = list(iter_corpus(vidore_dir, batch_rows=1))
    assert [p[0] for p in pages] == ["0", "1", "2"] and pages[2][1].getpixel((0, 0)) == (0, 0, 255)
    assert [p[0] for p in iter_corpus(vidore_dir, skip={"0", "2"})] == ["1"]


def test_maxsim_matrix_matches_reference():
    rng = np.random.default_rng(0)
    pages = [rng.normal(size=(n, 16)).astype(np.float16) for n in (3, 7, 1, 5)]
    queries = [rng.normal(size=(n, 16)).astype(np.float16) for n in (2, 4)]
    got = maxsim_matrix(queries, pages, device="cpu")
    want = np.array([[maxsim_reference(q.astype(np.float32), p.astype(np.float32)) for p in pages] for q in queries])
    assert got.shape == (2, 4) and np.allclose(got, want, atol=1e-3)


def test_rank_and_metrics():
    ids = ["0", "1", "2"]
    run = {"0": rank(np.array([0.1, 0.5, 0.9]), ids), "1": rank(np.array([0.2, 0.8, 0.8]), ids)}
    assert run["0"] == ["2", "1", "0"] and run["1"] == ["1", "2", "0"]  # stable tie-break
    pq_ = per_query_metrics(run, {"0": {"0": 2.0, "2": 1.0}, "1": {"1": 1.0}}, ks=(1, 3))
    # q0: grade-1 page first, grade-2 page third; linear gain.
    assert pq_["0"]["ndcg@3"] == pytest.approx((1 + 2 / math.log2(4)) / (2 + 1 / math.log2(3)))
    assert pq_["1"]["ndcg@1"] == 1.0 and pq_["0"]["recall@1"] == 0.5
    assert mean_metrics(pq_)["mrr"] == pytest.approx(1.0)


def test_paired_bootstrap():
    a = {str(i): 0.5 for i in range(50)}
    b = {str(i): 0.6 for i in range(50)}
    r = paired_bootstrap(a, b, n_boot=500)
    assert r["n_queries"] == 50 and r["diff"] == pytest.approx(0.1) and r["ci95"][0] == pytest.approx(0.1)
    with pytest.raises(ValueError):
        paired_bootstrap(a, {"x": 1.0})
