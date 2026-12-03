"""Real-document page retrieval evaluation in the ViDoRe V3 format (BEIR-style parquet: corpus / queries / qrels).

Pure functions plus a parquet reader; the GPU embedding loop lives in ``training/scripts/eval_vidore.py``.
nDCG uses **linear** gain, as trec_eval / pytrec_eval do, so numbers are comparable to the ViDoRe and MTEB
leaderboards (relevance grades in V3 are 1 and 2). Page rankings are scored with exact MaxSim.
"""

from __future__ import annotations

import io
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from formalens.retrieval.metrics import average_precision, ndcg_at_k, recall_at_k, reciprocal_rank


def _read(path: Path, columns: Sequence[str] | None = None) -> list[dict[str, Any]]:
    import pyarrow.parquet as pq

    rows: list[dict[str, Any]] = []
    for f in sorted(path.glob("*.parquet")):
        rows.extend(pq.read_table(f, columns=list(columns) if columns else None).to_pylist())
    return rows


def load_queries(root: Path, language: str | None = "english") -> dict[str, str]:
    """query_id → text, optionally restricted to one query language (V3 ships 6 translations of each query)."""
    out = {}
    for r in _read(root / "queries"):
        if language is None or r.get("language", language) == language:
            out[str(r["query_id"])] = r["query"]
    return out


def load_qrels(root: Path, query_ids: Sequence[str] | None = None) -> dict[str, dict[str, float]]:
    keep = set(query_ids) if query_ids is not None else None
    out: dict[str, dict[str, float]] = {}
    for r in _read(root / "qrels", ["query_id", "corpus_id", "score"]):
        q = str(r["query_id"])
        if keep is None or q in keep:
            out.setdefault(q, {})[str(r["corpus_id"])] = float(r["score"])
    return out


def iter_corpus(root: Path, batch_rows: int = 16, skip: set[str] | None = None) -> Iterator[tuple[str, Image.Image]]:
    """(corpus_id, page image), streamed by record batch so the whole corpus is never in RAM. Pages in ``skip``
    are not decoded (used to resume)."""
    import pyarrow.parquet as pq

    for f in sorted((root / "corpus").glob("*.parquet")):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=batch_rows, columns=["corpus_id", "image"]):
            for r in batch.to_pylist():
                if skip and str(r["corpus_id"]) in skip:
                    continue
                img = r["image"]
                data = img["bytes"] if isinstance(img, dict) else img
                yield str(r["corpus_id"]), Image.open(io.BytesIO(data))


def corpus_ids(root: Path) -> list[str]:
    return [str(r["corpus_id"]) for r in _read(root / "corpus", ["corpus_id"])]


def maxsim_matrix(queries: Sequence[np.ndarray], pages: Sequence[np.ndarray], device: str | None = None) -> np.ndarray:
    """[n_queries, n_pages] exact MaxSim (sum over query tokens of the max dot product over page tokens).

    Uses torch (GPU when available) with one concatenated page matrix and a scatter-max per page; falls back to
    NumPy when torch is missing. Equal to ``indexing.multivector.maxsim_reference`` up to float error.
    """
    lens = np.array([p.shape[0] for p in pages])
    owner = np.repeat(np.arange(len(pages)), lens)
    try:
        import torch
    except ImportError:  # pragma: no cover - torch is installed in every supported environment
        mat = np.concatenate(pages).astype(np.float32)
        starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
        return np.stack([np.maximum.reduceat(q.astype(np.float32) @ mat.T, starts, axis=1).sum(0) for q in queries])

    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if dev.startswith("cuda") else torch.float32
    pmat = torch.from_numpy(np.concatenate(pages)).to(dev, dtype)
    idx = torch.from_numpy(owner).to(dev)
    out = np.zeros((len(queries), len(pages)), dtype=np.float32)
    for i, q in enumerate(queries):
        qt = torch.from_numpy(np.asarray(q)).to(dev, dtype)
        sim = (pmat @ qt.T).float()  # [tokens, q_len]
        per_page = torch.full((len(pages), sim.shape[1]), float("-inf"), device=dev)
        per_page.scatter_reduce_(0, idx[:, None].expand_as(sim), sim, reduce="amax")
        out[i] = per_page.sum(1).cpu().numpy()
    return out


def rank(scores: np.ndarray, page_ids: Sequence[str], k: int = 100) -> list[str]:
    """Top-k page ids, ties broken by corpus order (stable)."""
    order = np.argsort(-scores, kind="stable")[:k]
    return [page_ids[i] for i in order]


def per_query_metrics(
    run: Mapping[str, Sequence[str]], qrels: Mapping[str, Mapping[str, float]], ks: Sequence[int] = (1, 5, 10)
) -> dict[str, dict[str, float]]:
    out = {}
    for qid, rels in qrels.items():
        ranking = list(run.get(qid, []))
        relevant = {d for d, r in rels.items() if r > 0}
        row = {"mrr": reciprocal_rank(ranking, relevant), "map": average_precision(ranking, relevant)}
        for k in ks:
            row[f"ndcg@{k}"] = ndcg_at_k(ranking, rels, k, gain_fn="linear")
            row[f"recall@{k}"] = recall_at_k(ranking, relevant, k)
        out[qid] = row
    return out


def mean_metrics(per_query: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
    keys = next(iter(per_query.values())).keys()
    return {m: float(np.mean([r[m] for r in per_query.values()])) for m in keys}


def paired_bootstrap(
    a: Mapping[str, float], b: Mapping[str, float], n_boot: int = 5000, seed: int = 0
) -> dict[str, Any]:
    """b − a over shared queries, with a 95% percentile CI from resampling queries."""
    qs = sorted(set(a) & set(b))
    if not qs:
        raise ValueError("no shared queries")
    d = np.array([b[q] - a[q] for q in qs])
    n = len(d)
    boots = d[np.random.default_rng(seed).integers(0, n, (n_boot, n))].mean(1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_queries": n, "diff": float(d.mean()), "ci95": [float(lo), float(hi)]}
