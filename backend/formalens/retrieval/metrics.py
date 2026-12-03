r"""Ranking metrics for one query. Average over queries (or document groups) at the call site.

Notation: ranking r = (d_1, …, d_n); relevant set R (binary) or graded relevance rel(d) ≥ 0.

- Recall@k     = |{d_1..d_k} ∩ R| / |R|
- Precision@k  = |{d_1..d_k} ∩ R| / k
- HitRate@k    = 1 if {d_1..d_k} ∩ R ≠ ∅ else 0    (some papers call this "Recall@k" with one positive)
- RR           = 1 / min{i : d_i ∈ R}  (0 if none retrieved);  MRR = mean RR
- AP           = (1/|R|) Σ_{i : d_i ∈ R} Precision@i;          MAP = mean AP
- DCG@k        = Σ_{i=1..k} (2^{rel(d_i)} − 1) / log2(i + 1)
- nDCG@k       = DCG@k / IDCG@k, IDCG from the ideal ordering of all judged documents (0 if IDCG = 0)
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence


def _check_k(k: int) -> None:
    if k < 1:
        raise ValueError("k must be >= 1")


def recall_at_k(ranking: Sequence[str], relevant: set[str], k: int) -> float:
    _check_k(k)
    if not relevant:
        raise ValueError("recall undefined with no relevant items")
    return len(set(ranking[:k]) & relevant) / len(relevant)


def precision_at_k(ranking: Sequence[str], relevant: set[str], k: int) -> float:
    _check_k(k)
    return len(set(ranking[:k]) & relevant) / k


def hit_rate_at_k(ranking: Sequence[str], relevant: set[str], k: int) -> float:
    _check_k(k)
    return float(any(d in relevant for d in ranking[:k]))


def reciprocal_rank(ranking: Sequence[str], relevant: set[str]) -> float:
    for i, d in enumerate(ranking, start=1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def average_precision(ranking: Sequence[str], relevant: set[str]) -> float:
    if not relevant:
        raise ValueError("AP undefined with no relevant items")
    hits, total = 0, 0.0
    seen: set[str] = set()
    for i, d in enumerate(ranking, start=1):
        if d in relevant and d not in seen:
            hits += 1
            total += hits / i
        seen.add(d)
    return total / len(relevant)


def ndcg_at_k(ranking: Sequence[str], relevance: Mapping[str, float], k: int, gain_fn: str = "exponential") -> float:
    """nDCG@k. ``gain_fn="exponential"`` uses 2^r − 1; ``"linear"`` uses r, as trec_eval / pytrec_eval (and so the
    ViDoRe and MTEB leaderboards) do. The two agree for binary relevance."""
    _check_k(k)
    if gain_fn not in ("exponential", "linear"):
        raise ValueError(gain_fn)

    def gain(r: float) -> float:
        return 2.0**r - 1.0 if gain_fn == "exponential" else r

    dcg = sum(gain(relevance.get(d, 0.0)) / math.log2(i + 1) for i, d in enumerate(ranking[:k], start=1))
    ideal = sorted((r for r in relevance.values() if r > 0), reverse=True)[:k]
    idcg = sum(gain(r) / math.log2(i + 1) for i, r in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_run(
    run: Mapping[str, Sequence[str]], qrels: Mapping[str, Mapping[str, float]], ks: Sequence[int] = (1, 5, 10)
) -> dict[str, float]:
    """Mean metrics over queries present in ``qrels``. Queries missing from ``run`` count as empty rankings."""
    if not qrels:
        raise ValueError("empty qrels")
    agg: dict[str, float] = {}
    for qid, rels in qrels.items():
        ranking = list(run.get(qid, []))
        relevant = {d for d, r in rels.items() if r > 0}
        if not relevant:
            raise ValueError(f"query {qid} has no relevant documents")
        row = {"mrr": reciprocal_rank(ranking, relevant), "map": average_precision(ranking, relevant)}
        for k in ks:
            row[f"recall@{k}"] = recall_at_k(ranking, relevant, k)
            row[f"precision@{k}"] = precision_at_k(ranking, relevant, k)
            row[f"ndcg@{k}"] = ndcg_at_k(ranking, rels, k)
        for m, v in row.items():
            agg[m] = agg.get(m, 0.0) + v
    return {m: v / len(qrels) for m, v in agg.items()}
