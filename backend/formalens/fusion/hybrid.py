r"""Score normalisation and fusion baselines across retrieval modalities (BM25, dense text, visual, …).

Raw scores from different retrievers are not comparable (BM25 is unbounded, MaxSim grows with query length),
so weighted fusion first normalises each modality per query.

- min–max:   s' = (s − min) / (max − min)            (all equal → 1.0)
- z-score:   s' = (s − μ) / σ                         (σ = 0 → 0.0)
- RRF:       F(d) = Σ_m 1 / (k + rank_m(d)),  k = 60  (rank-based; documents missing from a list contribute 0)
- weighted:  F(d) = Σ_m w_m · s'_m(d),  w_m ≥ 0, Σ_m w_m = 1   (documents missing from m get s'_m = 0)

These are baselines for the query-adaptive weighting comparison; none of them is claimed as novel.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

Ranked = Sequence[tuple[str, float]]  # (unit_id, score), best first


def normalise(scores: Mapping[str, float], method: str = "minmax") -> dict[str, float]:
    if not scores:
        return {}
    vals = list(scores.values())
    if method == "minmax":
        lo, hi = min(vals), max(vals)
        if hi == lo:
            return {k: 1.0 for k in scores}
        return {k: (v - lo) / (hi - lo) for k, v in scores.items()}
    if method == "zscore":
        mu = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
        if sd == 0:
            return {k: 0.0 for k in scores}
        return {k: (v - mu) / sd for k, v in scores.items()}
    raise ValueError(f"unknown normalisation {method!r}")


def _sorted(fused: Mapping[str, float]) -> list[tuple[str, float]]:
    return sorted(fused.items(), key=lambda kv: (-kv[1], kv[0]))


def reciprocal_rank_fusion(runs: Mapping[str, Ranked], k: int = 60) -> list[tuple[str, float]]:
    if k <= 0:
        raise ValueError("k must be positive")
    fused: dict[str, float] = {}
    for run in runs.values():
        for rank, (uid, _) in enumerate(run, start=1):
            fused[uid] = fused.get(uid, 0.0) + 1.0 / (k + rank)
    return _sorted(fused)


def check_weights(weights: Mapping[str, float], tol: float = 1e-6) -> None:
    if any(w < 0 for w in weights.values()):
        raise ValueError("modality weights must be non-negative")
    if abs(sum(weights.values()) - 1.0) > tol:
        raise ValueError(f"modality weights must sum to 1 (got {sum(weights.values())})")


def weighted_fusion(
    runs: Mapping[str, Ranked], weights: Mapping[str, float], method: str = "minmax"
) -> list[tuple[str, float]]:
    check_weights(weights)
    missing = set(weights) - set(runs)
    if missing:
        raise ValueError(f"weights given for absent modalities: {sorted(missing)}")
    fused: dict[str, float] = {}
    for m, run in runs.items():
        w = weights.get(m, 0.0)
        if w == 0:
            continue
        for uid, s in normalise(dict(run), method).items():
            fused[uid] = fused.get(uid, 0.0) + w * s
    return _sorted(fused)
