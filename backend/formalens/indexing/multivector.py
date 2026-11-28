r"""Exact late-interaction (MaxSim) index in NumPy, for development, benchmarking and small corpora.

S(q, d) = Σ_{i=1..|q|} max_{j=1..|d|} ⟨q_i, d_j⟩

All document token vectors are stored in one matrix ``D`` (float16 on disk, float32 for scoring) with row
offsets per unit; scoring is ``Q·Dᵀ`` followed by a segmented max (``np.maximum.reduceat``), so the result
is exactly the brute-force MaxSim. Nothing is flattened into a single vector.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MVHit:
    unit_id: str
    score: float
    rank: int


class MultiVectorIndex:
    def __init__(self, dim: int | None = None) -> None:
        self.dim = dim
        self._ids: list[str] = []
        self._chunks: list[np.ndarray] = []
        self._matrix: np.ndarray | None = None
        self._starts: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def unit_ids(self) -> list[str]:
        return list(self._ids)

    def add(self, unit_id: str, vectors: np.ndarray) -> None:
        if vectors.ndim != 2 or vectors.shape[0] == 0:
            raise ValueError("vectors must be a non-empty [n_tokens, dim] array")
        if self.dim is None:
            self.dim = int(vectors.shape[1])
        if vectors.shape[1] != self.dim:
            raise ValueError(f"dim mismatch: {vectors.shape[1]} != {self.dim}")
        if unit_id in self._ids:
            raise ValueError(f"duplicate unit {unit_id}")
        self._ids.append(unit_id)
        self._chunks.append(np.asarray(vectors, dtype=np.float16))
        self._matrix = None

    def remove_prefix(self, prefix: str) -> int:
        """Drop every unit whose id starts with ``prefix`` (e.g. all pages of a deleted document)."""
        keep = [i for i, u in enumerate(self._ids) if not u.startswith(prefix)]
        removed = len(self._ids) - len(keep)
        self._ids = [self._ids[i] for i in keep]
        self._chunks = [self._chunks[i] for i in keep]
        self._matrix = None
        return removed

    def _compile(self) -> None:
        if self._matrix is None:
            self._matrix = np.concatenate(self._chunks).astype(np.float32)
            lens = np.array([c.shape[0] for c in self._chunks])
            self._starts = np.concatenate([[0], np.cumsum(lens)[:-1]])

    def scores(self, query: np.ndarray) -> np.ndarray:
        if not self._ids:
            return np.zeros(0, dtype=np.float32)
        self._compile()
        assert self._matrix is not None and self._starts is not None
        sim = np.asarray(query, dtype=np.float32) @ self._matrix.T  # [nq, total_tokens]
        per_unit_max = np.maximum.reduceat(sim, self._starts, axis=1)  # [nq, n_units]
        return per_unit_max.sum(axis=0)

    def search(self, query: np.ndarray, k: int = 10, restrict: Sequence[str] | None = None) -> list[MVHit]:
        sc = self.scores(query)
        idx = list(range(len(sc)))
        if restrict is not None:
            allowed = set(restrict)
            idx = [i for i in idx if self._ids[i] in allowed]
        order = sorted(idx, key=lambda i: (-float(sc[i]), i))[:k]
        return [MVHit(self._ids[i], float(sc[i]), r + 1) for r, i in enumerate(order)]

    # --- persistence
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        lens = [int(c.shape[0]) for c in self._chunks]
        mat = np.concatenate(self._chunks) if self._chunks else np.zeros((0, self.dim or 0), np.float16)
        np.save(directory / "vectors.npy", mat)
        (directory / "units.json").write_text(json.dumps({"dim": self.dim, "ids": self._ids, "lens": lens}), "utf-8")

    @classmethod
    def load(cls, directory: Path) -> MultiVectorIndex:
        meta = json.loads((directory / "units.json").read_text("utf-8"))
        mat = np.load(directory / "vectors.npy", allow_pickle=False)
        idx = cls(meta["dim"])
        start = 0
        for uid, n in zip(meta["ids"], meta["lens"], strict=True):
            idx.add(uid, mat[start : start + n])
            start += n
        return idx


def maxsim_reference(query: np.ndarray, doc: np.ndarray) -> float:
    """Loop-based reference used in tests."""
    return float(sum(max(float(np.dot(q, d)) for d in doc) for q in query))
