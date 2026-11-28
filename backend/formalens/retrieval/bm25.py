"""Okapi BM25 sparse retrieval (in-house, deterministic, no extra dependency).

score(q, d) = Σ_{t ∈ q} IDF(t) · f(t,d)·(k1+1) / (f(t,d) + k1·(1 − b + b·|d|/avgdl))
IDF(t) = ln(1 + (N − n(t) + 0.5) / (n(t) + 0.5))          (non-negative "BM25+"-style IDF used by Lucene)

The tokenizer keeps business identifiers whole ("INV-2025-0042", "12.5", "Q4") *and* emits their parts,
so both exact-identifier and partial queries match.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

_TOKEN = re.compile(r"[0-9a-z]+(?:[.,/\-_][0-9a-z]+)*")
_SPLIT = re.compile(r"[.,/\-_]")
_STOP = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "what",
        "which",
        "with",
    ]
)


def tokenize(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", text).casefold()
    out: list[str] = []
    for tok in _TOKEN.findall(norm):
        parts = [p for p in _SPLIT.split(tok) if p]
        if len(parts) > 1:
            out.append(tok)
        out.extend(p for p in parts if p not in _STOP)
    return out


@dataclass(frozen=True)
class Hit:
    doc_id: str
    score: float
    rank: int


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0 or not (0.0 <= b <= 1.0):
            raise ValueError("require k1 >= 0 and 0 <= b <= 1")
        self.k1, self.b = k1, b
        self._ids: list[str] = []
        self._tf: list[Counter[str]] = []
        self._len: list[int] = []
        self._df: Counter[str] = Counter()

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, doc_id: str, text: str) -> None:
        toks = tokenize(text)
        tf = Counter(toks)
        self._ids.append(doc_id)
        self._tf.append(tf)
        self._len.append(len(toks))
        self._df.update(tf.keys())

    def add_many(self, items: Sequence[tuple[str, str]]) -> None:
        for doc_id, text in items:
            self.add(doc_id, text)

    def idf(self, term: str) -> float:
        n = self._df.get(term, 0)
        return math.log(1.0 + (len(self._ids) - n + 0.5) / (n + 0.5))

    def scores(self, query: str) -> list[float]:
        q = tokenize(query)
        if not self._ids:
            return []
        avgdl = sum(self._len) / len(self._len) or 1.0
        idfs = {t: self.idf(t) for t in set(q)}
        out = []
        for tf, dl in zip(self._tf, self._len, strict=True):
            s = 0.0
            norm = self.k1 * (1.0 - self.b + self.b * dl / avgdl)
            for t in q:
                f = tf.get(t, 0)
                if f:
                    s += idfs[t] * f * (self.k1 + 1.0) / (f + norm)
            out.append(s)
        return out

    def search(self, query: str, k: int = 10) -> list[Hit]:
        """Top-k with deterministic tie-breaking by insertion order. Zero-score documents are dropped."""
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: (-sc[i], i))
        hits = [i for i in order if sc[i] > 0][:k]
        return [Hit(self._ids[i], sc[i], r + 1) for r, i in enumerate(hits)]
