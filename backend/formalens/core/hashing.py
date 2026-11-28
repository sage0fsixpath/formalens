"""Content hashing used for document identity and deduplication."""

from __future__ import annotations

import hashlib
import unicodedata


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def text_hash(text: str) -> str:
    """Hash of NFKC-normalised, whitespace-collapsed, case-folded text (near-exact text dedup)."""
    norm = " ".join(unicodedata.normalize("NFKC", text).casefold().split())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()
