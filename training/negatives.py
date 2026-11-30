"""Negative selection for QLoRA retriever training (pure functions, unit-tested without a GPU).

Modes
-----
counterfactual – one verified FormaLens negative of the query, sampled uniformly from the allowed edit kinds
random         – the original page of another document group
mixed          – random with probability ``mix_random_p``, otherwise counterfactual
none           – no explicit negative

``edits`` is an allow-list of edit names (``"issue_date"``, ``"issue_date@month"``, ...). It needs a manifest built
with ``fine_edits=True`` (every negative carries its ``edit``). With ``edits=None`` all verified negatives are allowed,
and the random-number use is identical to the original training script, so earlier runs stay reproducible.
"""

from __future__ import annotations

import random
from collections.abc import Collection, Sequence

from formalens.schemas.training import NegativeRef, RetrievalRecord, ValidationStatus

MODES = ("counterfactual", "random", "mixed", "none")

# Default (coarse) edit of each attribute; the edit name equals the attribute name.
DEFAULT_EDITS = frozenset({"invoice_id", "issue_date", "vendor", "total", "currency", "payment_terms"})

# H2b folds: date edits used as negatives in training; the remaining date edit is held out for testing.
DATE_EDITS = ("issue_date", "issue_date@month", "issue_date@day")  # "issue_date" = year ±1
FOLDS: dict[str, frozenset[str]] = {
    "holdout_day": DEFAULT_EDITS | {"issue_date@month"},
    "holdout_month": DEFAULT_EDITS | {"issue_date@day"},
    "holdout_year": (DEFAULT_EDITS - {"issue_date"}) | {"issue_date@month", "issue_date@day"},
}
HELD_OUT = {"holdout_day": "issue_date@day", "holdout_month": "issue_date@month", "holdout_year": "issue_date"}


def allowed_negatives(record: RetrievalRecord, edits: Collection[str] | None) -> list[NegativeRef]:
    ver = [n for n in record.negatives if n.validation_status == ValidationStatus.VERIFIED]
    if edits is None:
        return ver
    missing = [n.image_path for n in ver if n.edit is None]
    if missing:
        raise ValueError(f"edit allow-list needs a fine-edit manifest; no edit name on {missing[0]}")
    return [n for n in ver if n.edit in edits]


def choose_negative(
    record: RetrievalRecord,
    mode: str,
    rng: random.Random,
    pool: Sequence[str],
    edits: Collection[str] | None = None,
    mix_random_p: float = 0.5,
) -> str | None:
    """Image path of the negative for ``record`` (``None`` for mode ``none``)."""
    if mode == "none":
        return None
    if mode == "mixed":
        mode = "random" if rng.random() < mix_random_p else "counterfactual"
    if mode == "counterfactual":
        cands = allowed_negatives(record, edits)
        if not cands:
            raise ValueError(f"no allowed negative for {record.id}")
        return rng.choice(cands).image_path
    if mode == "random":
        others = [p for p in pool if not p.startswith(f"images/{record.document_group_id}")]
        return rng.choice(others)
    raise ValueError(mode)


def resolve_edits(spec: str | None) -> frozenset[str] | None:
    """``None``/"" → no restriction; a fold name from :data:`FOLDS`; or a comma-separated list of edit names."""
    if not spec:
        return None
    if spec in FOLDS:
        return FOLDS[spec]
    return frozenset(e.strip() for e in spec.split(",") if e.strip())
