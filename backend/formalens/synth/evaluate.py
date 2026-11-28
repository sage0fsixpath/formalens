r"""Pairwise counterfactual sensitivity of a multi-vector retriever on FormaLens-HardNegatives.

For a record with query q, positive p⁺ and verified negatives p⁻ (each differing from p⁺ in one attribute):

    pair_correct(q, p⁺, p⁻) = 1[ S(q, p⁺) > S(q, p⁻) ]
    accuracy(type)          = mean over pairs whose negative has that type
    margin                  = S(q, p⁺) − S(q, p⁻)

Uncertainty: 95% percentile bootstrap over **document groups** (all pairs of one source spec are resampled
together), because pairs from one spec are not independent.
Conflicting and still-relevant pages are excluded by construction.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np
from PIL import Image

from formalens.indexing.multivector import MultiVectorIndex
from formalens.retrieval.visual import MultiVectorEmbedder
from formalens.schemas.training import RetrievalRecord, Split, ValidationStatus


def load_records(manifest: Path, splits: Iterable[Split] | None = None) -> list[RetrievalRecord]:
    allowed = set(splits) if splits else None
    out = []
    for line in Path(manifest).read_text("utf-8").splitlines():
        r = RetrievalRecord.model_validate_json(line)
        if allowed is None or r.split in allowed:
            out.append(r)
    return out


def group_bootstrap_ci(
    values_by_group: dict[str, list[float]], n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    groups = list(values_by_group)
    rng = random.Random(seed)
    flat = [v for g in groups for v in values_by_group[g]]
    mean = float(np.mean(flat))
    boots = []
    for _ in range(n_boot):
        sample = [v for _ in groups for v in values_by_group[rng.choice(groups)]]
        boots.append(float(np.mean(sample)))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


def evaluate(
    records: list[RetrievalRecord],
    root: Path,
    embedder: MultiVectorEmbedder,
    out_json: Path | None = None,
) -> dict:
    # Embed each distinct page once.
    page_paths = sorted({p.image_path for r in records for p in [*r.positives, *r.negatives]})
    index = MultiVectorIndex()
    n_tokens = []
    for path in page_paths:
        with Image.open(Path(root) / path) as im:
            v = embedder.embed_images([im.convert("RGB")])[0]
        n_tokens.append(int(v.shape[0]))
        index.add(path, v)
    qvecs = embedder.embed_queries([r.query for r in records])

    pairs: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    margins: dict[str, list[float]] = defaultdict(list)
    edit_pairs: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    edit_margins: dict[str, list[float]] = defaultdict(list)
    rows = []
    for r, q in zip(records, qvecs, strict=True):
        sc = dict(zip(index.unit_ids, index.scores(q).tolist(), strict=True))
        pos = sc[r.positives[0].image_path]
        for n in r.negatives:
            if n.validation_status != ValidationStatus.VERIFIED:
                continue
            m = pos - sc[n.image_path]
            for key in (n.negative_type.value, "all"):
                pairs[key][r.document_group_id].append(float(m > 0))
            margins[n.negative_type.value].append(m)
            if n.edit:
                edit_pairs[n.edit][r.document_group_id].append(float(m > 0))
                edit_margins[n.edit].append(m)
            rows.append(
                {
                    "record_id": r.id,
                    "group": r.document_group_id,
                    "split": r.split.value,
                    "negative_type": n.negative_type.value,
                    "negative": n.image_path,
                    **({"edit": n.edit} if n.edit else {}),
                    "pos_score": round(pos, 5),
                    "neg_score": round(sc[n.image_path], 5),
                }
            )

    result: dict = {
        "n_records": len(records),
        "n_pages": len(page_paths),
        "model": embedder.model_id,
        "mean_page_tokens": round(float(np.mean(n_tokens)), 1) if n_tokens else None,
        "by_type": {},
    }

    def summarise(groups: dict[str, list[float]], m: list[float] | None) -> dict:
        mean, lo, hi = group_bootstrap_ci(groups)
        return {
            "pairwise_accuracy": round(mean, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "n_pairs": sum(len(v) for v in groups.values()),
            "n_groups": len(groups),
            "mean_margin": round(float(np.mean(m)), 4) if m else None,
        }

    for key, groups in sorted(pairs.items()):
        result["by_type"][key] = summarise(groups, margins.get(key))
    if edit_pairs:
        result["by_edit"] = {k: summarise(g, edit_margins[k]) for k, g in sorted(edit_pairs.items())}
    result["pairs"] = rows
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(result, indent=2), "utf-8")
    return result


def paired_comparison(
    a_pairs: list[dict],
    b_pairs: list[dict],
    negative_type: str | None = None,
    n_boot: int = 5000,
    seed: int = 0,
    edit: str | None = None,
) -> dict:
    """Paired difference in pairwise accuracy (B − A) on identical pairs, with a document-group bootstrap CI and a
    two-sided bootstrap p-value (fraction of resamples whose difference has the opposite sign, ×2, capped at 1).
    ``negative_type`` and ``edit`` restrict the pairs (``edit`` only exists in stress-set results)."""

    def key(p: dict) -> tuple[str, str]:
        return (p["record_id"], p["negative"])

    def keep(p: dict) -> bool:
        return negative_type in (None, p["negative_type"]) and edit in (None, p.get("edit"))

    a = {key(p): p for p in a_pairs if keep(p)}
    b = {key(p): p for p in b_pairs if keep(p)}
    common = sorted(set(a) & set(b))
    if not common:
        raise ValueError("no common pairs")
    by_group: dict[str, list[float]] = defaultdict(list)
    for k in common:
        da = float(a[k]["pos_score"] > a[k]["neg_score"])
        db = float(b[k]["pos_score"] > b[k]["neg_score"])
        by_group[a[k]["group"]].append(db - da)
    groups = list(by_group)
    rng = random.Random(seed)
    diff = float(np.mean([v for g in groups for v in by_group[g]]))
    boots = []
    for _ in range(n_boot):
        boots.append(float(np.mean([v for _ in groups for v in by_group[rng.choice(groups)]])))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    opposite = sum(1 for x in boots if (x <= 0 if diff > 0 else x >= 0)) / n_boot
    return {
        "negative_type": negative_type or "all",
        **({"edit": edit} if edit else {}),
        "n_pairs": len(common),
        "n_groups": len(groups),
        "acc_a": round(float(np.mean([a[k]["pos_score"] > a[k]["neg_score"] for k in common])), 4),
        "acc_b": round(float(np.mean([b[k]["pos_score"] > b[k]["neg_score"] for k in common])), 4),
        "diff_b_minus_a": round(diff, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "p_bootstrap": round(min(1.0, 2 * opposite), 4) if diff != 0 else 1.0,
    }
