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
    for path in page_paths:
        with Image.open(Path(root) / path) as im:
            index.add(path, embedder.embed_images([im.convert("RGB")])[0])
    qvecs = embedder.embed_queries([r.query for r in records])

    pairs: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    margins: dict[str, list[float]] = defaultdict(list)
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

    result: dict = {"n_records": len(records), "n_pages": len(page_paths), "model": embedder.model_id, "by_type": {}}
    for key, groups in sorted(pairs.items()):
        mean, lo, hi = group_bootstrap_ci(groups)
        result["by_type"][key] = {
            "pairwise_accuracy": round(mean, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "n_pairs": sum(len(v) for v in groups.values()),
            "n_groups": len(groups),
            "mean_margin": round(float(np.mean(margins[key])), 4) if key in margins else None,
        }
    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(result, indent=2), "utf-8")
    return result
