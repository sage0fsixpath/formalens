"""Build FormaLens-HardNegatives as images + a JSONL manifest of RetrievalRecord.

Document types: ``invoice`` (default; the 0.1.0 pilot) and ``statement`` (income statements), see
:mod:`formalens.synth.doctypes`.

Leakage control: the split is decided per *source spec* and per *template family* **before** variants are made,
and every variant inherits its source's split and ``document_group_id``. Each type has one template family held out
entirely for test (cross-template generalisation: ``invoice_b``, ``statement_b``); the other family's specs are
split train / validation / controller by a seeded hash of the spec id.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from formalens.schemas.common import AnnotationSource, RegionType
from formalens.schemas.training import (
    Answer,
    GenerationInfo,
    NegativeRef,
    PageRef,
    RegionRef,
    RetrievalRecord,
    Split,
    ValidationStatus,
)
from formalens.synth.degrade import scan_degrade
from formalens.synth.doctypes import DOC_TYPES
from formalens.synth.invoices import CONFLICTING, IRRELEVANT, STILL_RELEVANT

DATASET = "formalens_hardnegatives"
VERSION = "0.1.0-pilot"

NEG_TYPE = DOC_TYPES["invoice"].neg_type  # kept for importers of the invoice-only API


@dataclass
class BuildStats:
    specs: int
    images: int
    records: int
    labels: Counter
    splits: Counter


def assign_split(spec_id: str, template_family: str, seed: int) -> Split:
    if template_family in {dt.test_family for dt in DOC_TYPES.values()}:
        return Split.TEST
    h = int(hashlib.sha256(f"{seed}:{spec_id}".encode()).hexdigest(), 16) % 100
    return Split.VALIDATION if h < 15 else Split.CONTROLLER if h < 25 else Split.TRAIN


def _verify(query_spec: Any, attr: str, neg: Any, query_attributes: Any) -> ValidationStatus:
    """Independent check on rendered strings: a query value must be missing from the negative's fields."""
    q, n = query_spec.field_text(), neg.field_text()
    differs = [k for k in query_attributes(attr) if q[k] != n[k]]
    return ValidationStatus.VERIFIED if differs else ValidationStatus.REJECTED


def _page_ref(pages: dict[str, tuple[Any, dict]], s: Any, attr: str, query_attributes: Any) -> PageRef:
    """Page reference whose regions are the boxes of the attributes named in (or decisive for) the query."""
    boxes = pages[s.spec_id][1]["boxes"]
    regs = [
        RegionRef(region_id=f"{s.spec_id}:{k}", type=RegionType.FORM_FIELD, bbox=boxes[k])
        for k in sorted(set(query_attributes(attr)) | {attr})
        if k in boxes
    ]
    return PageRef(document_id=s.spec_id, page_number=1, image_path=pages[s.spec_id][1]["path"], regions=regs)


def build(
    out_dir: Path,
    n_specs: int,
    seed: int = 1234,
    *,
    families: tuple[str, ...] | None = None,
    fine_edits: bool = False,
    degrade: bool = False,
    version: str = VERSION,
    doc_type: str = "invoice",
) -> BuildStats:
    """Build the dataset. The keyword options define stress test sets (defaults reproduce the 0.1.0 pilot exactly).

    families   – restrict to these template families (e.g. ``("invoice_b",)`` = held-out test family only);
    fine_edits – also make the finer edits in :data:`EDIT_KINDS`, and record each negative's ``edit`` name;
    degrade    – apply :func:`scan_degrade` to every page (own seeded stream, so specs and values are unchanged);
    doc_type   – ``invoice`` (default) or ``statement``.
    """
    dt = DOC_TYPES[doc_type]
    mod = dt.module
    TEMPLATES, ATTRIBUTES, EDIT_KINDS = mod.TEMPLATES, mod.ATTRIBUTES, mod.EDIT_KINDS
    query_attributes = mod.query_attributes
    out_dir = Path(out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    tpl_ids = sorted(t for t in TEMPLATES if families is None or TEMPLATES[t].family in families)
    if not tpl_ids:
        raise ValueError(f"no templates for families {families}")
    edits: list[tuple[str, str | None]] = [(a, None) for a in ATTRIBUTES]
    if fine_edits:
        edits += [(a, k) for a in ATTRIBUTES for k in EDIT_KINDS.get(a, ())]
    labels: Counter = Counter()
    splits: Counter = Counter()
    n_images = 0
    n_records = 0
    with open(out_dir / "manifest.jsonl", "w", encoding="utf-8") as mf:
        for i in range(n_specs):
            tpl = TEMPLATES[tpl_ids[i % len(tpl_ids)]]
            spec_seed = rng.randrange(2**31)
            srng = random.Random(spec_seed)
            spec = mod.random_spec(srng, f"{dt.id_prefix}{i:05d}")
            split = assign_split(spec.spec_id, tpl.family, seed)

            pages: dict[str, tuple[Any, dict]] = {}
            for s in [spec] + [mod.counterfactual(spec, a, srng, k) for a, k in edits]:
                r = mod.render(s, tpl)
                image, boxes = r.image, r.field_boxes
                if degrade:
                    drng = random.Random(f"degrade:{seed}:{s.spec_id}")
                    image, boxes = scan_degrade(image, boxes, drng)
                rel = f"images/{s.spec_id}.png"
                image.save(out_dir / rel, format="PNG")
                pages[s.spec_id] = (s, {"path": rel, "boxes": boxes})
                n_images += 1

            def ref(s: Any, attr: str) -> PageRef:
                return _page_ref(pages, s, attr, query_attributes)  # noqa: B023 - called only within this iteration

            for attr in ATTRIBUTES:
                negs, also, conf = [], [], []
                for vid, (v, _) in pages.items():
                    if vid == spec.spec_id:
                        continue
                    edit = vid.rsplit("__", 1)[1]
                    changed = edit.split("@", 1)[0]
                    lab = mod.relevance(spec, attr, v)
                    labels[(attr, edit, lab)] += 1
                    if lab == IRRELEVANT:
                        neg_ref = ref(v, attr)
                        negs.append(
                            NegativeRef(
                                **neg_ref.model_dump(),
                                negative_type=dt.neg_type[changed],
                                validation_status=_verify(spec, attr, v, query_attributes),
                                edit=edit if fine_edits or dt.record_edit_always else None,
                            )
                        )
                    elif lab == STILL_RELEVANT:
                        also.append(ref(v, attr))
                    elif lab == CONFLICTING:
                        conf.append(ref(v, attr))
                rec = RetrievalRecord(
                    id=f"{DATASET}_{spec.spec_id}_{attr}",
                    source_dataset=DATASET,
                    source_document_id=spec.spec_id,
                    document_group_id=spec.spec_id,
                    split=split,
                    domain=dt.domain,
                    query=mod.make_query(spec, attr),
                    positives=[ref(spec, attr)],
                    negatives=negs,
                    also_relevant=also,
                    conflicting=conf,
                    answer=Answer(
                        text=mod.make_answer(spec, attr), annotation_source=AnnotationSource.VERIFIED_REFERENCE
                    ),
                    is_synthetic=True,
                    generation=GenerationInfo(
                        template_id=tpl.template_id,
                        template_family=tpl.family,
                        seed=spec_seed,
                        transformation="single_attribute_counterfactual",
                        original_values=spec.field_text(),
                        modified_values={},
                        expected_relevance="positive",
                    ),
                    provenance=f"formalens.synth.hardnegatives {version} seed={seed}"
                    + (f" doc_type={doc_type}" if doc_type != "invoice" else "")
                    + (f" families={','.join(families)}" if families else "")
                    + (" fine_edits" if fine_edits else "")
                    + (" scan_degraded" if degrade else ""),
                )
                mf.write(rec.model_dump_json() + "\n")
                n_records += 1
                splits[split.value] += 1
    stats = BuildStats(n_specs, n_images, n_records, labels, splits)
    (out_dir / "stats.json").write_text(
        json.dumps(
            {
                "dataset": DATASET,
                "version": version,
                **({"doc_type": doc_type} if doc_type != "invoice" else {}),
                "seed": seed,
                "families": list(families) if families else "all",
                "fine_edits": fine_edits,
                "scan_degraded": degrade,
                "specs": n_specs,
                "images": n_images,
                "records": n_records,
                "splits": dict(splits),
                "labels": {f"query={a}|changed={c}|{lab}": n for (a, c, lab), n in sorted(labels.items())},
            },
            indent=1,
        ),
        "utf-8",
    )
    return stats
