"""Build FormaLens-HardNegatives (pilot: invoices) as images + a JSONL manifest of RetrievalRecord.

Leakage control: the split is decided per *source spec* and per *template family* **before** variants are made,
and every variant inherits its source's split and ``document_group_id``. The ``inv_modern`` template family is
held out entirely for test (cross-template generalisation); ``inv_classic`` specs are split train / validation /
controller by a seeded hash of the spec id.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from formalens.schemas.common import AnnotationSource, Domain, RegionType
from formalens.schemas.training import (
    Answer,
    GenerationInfo,
    NegativeRef,
    NegativeType,
    PageRef,
    RegionRef,
    RetrievalRecord,
    Split,
    ValidationStatus,
)
from formalens.synth.invoices import (
    ATTRIBUTES,
    CONFLICTING,
    IRRELEVANT,
    STILL_RELEVANT,
    TEMPLATES,
    InvoiceSpec,
    counterfactual,
    make_answer,
    make_query,
    query_attributes,
    random_spec,
    relevance,
    render,
)

DATASET = "formalens_hardnegatives"
VERSION = "0.1.0-pilot"

NEG_TYPE = {
    "invoice_id": NegativeType.INVOICE_ID_CHANGE,
    "issue_date": NegativeType.REPORTING_PERIOD_MISMATCH,
    "vendor": NegativeType.ENTITY_SUBSTITUTION,
    "total": NegativeType.NUMERIC_VALUE_CHANGE,
    "currency": NegativeType.UNIT_CHANGE,
    "payment_terms": NegativeType.FORM_VALUE_CHANGE,
}


@dataclass
class BuildStats:
    specs: int
    images: int
    records: int
    labels: Counter
    splits: Counter


def assign_split(spec_id: str, template_family: str, seed: int) -> Split:
    if template_family == "invoice_b":
        return Split.TEST
    h = int(hashlib.sha256(f"{seed}:{spec_id}".encode()).hexdigest(), 16) % 100
    return Split.VALIDATION if h < 15 else Split.CONTROLLER if h < 25 else Split.TRAIN


def _verify(query_spec: InvoiceSpec, attr: str, neg: InvoiceSpec) -> ValidationStatus:
    """Independent check on rendered strings: a query value must be missing from the negative's fields."""
    q, n = query_spec.field_text(), neg.field_text()
    differs = [k for k in query_attributes(attr) if q[k] != n[k]]
    return ValidationStatus.VERIFIED if differs else ValidationStatus.REJECTED


def _page_ref(pages: dict[str, tuple[InvoiceSpec, dict]], s: InvoiceSpec, attr: str) -> PageRef:
    """Page reference whose regions are the boxes of the attributes named in (or decisive for) the query."""
    boxes = pages[s.spec_id][1]["boxes"]
    regs = [
        RegionRef(region_id=f"{s.spec_id}:{k}", type=RegionType.FORM_FIELD, bbox=boxes[k])
        for k in sorted(set(query_attributes(attr)) | {attr})
        if k in boxes
    ]
    return PageRef(document_id=s.spec_id, page_number=1, image_path=pages[s.spec_id][1]["path"], regions=regs)


def build(out_dir: Path, n_specs: int, seed: int = 1234) -> BuildStats:
    out_dir = Path(out_dir)
    img_dir = out_dir / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    tpl_ids = sorted(TEMPLATES)
    labels: Counter = Counter()
    splits: Counter = Counter()
    n_images = 0
    n_records = 0
    with open(out_dir / "manifest.jsonl", "w", encoding="utf-8") as mf:
        for i in range(n_specs):
            tpl = TEMPLATES[tpl_ids[i % len(tpl_ids)]]
            spec_seed = rng.randrange(2**31)
            srng = random.Random(spec_seed)
            spec = random_spec(srng, f"inv{i:05d}")
            split = assign_split(spec.spec_id, tpl.family, seed)

            pages: dict[str, tuple[InvoiceSpec, dict]] = {}
            for s in [spec] + [counterfactual(spec, a, srng) for a in ATTRIBUTES]:
                r = render(s, tpl)
                rel = f"images/{s.spec_id}.png"
                r.image.save(out_dir / rel, format="PNG")
                pages[s.spec_id] = (s, {"path": rel, "boxes": r.field_boxes})
                n_images += 1

            def ref(s: InvoiceSpec, attr: str) -> PageRef:
                return _page_ref(pages, s, attr)  # noqa: B023 - called only within this iteration

            for attr in ATTRIBUTES:
                negs, also, conf = [], [], []
                for vid, (v, _) in pages.items():
                    if vid == spec.spec_id:
                        continue
                    changed = vid.rsplit("__", 1)[1]
                    lab = relevance(spec, attr, v)
                    labels[(attr, changed, lab)] += 1
                    if lab == IRRELEVANT:
                        neg_ref = ref(v, attr)
                        negs.append(
                            NegativeRef(
                                **neg_ref.model_dump(),
                                negative_type=NEG_TYPE[changed],
                                validation_status=_verify(spec, attr, v),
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
                    domain=Domain.INVOICE,
                    query=make_query(spec, attr),
                    positives=[ref(spec, attr)],
                    negatives=negs,
                    also_relevant=also,
                    conflicting=conf,
                    answer=Answer(text=make_answer(spec, attr), annotation_source=AnnotationSource.VERIFIED_REFERENCE),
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
                    provenance=f"formalens.synth.hardnegatives {VERSION} seed={seed}",
                )
                mf.write(rec.model_dump_json() + "\n")
                n_records += 1
                splits[split.value] += 1
    stats = BuildStats(n_specs, n_images, n_records, labels, splits)
    (out_dir / "stats.json").write_text(
        json.dumps(
            {
                "dataset": DATASET,
                "version": VERSION,
                "seed": seed,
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
