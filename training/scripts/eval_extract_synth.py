"""Field-extraction accuracy on synthetic documents with known values (RapidOCR → label-proximity extraction).

Renders fresh invoices and income statements from the generators (every template, round-robin), optionally applies
the scan degradation, OCRs each page with RapidOCR and runs :func:`formalens.answering.fields.extract`. A field is
correct when the extracted value equals the rendered value (whitespace-normalised; for money the currency
symbol/code is ignored). Synthetic layouts are clean and regular, so this is an upper-bound sanity check of the rule
extractor, not a real-document benchmark.

    python training/scripts/eval_extract_synth.py --n 40 --out experiments/EXTRACT_synth.json
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from formalens.answering.fields import FieldSpec, FieldType, extract  # noqa: E402
from formalens.ocr.engine import RapidOCREngine  # noqa: E402
from formalens.synth import invoices, statements  # noqa: E402
from formalens.synth.degrade import scan_degrade  # noqa: E402

SPECS = {
    "invoice": (
        invoices,
        [
            FieldSpec("invoice_id", FieldType.ID, ("invoice no",)),
            FieldSpec("issue_date", FieldType.DATE),
            FieldSpec("payment_terms", FieldType.TEXT),
            FieldSpec("total", FieldType.MONEY, ("total due",)),
        ],
    ),
    "statement": (
        statements,
        [
            FieldSpec("period", FieldType.TEXT, ("fiscal year",)),
            FieldSpec("unit", FieldType.TEXT, ("figures in",)),
            FieldSpec("revenue", FieldType.MONEY),
            FieldSpec("net_income", FieldType.MONEY, ("net income",)),
        ],
    ),
}
_CUR = re.compile(r"[A-Z]{3}|[$€£¥]")


def same(gold: str, got: str | None, ftype: FieldType) -> bool:
    if got is None:
        return False
    if ftype == FieldType.MONEY:
        got = _CUR.sub("", got)
    return " ".join(gold.split()) == " ".join(got.split())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="documents per type")
    ap.add_argument("--seed", type=int, default=4242)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "EXTRACT_synth.json")
    args = ap.parse_args()
    ocr = RapidOCREngine()
    results: dict = {"config": {"n": args.n, "seed": args.seed, "ocr": "rapidocr"}, "by_type": {}}
    errors: list[dict] = []
    for name, (mod, fields) in SPECS.items():
        rng = random.Random(args.seed)
        tpls = list(mod.TEMPLATES.values())
        counts = {c: {f.name: 0 for f in fields} for c in ("clean", "scan")}
        for i in range(args.n):
            spec = mod.random_spec(rng, f"{name}{i:04d}")
            tpl = tpls[i % len(tpls)]
            r = mod.render(spec, tpl)
            gold = spec.field_text()
            for cond in ("clean", "scan"):
                img = r.image if cond == "clean" else scan_degrade(r.image, r.field_boxes, rng)[0]
                spans = ocr.recognize(img)
                for fv, f in zip(extract(fields, [(1, spans)]), fields, strict=True):
                    ok = same(gold[f.name], fv.value, f.type)
                    counts[cond][f.name] += ok
                    if not ok and len(errors) < 60:
                        errors.append(
                            {
                                "type": name,
                                "cond": cond,
                                "template": tpl.template_id,
                                "field": f.name,
                                "gold": gold[f.name],
                                "got": fv.value,
                                "label": fv.label_text,
                                "position": fv.position,
                            }
                        )
            print(time.strftime("%H:%M:%S"), name, i + 1, "/", args.n, flush=True)
        results["by_type"][name] = {c: {f: round(v / args.n, 4) for f, v in cnt.items()} for c, cnt in counts.items()}
    results["errors_sample"] = errors
    args.out.write_text(json.dumps(results, indent=1), "utf-8")
    print(json.dumps(results["by_type"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
