"""End-to-end benchmark of a running FormaLens server, driven only through the public SDK.

Corpus (uploaded one file per page, as a client would):
  * synthetic invoices and income statements from the generators (half clean, half scan-degraded), known values;
  * real enterprise pages from ViDoRe V3 ``hr`` (CC-BY-4.0): every page judged relevant for a sample of English
    queries, plus random distractor pages from the same corpus.

Measures: upload+ingestion latency per page (OCR included); first visual search (embeds every page with ColQwen2);
search latency per mode; ViDoRe retrieval quality per mode (recall@5, nDCG@5 with linear gain, restricted to the
uploaded pages); extractive ``/query`` accuracy and ``/extract`` accuracy on the synthetic documents.

    python training/scripts/bench_live_api.py --url http://127.0.0.1:8000 --out experiments/BENCH_live_api.json
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from formalens import FormaLens  # noqa: E402
from formalens.retrieval.metrics import ndcg_at_k, recall_at_k  # noqa: E402
from formalens.retrieval.vidore import iter_corpus, load_qrels, load_queries  # noqa: E402
from formalens.synth import invoices, statements  # noqa: E402
from formalens.synth.degrade import scan_degrade  # noqa: E402


def log(*a: object) -> None:
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def png(img) -> bytes:  # type: ignore[no-untyped-def]
    b = io.BytesIO()
    img.convert("RGB").save(b, "PNG")
    return b.getvalue()


def pct(xs: list[float]) -> dict[str, float]:
    s = sorted(xs)
    return {
        "n": len(s),
        "p50": round(statistics.median(s), 3),
        "p95": round(s[min(len(s) - 1, int(0.95 * len(s)))], 3),
        "mean": round(statistics.fmean(s), 3),
        "max": round(s[-1], 3),
    }


def upload(fl: FormaLens, ws: str, name: str, data: bytes, tmp: Path) -> tuple[str, float]:
    f = tmp / name
    f.write_bytes(data)
    t0 = time.perf_counter()
    r = fl.upload(f, ws)
    dt = time.perf_counter() - t0
    f.unlink()
    if r.job.status != "succeeded":
        raise RuntimeError(f"{name}: {r.job.status} {r.job.error}")
    return r.document_id, dt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--n-synth", type=int, default=20, help="documents per synthetic type")
    ap.add_argument("--n-queries", type=int, default=40, help="ViDoRe hr queries")
    ap.add_argument("--n-pages", type=int, default=150, help="ViDoRe pages uploaded (relevant + distractors)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=ROOT / "experiments" / "BENCH_live_api.json")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    tmp = ROOT / "storage" / "bench_upload_tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    fl = FormaLens(args.url, timeout=1800, retries=0)
    ws = fl.create_workspace(f"bench-{time.strftime('%Y%m%d-%H%M%S')}").id
    out: dict = {"config": vars(args) | {"out": str(args.out)}, "server_models": fl.models()}

    # ---------------------------------------------------------------- synthetic corpus
    synth: list[dict] = []
    ingest_synth: list[float] = []
    for kind, mod in (("invoice", invoices), ("statement", statements)):
        tpls = list(mod.TEMPLATES.values())
        for i in range(args.n_synth):
            spec = mod.random_spec(rng, f"{kind}{i:03d}")
            r = mod.render(spec, tpls[i % len(tpls)])
            scan = i % 2 == 1
            img = scan_degrade(r.image, r.field_boxes, rng)[0] if scan else r.image
            doc, dt = upload(fl, ws, f"{kind}_{i:03d}.png", png(img), tmp)
            ingest_synth.append(dt)
            synth.append({"kind": kind, "scan": scan, "doc": doc, "gold": spec.field_text()})
        log("uploaded", args.n_synth, kind)

    # ---------------------------------------------------------------- ViDoRe hr pages
    from eval_vidore import subset_dir

    root = subset_dir("hr")
    queries = load_queries(root)
    qrels = load_qrels(root, list(queries))
    qids = rng.sample(sorted(q for q in qrels if qrels[q]), args.n_queries)
    relevant = {c for q in qids for c in qrels[q]}
    from formalens.retrieval.vidore import corpus_ids

    others = sorted(set(corpus_ids(root)) - relevant)
    keep = relevant | set(rng.sample(others, max(0, args.n_pages - len(relevant))))
    page_doc: dict[str, str] = {}
    ingest_real: list[float] = []
    for cid, img in iter_corpus(root, skip=set(corpus_ids(root)) - keep):
        doc, dt = upload(fl, ws, f"hr_{cid}.png", png(img), tmp)
        page_doc[cid] = doc
        ingest_real.append(dt)
        if len(page_doc) % 25 == 0:
            log("uploaded", len(page_doc), "/", len(keep), "ViDoRe pages")
    doc_page = {d: c for c, d in page_doc.items()}
    out["corpus"] = {
        "synthetic_docs": len(synth),
        "vidore_pages": len(page_doc),
        "vidore_relevant_pages": len(relevant),
        "vidore_queries": len(qids),
    }
    out["ingest_seconds_per_page"] = {"synthetic_png": pct(ingest_synth), "vidore_png": pct(ingest_real)}

    # ---------------------------------------------------------------- visual warm-up (embeds every page once)
    t0 = time.perf_counter()
    fl.search("warm-up", ws, mode="visual", top_k=1)
    out["visual_first_search_seconds"] = round(time.perf_counter() - t0, 1)
    log("visual warm-up", out["visual_first_search_seconds"], "s")

    # ---------------------------------------------------------------- ViDoRe retrieval quality + latency
    vdocs = list(page_doc.values())
    out["vidore_retrieval"] = {}
    for mode in ("text", "visual", "hybrid"):
        lat, rec, ndcg = [], [], []
        for q in qids:
            t0 = time.perf_counter()
            res = fl.search(queries[q], ws, mode=mode, top_k=5, document_ids=vdocs)
            lat.append(time.perf_counter() - t0)
            ranking = [doc_page[h.document_id] for h in res.hits]
            rel = {c: s for c, s in qrels[q].items() if c in page_doc}
            rec.append(recall_at_k(ranking, set(rel), 5))
            ndcg.append(ndcg_at_k(ranking, rel, 5, gain_fn="linear"))
        out["vidore_retrieval"][mode] = {
            "recall@5": round(statistics.fmean(rec), 4),
            "ndcg@5": round(statistics.fmean(ndcg), 4),
            "latency_s": pct(lat),
        }
        log("vidore", mode, out["vidore_retrieval"][mode])

    # ---------------------------------------------------------------- extractive /query on synthetic documents
    def norm(s: str) -> str:
        return " ".join(s.split())

    qa = {"invoice": [], "statement": []}
    qa_lat: list[float] = []
    for d in synth:
        g = d["gold"]
        if d["kind"] == "invoice":
            question, gold = f"What is the total due on invoice {g['invoice_id']}?", g["total"]
        else:
            question, gold = f"What was the net income of {g['company']} in {g['period']}?", g["net_income"]
        t0 = time.perf_counter()
        a = fl.query(question, ws, top_k=5)
        qa_lat.append(time.perf_counter() - t0)
        right_doc = bool(a.citations) and a.citations[0].document_id == d["doc"]
        qa[d["kind"]].append(
            {
                "scan": d["scan"],
                "answered": not a.abstained,
                "correct": (not a.abstained) and right_doc and norm(gold) in norm(a.answer or ""),
                "right_doc": right_doc,
            }
        )
    out["query_extractive"] = {
        k: {
            "n": len(v),
            "answered": round(statistics.fmean(x["answered"] for x in v), 3),
            "correct": round(statistics.fmean(x["correct"] for x in v), 3),
            "top_citation_right_document": round(statistics.fmean(x["right_doc"] for x in v), 3),
            "correct_clean": round(statistics.fmean(x["correct"] for x in v if not x["scan"]), 3),
            "correct_scan": round(statistics.fmean(x["correct"] for x in v if x["scan"]), 3),
        }
        for k, v in qa.items()
    }
    out["query_latency_s"] = pct(qa_lat)
    log("query", out["query_extractive"])

    # ---------------------------------------------------------------- /extract on synthetic documents
    fields = {
        "invoice": [
            {"name": "invoice_id", "type": "id", "labels": ["invoice no"]},
            {"name": "issue_date", "type": "date"},
            {"name": "payment_terms", "type": "text"},
            {"name": "total", "type": "money", "labels": ["total due"]},
        ],
        "statement": [
            {"name": "period", "type": "text", "labels": ["fiscal year"]},
            {"name": "unit", "type": "text", "labels": ["figures in"]},
            {"name": "revenue", "type": "money"},
            {"name": "net_income", "type": "money", "labels": ["net income"]},
        ],
    }
    ex: dict[str, dict[str, list[bool]]] = {}
    ex_lat: list[float] = []
    for d in synth:
        t0 = time.perf_counter()
        r = fl.extract(d["doc"], fields[d["kind"]], ws)
        ex_lat.append(time.perf_counter() - t0)
        for v in r.fields:
            ftype = next(f["type"] for f in fields[d["kind"]] if f["name"] == v.name)
            got = re.sub(r"[A-Z]{3}|[$€£¥]", "", v.value or "") if ftype == "money" else (v.value or "")
            ok = v.value is not None and norm(got) == norm(d["gold"][v.name])
            ex.setdefault(d["kind"], {}).setdefault(v.name, []).append(ok)
    out["extract_accuracy"] = {k: {f: round(statistics.fmean(v), 3) for f, v in fs.items()} for k, fs in ex.items()}
    out["extract_latency_s"] = pct(ex_lat)
    log("extract", out["extract_accuracy"])

    args.out.write_text(json.dumps(out, indent=1), "utf-8")
    log("wrote", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
