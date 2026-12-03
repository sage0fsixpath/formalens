"""Page retrieval on real documents: ViDoRe V3 subsets (CC-BY-4.0), nDCG@k with linear gain.

Embeds every page of a subset with ColQwen2 (released checkpoint or a local QLoRA adapter), caches the page
embeddings in shards so an interrupted run resumes, then scores the subset's queries with exact MaxSim.

    python training/scripts/eval_vidore.py --subset finance_en --exp-id EXP-0009/base
    python training/scripts/eval_vidore.py --subset finance_en --exp-id EXP-0009/cf_s42 \
        --model-id checkpoints/EXP-0003_cf/adapter

Output: experiments/<exp-id>/vidore_<subset>_tokens<N>.json (config, mean metrics, per-query metrics, top-10 run).
Set HF_HOME (e.g. E:\\hf-cache) and download the subset first; nothing is downloaded here.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from formalens.embeddings.colqwen import DEFAULT_MODEL, ColQwen2Embedder  # noqa: E402
from formalens.retrieval.vidore import (  # noqa: E402
    corpus_ids,
    iter_corpus,
    load_qrels,
    load_queries,
    maxsim_matrix,
    mean_metrics,
    per_query_metrics,
    rank,
)

CACHE = Path(os.environ.get("FORMALENS_CACHE", ROOT / "storage" / "vidore_cache"))
SHARD = 100
_savez: Any = np.savez  # numpy stubs reject **kwargs of arrays


PATTERNS = ["corpus/*", "queries/*", "qrels/*", "documents_metadata/*", "README.md"]


def subset_dir(subset: str) -> Path:
    """Local snapshot of the subset (page parquets only, no PDFs), downloaded beforehand with ``PATTERNS``."""
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            f"vidore/vidore_v3_{subset}", repo_type="dataset", allow_patterns=PATTERNS, local_files_only=True
        )
    )


def _slug(model_id: str) -> str:
    p = Path(model_id)
    name = f"{p.parent.name}_{p.name}" if p.exists() else model_id
    return name.replace("/", "_").replace("\\", "_").replace(":", "")


def _git_commit() -> str:
    try:
        return subprocess.run(  # noqa: S603
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,  # noqa: S607
        ).stdout.strip()
    except Exception:
        return "unknown"


def load_cache(cache: Path) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for f in sorted(cache.glob("shard_*.npz")):
        with np.load(f) as z:
            out |= {k: z[k] for k in z.files}
    return out


def embed_pages(emb: ColQwen2Embedder, root: Path, cache: Path, limit: int | None) -> dict[str, np.ndarray]:
    cache.mkdir(parents=True, exist_ok=True)
    done = load_cache(cache)
    ids = corpus_ids(root)[:limit] if limit else corpus_ids(root)
    todo = len([i for i in ids if i not in done])
    print(time.strftime("%H:%M:%S"), f"{len(ids)} pages, {len(ids) - todo} cached, {todo} to embed", flush=True)
    wanted = set(ids)
    buf: dict[str, np.ndarray] = {}
    n_shards = len(list(cache.glob("shard_*.npz")))
    t0 = time.time()
    for cid, img in iter_corpus(root, skip=set(done)):
        if cid not in wanted:
            continue
        buf[cid] = emb.embed_images([img])[0]
        if len(buf) == SHARD:
            _savez(cache / f"shard_{n_shards:05d}.npz", **buf)
            done |= buf
            n_shards += 1
            buf = {}
            rate = len(done) / max(time.time() - t0, 1e-6)
            print(time.strftime("%H:%M:%S"), f"{len(done)}/{len(ids)} pages ({rate:.2f}/s this run)", flush=True)
        if wanted <= (set(done) | set(buf)):
            break
    if buf:
        _savez(cache / f"shard_{n_shards:05d}.npz", **buf)
        done |= buf
    return {i: done[i] for i in ids}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", required=True, help="ViDoRe V3 subset, e.g. finance_en, hr, industrial, energy")
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--model-id", default=DEFAULT_MODEL, help="Hub id or local PEFT adapter directory")
    ap.add_argument("--processor-id", default=DEFAULT_MODEL)
    ap.add_argument("--max-image-tokens", type=int, default=512, help="0 = processor default")
    ap.add_argument("--language", default="english", help="query language; 'all' for every translation")
    ap.add_argument("--limit-pages", type=int, default=None, help="smoke test only: first N pages")
    args = ap.parse_args()

    root = subset_dir(args.subset)
    lang = None if args.language == "all" else args.language
    queries = load_queries(root, lang)
    qrels = load_qrels(root, list(queries))
    queries = {q: t for q, t in queries.items() if q in qrels}
    tokens = args.max_image_tokens
    cache = CACHE / args.subset / f"{_slug(args.model_id)}_tokens{tokens}"
    emb = ColQwen2Embedder(args.model_id, max_image_tokens=tokens or None, processor_id=args.processor_id)

    t0 = time.time()
    pages = embed_pages(emb, root, cache, args.limit_pages)
    t_pages = time.time() - t0
    qids = sorted(queries, key=int)
    qemb = emb.embed_queries([queries[q] for q in qids])
    emb.unload()

    page_ids = list(pages)
    if args.limit_pages:  # smoke test: queries with a relevant page in the sample, judged on those pages only
        keep = set(page_ids)
        qrels = {q: {d: s for d, s in r.items() if d in keep} for q, r in qrels.items()}
        qrels = {q: r for q, r in qrels.items() if r}
        qids = [q for q in qids if q in qrels]
        qemb = [qemb[i] for i, q in enumerate(sorted(queries, key=int)) if q in qrels]
    scores = maxsim_matrix(qemb, [pages[p] for p in page_ids])
    run = {q: rank(scores[i], page_ids, 100) for i, q in enumerate(qids)}
    per_q = per_query_metrics(run, {q: qrels[q] for q in qids})
    result = {
        "config": {
            "subset": args.subset,
            "dataset": f"vidore/vidore_v3_{args.subset}",
            "dataset_revision": root.name,
            "model_id": args.model_id,
            "processor_id": args.processor_id,
            "max_image_tokens": tokens or "default",
            "query_language": args.language,
            "n_pages": len(page_ids),
            "n_queries": len(qids),
            "limit_pages": args.limit_pages,
            "ndcg_gain": "linear",
            "git_commit": _git_commit(),
            "seconds_embedding_pages_this_run": round(t_pages, 1),
        },
        "mean": mean_metrics(per_q),
        "per_query": per_q,
        "run_top10": {q: r[:10] for q, r in run.items()},
    }
    out_dir = ROOT / "experiments" / args.exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f"_limit{args.limit_pages}" if args.limit_pages else ""
    out = out_dir / f"vidore_{args.subset}_tokens{tokens or 'default'}{suffix}.json"
    out.write_text(json.dumps(result, indent=1), "utf-8")
    m = result["mean"]
    print(
        time.strftime("%H:%M:%S"),
        f"{args.subset} {args.exp_id}: nDCG@5 {m['ndcg@5']:.4f}  nDCG@10 {m['ndcg@10']:.4f}  "
        f"R@5 {m['recall@5']:.4f}  ({len(qids)} queries, {len(page_ids)} pages) -> {out}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
