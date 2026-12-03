"""Mine hard negatives with the pretrained ColQwen2 for the 'mined' training arm (H2 control c).

For every training query, rank the original pages of all *other* document groups in the training split (the same
pool the 'random' arm samples from) with the pretrained model, and keep the top ``k``. Counterfactual variants are
never in the pool, so this arm sees only naturally similar invoices, not controlled edits.

    python training/scripts/mine_negatives.py --data datasets/generated/hardnegatives_0.1.0-pilot_s2026_n400

Output (default ``<data>/mined_negatives_k<k>_tokens<N>.json``): {"config": ..., "negatives": {record_id: [paths]},
"top1_score_gap": ...}. Generated data, git-ignored with the dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(ROOT / "training"))

from PIL import Image  # noqa: E402

from formalens.embeddings.colqwen import DEFAULT_MODEL, ColQwen2Embedder  # noqa: E402
from formalens.retrieval.vidore import maxsim_matrix  # noqa: E402
from formalens.schemas.training import Split  # noqa: E402
from formalens.synth.evaluate import load_records  # noqa: E402
from negatives import top_k_mined  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--max-image-tokens", type=int, default=512)
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    records = [r for r in load_records(args.data / "manifest.jsonl", [Split.TRAIN]) if r.negatives]
    pool = sorted({p.image_path for r in records for p in r.positives})
    print(time.strftime("%H:%M:%S"), f"{len(records)} queries, {len(pool)} pool pages", flush=True)
    emb = ColQwen2Embedder(args.model_id, max_image_tokens=args.max_image_tokens)
    pages = []
    for i, p in enumerate(pool, start=1):
        with Image.open(args.data / p) as im:
            pages.append(emb.embed_images([im.convert("RGB")])[0])
        if i % 50 == 0:
            print(time.strftime("%H:%M:%S"), f"{i}/{len(pool)} pages", flush=True)
    queries = emb.embed_queries([r.query for r in records])
    emb.unload()
    scores = maxsim_matrix(queries, pages)
    pos_index = {p: i for i, p in enumerate(pool)}
    negatives, gaps = {}, []
    for qi, r in enumerate(records):
        negatives[r.id] = top_k_mined(r, scores[qi].tolist(), pool, args.k)
        pos = scores[qi][pos_index[r.positives[0].image_path]]
        gaps.append(float(pos - scores[qi][pos_index[negatives[r.id][0]]]))
    out = args.out or args.data / f"mined_negatives_k{args.k}_tokens{args.max_image_tokens}.json"
    result = {
        "config": {
            "data": args.data.name,
            "model_id": args.model_id,
            "k": args.k,
            "max_image_tokens": args.max_image_tokens,
            "n_queries": len(records),
            "pool_pages": len(pool),
        },
        # Positive minus hardest mined negative, raw MaxSim. Negative values: the mined page outranks the positive.
        "top1_score_gap": {
            "mean": float(np.mean(gaps)),
            "min": float(np.min(gaps)),
            "fraction_below_zero": float(np.mean(np.array(gaps) < 0)),
        },
        "negatives": negatives,
    }
    out.write_text(json.dumps(result, indent=1), "utf-8")
    print(time.strftime("%H:%M:%S"), "wrote", out, json.dumps(result["top1_score_gap"]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
