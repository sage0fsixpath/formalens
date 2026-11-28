"""Experiment: pairwise counterfactual sensitivity of a visual retriever on FormaLens-HardNegatives.

    python training/scripts/run_sensitivity.py --exp-id EXP-0001 --n-specs 40 --max-image-tokens 0 256

Builds the dataset (if missing), evaluates each image-token budget (0 = processor default), and writes
experiments/<exp-id>/{config.json, results_<budget>.json, registry_entry.json}. The dataset images go to
datasets/generated/ (git-ignored); the manifest hash is recorded so results are traceable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from formalens.embeddings.colqwen import DEFAULT_MODEL, ColQwen2Embedder  # noqa: E402
from formalens.schemas.training import Split  # noqa: E402
from formalens.synth.evaluate import evaluate, load_records  # noqa: E402
from formalens.synth.hardnegatives import VERSION, build  # noqa: E402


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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-id", required=True)
    ap.add_argument("--n-specs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--model-id", default=DEFAULT_MODEL)
    ap.add_argument("--max-image-tokens", type=int, nargs="+", default=[0])
    ap.add_argument("--splits", nargs="*", default=[], help="restrict to splits (default: all)")
    ap.add_argument("--processor-id", default=DEFAULT_MODEL, help="processor source (use with a local adapter dir)")
    ap.add_argument("--data", type=Path, help="existing dataset dir (e.g. a stress set); overrides --seed/--n-specs")
    ap.add_argument("--condition", default="", help="label prefixed to result files, e.g. stress_scan")
    args = ap.parse_args()

    if args.data:
        data_dir = args.data.resolve()
        meta = json.loads((data_dir / "stats.json").read_text("utf-8"))
        version, args.seed, args.n_specs = meta["version"], meta["seed"], meta["specs"]
    else:
        version = VERSION
        data_dir = ROOT / "datasets" / "generated" / f"hardnegatives_{VERSION}_s{args.seed}_n{args.n_specs}"
        if not (data_dir / "manifest.jsonl").exists():
            build(data_dir, args.n_specs, args.seed)
    prefix = f"{args.condition}_" if args.condition else ""
    manifest_hash = hashlib.sha256((data_dir / "manifest.jsonl").read_bytes()).hexdigest()
    splits = [Split(s) for s in args.splits] or None
    records = load_records(data_dir / "manifest.jsonl", splits)

    out = ROOT / "experiments" / args.exp_id
    out.mkdir(parents=True, exist_ok=True)
    import torch

    config = {
        "exp_id": args.exp_id,
        "git_commit": _git_commit(),
        "dataset": {
            "version": version,
            "path": data_dir.relative_to(ROOT).as_posix() if data_dir.is_relative_to(ROOT) else str(data_dir),
            "seed": args.seed,
            "n_specs": args.n_specs,
            "manifest_sha256": manifest_hash,
            "splits": args.splits or "all",
            "n_records": len(records),
        },
        "model_id": args.model_id,
        "processor_id": args.processor_id,
        "max_image_tokens": args.max_image_tokens,
        "hardware": {
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "platform": platform.platform(),
            "torch": torch.__version__,
        },
        "condition": args.condition or None,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out / f"{prefix}config.json").write_text(json.dumps(config, indent=2), "utf-8")

    summaries = {}
    for budget in args.max_image_tokens:
        emb = ColQwen2Embedder(args.model_id, max_image_tokens=budget or None, processor_id=args.processor_id)
        t0 = time.time()
        try:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            res = evaluate(records, data_dir, emb)
            res["seconds"] = round(time.time() - t0, 1)
            res["peak_vram_gb"] = (
                round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else None
            )
            res["max_image_tokens"] = budget or "processor_default"
        finally:
            emb.unload()
        (out / f"{prefix}results_tokens{budget or 'default'}.json").write_text(json.dumps(res, indent=2), "utf-8")
        summaries[str(budget or "default")] = {k: v["pairwise_accuracy"] for k, v in res["by_type"].items()}
        print(
            json.dumps(
                {"budget": budget or "default", "seconds": res["seconds"], **summaries[str(budget or "default")]}
            )
        )

    entry = {
        **config,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "completed",
        "artifacts": sorted(p.name for p in out.iterdir()),
        "summary_pairwise_accuracy": summaries,
    }
    (out / f"{prefix}registry_entry.json").write_text(json.dumps(entry, indent=2), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
