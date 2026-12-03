"""EXP-0009: real-document check of the H2 adapters on ViDoRe V3 enterprise subsets.

Question (H2's side condition, research/HYPOTHESES.md): does QLoRA fine-tuning on synthetic invoices cost
retrieval quality on real documents? H2 pre-registered a tolerance of 1 nDCG@5 point. The test was fixed here
before any ViDoRe result existed:

  * subsets finance_en and hr (ViDoRe V3, CC-BY-4.0), English queries, all pages of each subset as corpus
  * models at 512 visual tokens (the training budget): pretrained; counterfactual-negative adapters
    (EXP-0003 seed 42, EXP-0006 seeds 43/44); random-negative adapters (EXP-0004 seed 42, EXP-0006 seeds 43/44)
  * endpoint nDCG@5 (linear gain); seed-averaged per query; paired bootstrap over queries (5,000 resamples)
  * "no harm" for an arm if the 95% CI lower bound of (arm − pretrained) ≥ −0.01, separately per subset
  * the pretrained model is also run at the processor's default budget, as a sanity check against
    published numbers (not part of the test)

Stages are skipped when their output exists; page embeddings are cached, so the script can be re-run.

    python training/scripts/run_vidore_pipeline.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
from run_stress_pipeline import PY, ROOT, keep_awake, run

sys.path.insert(0, str(ROOT / "backend"))
from formalens.retrieval.vidore import paired_bootstrap  # noqa: E402

E = ROOT / "experiments"
SUBSETS = ("finance_en", "hr")
TOKENS = 512
DELTA = -0.01
CK = ROOT / "checkpoints"
ARMS: dict[str, list[tuple[str, str]]] = {
    "base": [("EXP-0009/base", "vidore/colqwen2-v1.0")],
    "cf": [
        ("EXP-0009/cf_s42", str(CK / "EXP-0003_cf" / "adapter")),
        ("EXP-0009/cf_s43", str(CK / "EXP-0006_cf_s43" / "adapter")),
        ("EXP-0009/cf_s44", str(CK / "EXP-0006_cf_s44" / "adapter")),
    ],
    "random": [
        ("EXP-0009/random_s42", str(CK / "EXP-0004_random" / "adapter")),
        ("EXP-0009/random_s43", str(CK / "EXP-0006_random_s43" / "adapter")),
        ("EXP-0009/random_s44", str(CK / "EXP-0006_random_s44" / "adapter")),
    ],
}


def result_path(exp_id: str, subset: str, tokens: int | str) -> Path:
    return E / exp_id / f"vidore_{subset}_tokens{tokens}.json"


def evaluate(exp_id: str, model_id: str, subset: str, tokens: int) -> None:
    if result_path(exp_id, subset, tokens or "default").exists():
        return
    run(
        [
            PY,
            "training/scripts/eval_vidore.py",
            "--subset",
            subset,
            "--exp-id",
            exp_id,
            "--model-id",
            model_id,
            "--max-image-tokens",
            str(tokens),
        ],
        E / "EXP-0009_vidore.log",
    )


def _per_query(exp_id: str, subset: str, metric: str, tokens: int | str = TOKENS) -> dict[str, float] | None:
    p = result_path(exp_id, subset, tokens)
    if not p.exists():
        return None
    pq = json.loads(p.read_text("utf-8"))["per_query"]
    return {q: r[metric] for q, r in pq.items()}


def summarise() -> dict:
    out: dict = {"tokens": TOKENS, "delta": DELTA, "subsets": {}}
    for subset in SUBSETS:
        row: dict = {}
        means: dict[str, dict[str, dict[str, float]]] = {}
        for metric in ("ndcg@5", "ndcg@10", "recall@5"):
            for arm, runs in ARMS.items():
                loaded = [_per_query(e, subset, metric) for e, _ in runs]
                seeds = [s for s in loaded if s is not None]
                if len(seeds) < len(loaded):
                    continue
                means.setdefault(arm, {})[metric] = {q: float(np.mean([s[q] for s in seeds])) for q in sorted(seeds[0])}
                row.setdefault(arm, {})[metric] = float(np.mean(list(means[arm][metric].values())))
                row[arm][f"{metric}_per_seed"] = [float(np.mean(list(s.values()))) for s in seeds]
        base_default = _per_query("EXP-0009/base", subset, "ndcg@5", "default")
        if base_default:
            row["base_default_tokens"] = {"ndcg@5": float(np.mean(list(base_default.values())))}
        if "base" in means:
            for arm in ("cf", "random"):
                if arm in means:
                    c = paired_bootstrap(means["base"]["ndcg@5"], means[arm]["ndcg@5"])
                    c["no_harm"] = c["ci95"][0] >= DELTA
                    row[f"{arm}_vs_base_ndcg@5"] = c
            if "cf" in means and "random" in means:
                row["cf_vs_random_ndcg@5"] = paired_bootstrap(means["random"]["ndcg@5"], means["cf"]["ndcg@5"])
        out["subsets"][subset] = row
    (E / "VIDORE_summary.json").write_text(json.dumps(out, indent=1), "utf-8")
    print(time.strftime("%H:%M:%S"), "wrote", E / "VIDORE_summary.json", flush=True)
    return out


def main() -> int:
    keep_awake()
    for subset in SUBSETS:
        for _arm, runs in ARMS.items():
            for exp_id, model_id in runs:
                evaluate(exp_id, model_id, subset, TOKENS)
                summarise()
        evaluate("EXP-0009/base", "vidore/colqwen2-v1.0", subset, 0)
        summarise()
    print(time.strftime("%H:%M:%S"), "EXP-0009 DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
