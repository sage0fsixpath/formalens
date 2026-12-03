"""EXP-0011: cross-document-type transfer of the H2 adapters to income statements.

Fixed 2026-12-03 before any statement result (research/HYPOTHESES.md, H2 transfer note). Test data:
``statements_0.3.0-statement_s2027_n200``, test split only (held-out template family ``statement_b``, 100 statements,
500 queries). Models were trained on invoices only: pretrained; counterfactual (seeds 42/43/44); random negatives
(seeds 42/43/44). 512 visual tokens; the pretrained model also at 256 (H1-style budget check, descriptive).

Primary (transfer of the year-shift gain): cf − random on ``period`` pairs (fiscal year ±1), seed-averaged per pair,
document-group bootstrap (5,000). "Transfers" if the 95% CI lower bound is > 0. Secondary (descriptive): cf − random
and cf − base on every edit and on all pairs; the ``unit`` edit (identical numbers, different unit) by arm.

    python training/scripts/run_statement_pipeline.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from run_stress_pipeline import PY, ROOT, keep_awake, run
from summarise_stress import E, acc, arm_means, contrast, seed_range

DATA = ROOT / "datasets" / "generated" / "statements_0.3.0-statement_s2027_n200"
COND = "statements"
CK = ROOT / "checkpoints"
MODELS = {
    "EXP-0011/base": "vidore/colqwen2-v1.0",
    "EXP-0011/cf_s42": str(CK / "EXP-0003_cf" / "adapter"),
    "EXP-0011/cf_s43": str(CK / "EXP-0006_cf_s43" / "adapter"),
    "EXP-0011/cf_s44": str(CK / "EXP-0006_cf_s44" / "adapter"),
    "EXP-0011/random_s42": str(CK / "EXP-0004_random" / "adapter"),
    "EXP-0011/random_s43": str(CK / "EXP-0006_random_s43" / "adapter"),
    "EXP-0011/random_s44": str(CK / "EXP-0006_random_s44" / "adapter"),
}
ARMS = {
    "base": ["EXP-0011/base"],
    "cf": ["EXP-0011/cf_s42", "EXP-0011/cf_s43", "EXP-0011/cf_s44"],
    "random": ["EXP-0011/random_s42", "EXP-0011/random_s43", "EXP-0011/random_s44"],
}


def _file(exp_id: str, tokens: int) -> Path:
    return E / exp_id / f"{COND}_results_tokens{tokens}.json"


def evaluate(exp_id: str, model_id: str, budgets: list[int]) -> None:
    todo = [str(t) for t in budgets if not _file(exp_id, t).exists()]
    if not todo:
        return
    run(
        [PY, "training/scripts/run_sensitivity.py", "--exp-id", exp_id, "--data", str(DATA), "--condition", COND]
        + ["--model-id", model_id, "--splits", "test", "--max-image-tokens", *todo],
        E / "EXP-0011.log",
    )


def summarise() -> dict[str, Any]:
    files = {a: [_file(e, 512) for e in ids] for a, ids in ARMS.items()}
    out: dict[str, Any] = {"tokens": 512, "by_edit": {}}
    if not all(f.exists() for fs in files.values() for f in fs):
        return out
    means, per_seed = {}, {}
    for a, fs in files.items():
        means[a], per_seed[a] = arm_means(fs, "edit")
    edits = sorted({v[1] for v in means["base"].values()})
    for lab in [None, *edits]:
        out["by_edit"][lab or "all"] = {
            "acc": {a: acc(m, lab) for a, m in means.items()},
            "cf_minus_random": contrast(means["random"], means["cf"], lab)
            | {"seed_range": seed_range(per_seed["random"], per_seed["cf"], lab)},
            "cf_minus_base": contrast(means["base"], means["cf"], lab),
            "random_minus_base": contrast(means["base"], means["random"], lab),
        }
    p = out["by_edit"].get("period")
    out["primary_transfer_period"] = (
        {"cf_minus_random": p["cf_minus_random"], "transfers": p["cf_minus_random"]["ci95"][0] > 0} if p else None
    )
    b256 = _file("EXP-0011/base", 256)
    if b256.exists():
        m256 = arm_means([b256], "edit")[0]
        out["base_256_by_edit"] = {lab or "all": acc(m256, lab) for lab in [None, *edits]}
    (E / "STATEMENT_summary.json").write_text(json.dumps(out, indent=1), "utf-8")
    print(time.strftime("%H:%M:%S"), "wrote", E / "STATEMENT_summary.json", flush=True)
    return out


def main() -> int:
    if not (DATA / "manifest.jsonl").exists():
        raise SystemExit(f"dataset missing: {DATA}")
    keep_awake()
    for exp_id, model in MODELS.items():
        evaluate(exp_id, model, [512, 256] if exp_id.endswith("/base") else [512])
    summarise()
    print(time.strftime("%H:%M:%S"), "EXP-0011 DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
