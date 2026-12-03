"""EXP-0010: the mined-negative control arm of H2 (control c), 3 training seeds.

Pre-registered (research/HYPOTHESES.md, H2 control c) before any EXP-0010 result. Same data
(``hardnegatives_0.1.0-pilot_s2026_n400``), hyper-parameters and seeds (42, 43, 44) as the counterfactual and random
arms of EXP-0003/0004/0006. Negatives: one of the pretrained model's top-8 pages of other document groups per query
(``mine_negatives.py``; same pool as the random arm). Each adapter is evaluated on the original test split
(512 tokens), the four EXP-0005 stress conditions and the two ViDoRe V3 subsets of EXP-0009.

Analysis (``summarise``): seed-averaged per-pair correctness, document-group bootstrap (5,000) as in
``summarise_stress.py``. Primary: cf − mined on the original test, reporting-period pairs (the H2 headline type) and
all pairs. Secondary: mined − random, mined − base; the same on every stress condition per edit; ViDoRe nDCG@5.

    python training/scripts/run_mined_pipeline.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

from run_stress_pipeline import PY, ROOT, TRAIN_DATA, keep_awake, original_eval, run, stress_eval
from summarise_stress import CONDITIONS, ORIG_DIRS, STRESS_DIRS, E, acc, arm_means, contrast

SEEDS = (42, 43, 44)
K, TOKENS = 8, 512
MINED = TRAIN_DATA / f"mined_negatives_k{K}_tokens{TOKENS}.json"
VIDORE = ("finance_en", "hr")
MINED_ORIG = [E / f"EXP-0010/mined_s{s}" for s in SEEDS]


def mine() -> None:
    if not MINED.exists():
        run(
            [PY, "training/scripts/mine_negatives.py", "--data", str(TRAIN_DATA), "--k", str(K)],
            E / "EXP-0010_mine.log",
        )


def train(seed: int, steps: int = 100) -> str:
    ckpt = ROOT / "checkpoints" / f"EXP-0010_mined_s{seed}"
    if not (ckpt / "adapter" / "adapter_config.json").exists():
        args = ["--negatives", "mined", "--mined-file", str(MINED), "--max-steps", str(steps)]
        fixed = ["--micro-batch", "1", "--grad-accum", "8", "--max-image-tokens", "512", "--save-every", "10"]
        run(
            [PY, "training/scripts/train_colqwen_qlora.py", "--data", str(TRAIN_DATA), "--out", str(ckpt)]
            + args
            + fixed
            + ["--seed", str(seed)],
            E / f"EXP-0010_mined_s{seed}_train.log",
        )
    return str(ckpt / "adapter")


def vidore_eval(exp_id: str, adapter: str) -> None:
    for subset in VIDORE:
        if (E / exp_id / f"vidore_{subset}_tokens{TOKENS}.json").exists():
            continue
        run(
            [PY, "training/scripts/eval_vidore.py", "--subset", subset, "--exp-id", exp_id, "--model-id", adapter],
            E / "EXP-0010_vidore.log",
        )


def _labels(files: list[Path], key: str) -> list[str]:
    rows = json.loads(files[0].read_text("utf-8"))["pairs"]
    return sorted({r.get(key) or r["negative_type"] for r in rows})


def _block(dirs: dict[str, list[Path]], fname: str, key: str) -> dict[str, Any] | None:
    files = {a: [d / fname for d in ds] for a, ds in dirs.items()}
    if not all(f.exists() for fs in files.values() for f in fs):
        return None
    means = {a: arm_means(fs, key)[0] for a, fs in files.items()}
    labels = [None, *_labels(files["base"], key)]
    out: dict[str, Any] = {}
    for lab in labels:
        name = lab or "all"
        out[name] = {
            "acc": {a: acc(m, lab) for a, m in means.items()},
            "cf_minus_mined": contrast(means["mined"], means["cf"], lab),
            "mined_minus_random": contrast(means["random"], means["mined"], lab),
            "mined_minus_base": contrast(means["base"], means["mined"], lab),
        }
    return out


def summarise() -> None:
    result: dict[str, Any] = {"original_test": None, "stress": {}, "vidore": {}}
    result["original_test"] = _block(ORIG_DIRS | {"mined": MINED_ORIG}, "results_tokens512.json", "negative_type")
    for cond in CONDITIONS:
        c, t = cond.split("_")
        result["stress"][cond] = _block(
            STRESS_DIRS | {"mined": MINED_ORIG}, f"stress_{c}_results_tokens{t}.json", "edit"
        )
    for subset in VIDORE:
        vals = []
        for d in MINED_ORIG:
            f = d / f"vidore_{subset}_tokens{TOKENS}.json"
            if f.exists():
                vals.append(json.loads(f.read_text("utf-8"))["mean"]["ndcg@5"])
        result["vidore"][subset] = {"mined_ndcg@5_per_seed": vals}
    (E / "MINED_summary.json").write_text(json.dumps(result, indent=1), "utf-8")
    print(time.strftime("%H:%M:%S"), "wrote", E / "MINED_summary.json", flush=True)


def main() -> int:
    keep_awake()
    mine()
    for seed in SEEDS:
        adapter = train(seed)
        exp_id = f"EXP-0010/mined_s{seed}"
        original_eval(exp_id, adapter)
        stress_eval(exp_id, adapter)
        summarise()
    for seed in SEEDS:
        vidore_eval(f"EXP-0010/mined_s{seed}", str(ROOT / "checkpoints" / f"EXP-0010_mined_s{seed}" / "adapter"))
    summarise()
    print(time.strftime("%H:%M:%S"), "EXP-0010 DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
