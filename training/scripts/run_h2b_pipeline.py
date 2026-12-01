"""H2b: edit-diverse counterfactual negatives, evaluated on a held-out date edit (EXP-0007, EXP-0008).

Training data: ``hardnegatives_0.2.0-fine_s2026_n400``, the same 400 invoices, splits and queries as the EXP-0003
data, plus pages for the finer edits. Three folds; each uses two of the three date edits (year, month, day ±1) as
counterfactual negatives and holds out the third (``training/negatives.py:FOLDS``). Every other attribute keeps only
its default edit, as in EXP-0003. Same hyper-parameters as EXP-0003, training seed 42.

  Phase 1, EXP-0007/<fold>: counterfactual negatives restricted to the fold's edits
  Phase 2, EXP-0008/<fold>: mixed, i.e. a random negative with probability 0.5, otherwise as phase 1

Each model is evaluated on the four stress conditions of EXP-0005. The pre-registered analysis is
``training/scripts/summarise_h2b.py``; it runs after every model. Finished stages are skipped on re-run.

    python training/scripts/run_h2b_pipeline.py
"""

from __future__ import annotations

import argparse
import sys
import time

from run_stress_pipeline import PY, ROOT, ensure_stress_sets, keep_awake, run, stress_eval

sys.path.insert(0, str(ROOT / "training"))
from negatives import FOLDS  # noqa: E402

DATA = ROOT / "datasets" / "generated" / "hardnegatives_0.2.0-fine_s2026_n400"
SEED = 42


def train(name: str, negatives: str, fold: str, steps: int) -> str:
    ckpt = ROOT / "checkpoints" / name
    if not (ckpt / "adapter" / "adapter_config.json").exists():
        run(
            [
                PY,
                "training/scripts/train_colqwen_qlora.py",
                "--data",
                str(DATA),
                "--out",
                str(ckpt),
                "--negatives",
                negatives,
                "--edits",
                fold,
                "--mix-random-p",
                "0.5",
                "--max-steps",
                str(steps),
                "--micro-batch",
                "1",
                "--grad-accum",
                "8",
                "--max-image-tokens",
                "512",
                "--save-every",
                "10",
                "--seed",
                str(SEED),
            ],
            ROOT / "experiments" / f"{name}_train.log",
        )
    return str(ckpt / "adapter")


def summarise() -> None:
    run([PY, "training/scripts/summarise_h2b.py"], ROOT / "experiments" / "H2B_summary.log")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--phase", choices=["1", "2", "all"], default="all")
    args = ap.parse_args()
    if not (DATA / "manifest.jsonl").exists():
        raise SystemExit(f"dataset missing: {DATA}")
    keep_awake()
    ensure_stress_sets()
    phases = [("1", "EXP-0007", "counterfactual"), ("2", "EXP-0008", "mixed")]
    for phase, exp, negatives in phases:
        if args.phase not in (phase, "all"):
            continue
        for fold in FOLDS:
            adapter = train(f"{exp}_{fold}", negatives, fold, args.steps)
            stress_eval(f"{exp}/{fold}", adapter)
            summarise()
        print(time.strftime("%H:%M:%S"), f"PHASE {phase} DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
