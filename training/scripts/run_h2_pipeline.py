"""H2 pipeline: baseline vs. QLoRA with counterfactual negatives vs. QLoRA with random negatives.

All evaluations: held-out template family (test split), same image-token budget as training.
Each stage is skipped if its output already exists, so the pipeline can be re-run after an interruption
(training itself resumes from its last checkpoint).

    python training/scripts/run_h2_pipeline.py --steps 100 --tokens 512
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from formalens.synth.evaluate import paired_comparison  # noqa: E402

PY = sys.executable
SEED, N_SPECS = 2026, 400
DATA = ROOT / "datasets" / "generated" / f"hardnegatives_0.1.0-pilot_s{SEED}_n{N_SPECS}"
TYPES = [
    "all",
    "entity_substitution",
    "invoice_id_change",
    "form_value_change",
    "numeric_value_change",
    "unit_change",
    "reporting_period_mismatch",
]


def run(cmd: list[str], log: Path) -> None:
    print(time.strftime("%H:%M:%S"), " ".join(cmd), flush=True)
    with open(log, "a", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=False)  # noqa: S603
    if r.returncode != 0:
        raise SystemExit(f"failed ({r.returncode}): see {log}")


def evaluate_stage(exp: str, model_id: str, tokens: int) -> Path:
    out = ROOT / "experiments" / exp / f"results_tokens{tokens}.json"
    if not out.exists():
        run(
            [
                PY,
                "training/scripts/run_sensitivity.py",
                "--exp-id",
                exp,
                "--n-specs",
                str(N_SPECS),
                "--seed",
                str(SEED),
                "--model-id",
                model_id,
                "--max-image-tokens",
                str(tokens),
                "--splits",
                "test",
            ],
            ROOT / "experiments" / f"{exp}.log",
        )
    return out


def train_stage(name: str, negatives: str, steps: int, tokens: int) -> Path:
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
                "--max-steps",
                str(steps),
                "--micro-batch",
                "1",
                "--grad-accum",
                "8",
                "--max-image-tokens",
                str(tokens),
                "--save-every",
                "10",
            ],
            ROOT / "experiments" / f"{name}_train.log",
        )
    return ckpt / "adapter"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--tokens", type=int, default=512)
    args = ap.parse_args()
    if not (DATA / "manifest.jsonl").exists():
        raise SystemExit(f"dataset missing: {DATA}")

    base = evaluate_stage("EXP-0002", "vidore/colqwen2-v1.0", args.tokens)
    cf = evaluate_stage(
        "EXP-0003", str(train_stage("EXP-0003_cf", "counterfactual", args.steps, args.tokens)), args.tokens
    )
    rnd = evaluate_stage(
        "EXP-0004", str(train_stage("EXP-0004_random", "random", args.steps, args.tokens)), args.tokens
    )

    load = lambda p: json.loads(p.read_text("utf-8"))["pairs"]  # noqa: E731
    b, c, r = load(base), load(cf), load(rnd)
    comparisons = {}
    for name, (x, y) in {"cf_vs_base": (b, c), "random_vs_base": (b, r), "cf_vs_random": (r, c)}.items():
        comparisons[name] = [paired_comparison(x, y, None if t == "all" else t) for t in TYPES]
    out = ROOT / "experiments" / "H2_comparison.json"
    out.write_text(
        json.dumps({"tokens": args.tokens, "steps": args.steps, "comparisons": comparisons}, indent=2), "utf-8"
    )
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
