"""Stress test + seed replication for H2 (EXP-0005, EXP-0006).

Stress sets (test only, never used for training): 100 new invoices from the held-out template family ``invoice_b``,
data seed 3030, with the original six edits **plus** finer edits (date day/month ±1, last invoice-ID digit,
total change < 1.00, one vendor word). Two image conditions with identical content: ``clean`` and ``scan``
(``formalens.synth.degrade``). Each model is evaluated at 512 and 256 visual tokens on both, giving a 2×2 design.

Phase A (EXP-0005): pretrained, counterfactual (seed 42) and random (seed 42) adapters from EXP-0003/0004.
Phase B (EXP-0006): both arms retrained with training seeds 43 and 44 (same data, same hyper-parameters), each
evaluated on the original test split (as EXP-0002..0004) and on the stress conditions.

Every stage is skipped when its output exists, so the script can be re-run after an interruption.

    python training/scripts/run_stress_pipeline.py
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
from formalens.synth.hardnegatives import build  # noqa: E402

PY = sys.executable
TRAIN_DATA = ROOT / "datasets" / "generated" / "hardnegatives_0.1.0-pilot_s2026_n400"
STRESS_SEED, STRESS_N, STRESS_VERSION = 3030, 100, "0.2.0-stress"
STRESS = {
    cond: ROOT / "datasets" / "generated" / f"stress_{STRESS_VERSION}_s{STRESS_SEED}_n{STRESS_N}_{cond}"
    for cond in ("clean", "scan")
}
CONDITIONS = [("clean", 512), ("scan", 512), ("clean", 256), ("scan", 256)]
BASE_MODEL = "vidore/colqwen2-v1.0"
SEED0 = 42  # training seed used by EXP-0003 / EXP-0004


def keep_awake() -> None:
    """Ask Windows not to idle-sleep while this process runs (released automatically when it exits).

    No admin rights needed. A closed lid or a manual Sleep still suspends the machine; the pipelines resume on re-run.
    """
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def run(cmd: list[str], log: Path) -> None:
    print(time.strftime("%H:%M:%S"), " ".join(cmd), flush=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a", encoding="utf-8") as f:
        r = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, check=False)  # noqa: S603
    if r.returncode != 0:
        raise SystemExit(f"failed ({r.returncode}): see {log}")


def ensure_stress_sets() -> None:
    for cond, path in STRESS.items():
        if not (path / "stats.json").exists():
            print(time.strftime("%H:%M:%S"), "building", path.name, flush=True)
            build(
                path,
                STRESS_N,
                STRESS_SEED,
                families=("invoice_b",),
                fine_edits=True,
                degrade=cond == "scan",
                version=STRESS_VERSION,
            )


def stress_eval(exp_dir: str, model_id: str) -> None:
    for cond in STRESS:
        budgets = [
            str(t)
            for c, t in CONDITIONS
            if c == cond and not (ROOT / "experiments" / exp_dir / f"stress_{cond}_results_tokens{t}.json").exists()
        ]
        if not budgets:
            continue
        run(
            [
                PY,
                "training/scripts/run_sensitivity.py",
                "--exp-id",
                exp_dir,
                "--data",
                str(STRESS[cond]),
                "--condition",
                f"stress_{cond}",
                "--model-id",
                model_id,
                "--max-image-tokens",
                *budgets,
            ],
            ROOT / "experiments" / f"{exp_dir.replace('/', '_')}_stress.log",
        )


def original_eval(exp_dir: str, model_id: str) -> None:
    out = ROOT / "experiments" / exp_dir / "results_tokens512.json"
    if out.exists():
        return
    run(
        [
            PY,
            "training/scripts/run_sensitivity.py",
            "--exp-id",
            exp_dir,
            "--n-specs",
            "400",
            "--seed",
            "2026",
            "--model-id",
            model_id,
            "--max-image-tokens",
            "512",
            "--splits",
            "test",
        ],
        ROOT / "experiments" / f"{exp_dir.replace('/', '_')}.log",
    )


def train(name: str, negatives: str, seed: int, steps: int) -> str:
    ckpt = ROOT / "checkpoints" / name
    if not (ckpt / "adapter" / "adapter_config.json").exists():
        run(
            [
                PY,
                "training/scripts/train_colqwen_qlora.py",
                "--data",
                str(TRAIN_DATA),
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
                "512",
                "--save-every",
                "10",
                "--seed",
                str(seed),
            ],
            ROOT / "experiments" / f"{name}_train.log",
        )
    return str(ckpt / "adapter")


# ------------------------------------------------------------------ comparisons
def _pairs(path: Path) -> list[dict] | None:
    return json.loads(path.read_text("utf-8"))["pairs"] if path.exists() else None


def _contrasts(base: list[dict], cf: list[dict], rnd: list[dict], keys: list[tuple[str, str | None]]) -> dict:
    out: dict = {}
    for name, (a, b) in {"cf_vs_base": (base, cf), "random_vs_base": (base, rnd), "cf_vs_random": (rnd, cf)}.items():
        rows = []
        for kind, value in keys:
            try:
                rows.append(
                    paired_comparison(
                        a, b, negative_type=value if kind == "type" else None, edit=value if kind == "edit" else None
                    )
                )
            except ValueError:
                continue
        out[name] = rows
    return out


def write_comparisons() -> Path:
    exp = ROOT / "experiments"
    models = {SEED0: ("EXP-0005/cf_s42", "EXP-0005/random_s42")} | {
        s: (f"EXP-0006/cf_s{s}", f"EXP-0006/random_s{s}") for s in (43, 44)
    }
    result: dict = {"stress": {}, "original_test": {}}
    for cond, tokens in CONDITIONS:
        fname = f"stress_{cond}_results_tokens{tokens}.json"
        base = _pairs(exp / "EXP-0005" / "base" / fname)
        if base is None:
            continue
        edits = sorted({p["edit"] for p in base if "edit" in p})
        keys = [("type", None)] + [("edit", e) for e in edits]
        per_seed = {}
        for seed, (cf_dir, rnd_dir) in models.items():
            cf, rnd = _pairs(exp / cf_dir / fname), _pairs(exp / rnd_dir / fname)
            if cf is not None and rnd is not None:
                per_seed[str(seed)] = _contrasts(base, cf, rnd, keys)
        result["stress"][f"{cond}_{tokens}"] = per_seed
    base = _pairs(exp / "EXP-0002" / "results_tokens512.json")
    orig = {SEED0: (exp / "EXP-0003", exp / "EXP-0004")} | {
        s: (exp / "EXP-0006" / f"cf_s{s}", exp / "EXP-0006" / f"random_s{s}") for s in (43, 44)
    }
    if base is not None:
        types = sorted({p["negative_type"] for p in base})
        keys = [("type", None)] + [("type", t) for t in types]
        for seed, (cf_path, rnd_path) in orig.items():
            cf, rnd = _pairs(cf_path / "results_tokens512.json"), _pairs(rnd_path / "results_tokens512.json")
            if cf is not None and rnd is not None:
                result["original_test"][str(seed)] = _contrasts(base, cf, rnd, keys)
    out = exp / "STRESS_comparison.json"
    out.write_text(json.dumps(result, indent=1), "utf-8")
    print(time.strftime("%H:%M:%S"), "wrote", out, flush=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--phase", choices=["A", "B", "all"], default="all")
    args = ap.parse_args()
    keep_awake()
    ensure_stress_sets()

    if args.phase in ("A", "all"):
        stress_eval("EXP-0005/base", BASE_MODEL)
        stress_eval("EXP-0005/cf_s42", str(ROOT / "checkpoints" / "EXP-0003_cf" / "adapter"))
        stress_eval("EXP-0005/random_s42", str(ROOT / "checkpoints" / "EXP-0004_random" / "adapter"))
        write_comparisons()
        print(time.strftime("%H:%M:%S"), "PHASE A DONE", flush=True)

    if args.phase in ("B", "all"):
        for seed in (43, 44):
            for arm, neg in (("cf", "counterfactual"), ("random", "random")):
                adapter = train(f"EXP-0006_{arm}_s{seed}", neg, seed, args.steps)
                original_eval(f"EXP-0006/{arm}_s{seed}", adapter)
                stress_eval(f"EXP-0006/{arm}_s{seed}", adapter)
                write_comparisons()
        print(time.strftime("%H:%M:%S"), "PHASE B DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
