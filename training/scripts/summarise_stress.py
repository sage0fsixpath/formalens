"""Seed-pooled paired contrasts for EXP-0005/0006 → experiments/STRESS_summary.json and a Markdown table on stdout.

For each pair (query, negative) the correctness of an arm is averaged over its training seeds (42, 43, 44); the
difference between arms is then bootstrapped over document groups (5,000 resamples). This captures test-sample
uncertainty for the seed-averaged model; seed-to-seed spread is reported separately as the min–max of per-seed
differences. Read-only: uses the result files only.
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
E = ROOT / "experiments"
SEEDS = (42, 43, 44)
STRESS_DIRS = {
    "base": [E / "EXP-0005/base"],
    "cf": [E / "EXP-0005/cf_s42", E / "EXP-0006/cf_s43", E / "EXP-0006/cf_s44"],
    "random": [E / "EXP-0005/random_s42", E / "EXP-0006/random_s43", E / "EXP-0006/random_s44"],
}
ORIG_DIRS = {
    "base": [E / "EXP-0002"],
    "cf": [E / "EXP-0003", E / "EXP-0006/cf_s43", E / "EXP-0006/cf_s44"],
    "random": [E / "EXP-0004", E / "EXP-0006/random_s43", E / "EXP-0006/random_s44"],
}
CONDITIONS = ["clean_512", "scan_512", "clean_256", "scan_256"]


def _correct(path: Path, key: str) -> dict[tuple[str, str], tuple[str, str, float]]:
    rows = json.loads(path.read_text("utf-8"))["pairs"]
    return {
        (p["record_id"], p["negative"]): (
            p["group"],
            p.get(key) or p["negative_type"],
            float(p["pos_score"] > p["neg_score"]),
        )
        for p in rows
    }


def arm_means(files: list[Path], key: str) -> tuple[dict, list[dict]]:
    per_seed = [_correct(f, key) for f in files]
    common = set.intersection(*(set(d) for d in per_seed))
    mean = {k: (per_seed[0][k][0], per_seed[0][k][1], float(np.mean([d[k][2] for d in per_seed]))) for k in common}
    return mean, per_seed


def contrast(a: dict, b: dict, label: str | None, n_boot: int = 5000) -> dict:
    keys = [k for k in a if k in b and (label is None or a[k][1] == label)]
    by_g: dict[str, list[float]] = defaultdict(list)
    for k in keys:
        by_g[a[k][0]].append(b[k][2] - a[k][2])
    groups = list(by_g)
    diff = float(np.mean([v for g in groups for v in by_g[g]]))
    rng = random.Random(0)
    boots = [float(np.mean([v for _ in groups for v in by_g[rng.choice(groups)]])) for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"n_pairs": len(keys), "diff": round(diff, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def acc(d: dict, label: str | None) -> float:
    v = [x[2] for x in d.values() if label is None or x[1] == label]
    return round(float(np.mean(v)), 4)


def seed_range(sa: list[dict], sb: list[dict], label: str | None) -> list[float]:
    """min/max over seeds of (acc_b − acc_a); a single-seed arm (base) is reused for every seed."""
    diffs = []
    for i in range(max(len(sa), len(sb))):
        a, b = sa[min(i, len(sa) - 1)], sb[min(i, len(sb) - 1)]
        diffs.append(acc(b, label) - acc(a, label))
    return [round(min(diffs), 4), round(max(diffs), 4)]


def table(dirs: dict, fname: str, key: str) -> dict:
    arms = {name: arm_means([d / fname for d in ds], key) for name, ds in dirs.items()}
    labels = [None] + sorted({v[1] for v in arms["base"][0].values()})
    out = {}
    for lab in labels:
        row: dict[str, Any] = {f"acc_{n}": acc(arms[n][0], lab) for n in arms}
        row["acc_per_seed_cf"] = [acc(d, lab) for d in arms["cf"][1]]
        row["acc_per_seed_random"] = [acc(d, lab) for d in arms["random"][1]]
        for name, (x, y) in {
            "cf_vs_base": ("base", "cf"),
            "random_vs_base": ("base", "random"),
            "cf_vs_random": ("random", "cf"),
        }.items():
            row[name] = contrast(arms[x][0], arms[y][0], lab) | {"seed_range": seed_range(arms[x][1], arms[y][1], lab)}
        out[lab or "all"] = row
    return out


def main() -> int:
    summary = {"original_test_512": table(ORIG_DIRS, "results_tokens512.json", "negative_type")}
    for c in CONDITIONS:
        cond, tok = c.split("_")
        summary[f"stress_{c}"] = table(STRESS_DIRS, f"stress_{cond}_results_tokens{tok}.json", "edit")
    (E / "STRESS_summary.json").write_text(json.dumps(summary, indent=1), "utf-8")
    for name, tab in summary.items():
        print(f"\n### {name}\n")
        print("| label | base | random (3 seeds) | cf (3 seeds) | cf − random (95% CI) | per-seed range |")
        print("|---|---|---|---|---|---|")
        for lab, r in tab.items():
            c = r["cf_vs_random"]
            print(
                f"| {lab} | {r['acc_base']:.3f} | {r['acc_random']:.3f} | {r['acc_cf']:.3f} | "
                f"{c['diff']:+.3f} ({c['ci95'][0]:+.3f} to {c['ci95'][1]:+.3f}) | "
                f"{c['seed_range'][0]:+.3f} to {c['seed_range'][1]:+.3f} |"
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
