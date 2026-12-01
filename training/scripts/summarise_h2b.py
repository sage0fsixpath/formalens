"""Pre-registered analysis for H2b (EXP-0007 edit-diverse counterfactuals, EXP-0008 mixed negatives).

Written and committed **before** any EXP-0007/0008 result existed. The criteria are in research/HYPOTHESES.md (H2b).

Arms (stress sets, 4 conditions: clean/scan × 512/256 tokens):
  base     pretrained                                  EXP-0005/base
  random   random negatives, seeds 42/43/44             EXP-0005/random_s42, EXP-0006/random_s43, ..._s44
  single   year-only counterfactuals, seeds 42/43/44    EXP-0005/cf_s42, EXP-0006/cf_s43, ..._s44
  diverse  two of three date edits per fold, seed 42    EXP-0007/<fold>
  mixed    as diverse, 50 % random negatives, seed 42   EXP-0008/<fold>

The held-out date edit of a fold is the date edit that fold never trained on. "Pooled held-out" = the union over the
three folds of each fold's held-out pairs, every pair scored by the model of its own fold. Arms with several seeds
are seed-averaged per pair. All CIs: 5,000 document-group bootstrap resamples.

  P1 (no negative transfer)  for each condition: diverse − random on pooled held-out pairs, 95% CI lower bound ≥ −0.03
  P2 (superiority)           all conditions pooled: diverse − random on pooled held-out pairs, CI lower bound > 0
  P3 (diversity helps)       day and month folds, all conditions pooled: diverse − single, CI lower bound > 0
Secondary (descriptive): the same for ``mixed``; trained-edit accuracy; overall stress accuracy versus random.

Output: experiments/H2B_summary.json and Markdown tables on stdout. Missing arms are skipped, so it can run mid-way.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from summarise_stress import CONDITIONS, E, acc, arm_means, contrast

FOLDS = {"holdout_day": "issue_date@day", "holdout_month": "issue_date@month", "holdout_year": "issue_date"}
MULTI = {
    "base": [E / "EXP-0005/base"],
    "random": [E / "EXP-0005/random_s42", E / "EXP-0006/random_s43", E / "EXP-0006/random_s44"],
    "single": [E / "EXP-0005/cf_s42", E / "EXP-0006/cf_s43", E / "EXP-0006/cf_s44"],
}
FOLD_ARMS = {"diverse": E / "EXP-0007", "mixed": E / "EXP-0008"}
NON_INFERIORITY = -0.03


def _fname(cond: str) -> str:
    c, t = cond.split("_")
    return f"stress_{c}_results_tokens{t}.json"


def _tag(d: dict, cond: str) -> dict:
    """Prefix pair keys with the condition so conditions can be pooled (groups stay the source documents)."""
    return {(cond, *k): v for k, v in d.items()}


def load_condition(cond: str) -> dict[str, dict]:
    """Per arm: pair key → (group, edit, mean correctness). Fold arms are restricted to each fold's held-out edit."""
    out: dict[str, dict] = {}
    for name, dirs in MULTI.items():
        files = [d / _fname(cond) for d in dirs]
        if all(f.exists() for f in files):
            out[name] = arm_means(files, "edit")[0]
    for name, root in FOLD_ARMS.items():
        merged: dict = {}
        for fold, held in FOLDS.items():
            f = root / fold / _fname(cond)
            if not f.exists():
                continue
            full = arm_means([f], "edit")[0]
            out[f"{name}:{fold}:all"] = full
            merged |= {k: v for k, v in full.items() if v[1] == held}
        if merged:
            out[f"{name}:heldout"] = merged
    return out


def _restrict(d: dict, keys: dict) -> dict:
    return {k: v for k, v in d.items() if k in keys}


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    per_cond = {c: load_condition(c) for c in CONDITIONS}
    summary: dict[str, Any] = {"conditions": {}, "pooled": {}, "criteria": {}}
    for cond, arms in per_cond.items():
        row: dict[str, Any] = {}
        for fa in FOLD_ARMS:
            held = arms.get(f"{fa}:heldout")
            if not held:
                continue
            entry: dict[str, Any] = {"n_pairs": len(held), "acc": acc(held, None)}
            for ref in ("random", "single", "base"):
                if ref in arms:
                    r = _restrict(arms[ref], held)
                    entry[f"acc_{ref}"] = acc(r, None)
                    entry[f"vs_{ref}"] = contrast(r, held, None)
            for fold, edit in FOLDS.items():
                full = arms.get(f"{fa}:{fold}:all")
                if full is None:
                    continue
                e_rows = {k: v for k, v in full.items() if v[1] == edit}
                trained = {k: v for k, v in full.items() if v[1] in FOLDS.values() and v[1] != edit}
                entry[fold] = {
                    "heldout_edit": edit,
                    "acc_heldout": acc(e_rows, None),
                    "acc_heldout_random": acc(_restrict(arms["random"], e_rows), None) if "random" in arms else None,
                    "acc_heldout_single": acc(_restrict(arms["single"], e_rows), None) if "single" in arms else None,
                    "acc_trained_date_edits": acc(trained, None) if trained else None,
                    "acc_all": acc(full, None),
                    "acc_all_random": acc(_restrict(arms["random"], full), None) if "random" in arms else None,
                }
            row[fa] = entry
        summary["conditions"][cond] = row

    for fa in FOLD_ARMS:
        pooled_arm: dict = {}
        pooled_ref: dict[str, dict] = {"random": {}, "single": {}}
        dm_arm: dict = {}
        dm_single: dict = {}
        for cond, arms in per_cond.items():
            held = arms.get(f"{fa}:heldout")
            if not held or "random" not in arms or "single" not in arms:
                continue
            pooled_arm |= _tag(held, cond)
            for ref in pooled_ref:
                pooled_ref[ref] |= _tag(_restrict(arms[ref], held), cond)
            dm = {k: v for k, v in held.items() if v[1] in ("issue_date@day", "issue_date@month")}
            dm_arm |= _tag(dm, cond)
            dm_single |= _tag(_restrict(arms["single"], dm), cond)
        if not pooled_arm:
            continue
        summary["pooled"][fa] = {
            "n_pairs": len(pooled_arm),
            "vs_random_all_conditions": contrast(pooled_ref["random"], pooled_arm, None),
            "vs_single_all_conditions": contrast(pooled_ref["single"], pooled_arm, None),
            "day_month_vs_single": contrast(dm_single, dm_arm, None) if dm_arm else None,
        }
        complete = len(pooled_arm) == 4 * 3 * 100
        p1 = {
            cond: summary["conditions"][cond][fa]["vs_random"]["ci95"][0] >= NON_INFERIORITY
            for cond in CONDITIONS
            if fa in summary["conditions"][cond] and "vs_random" in summary["conditions"][cond][fa]
        }
        pooled = summary["pooled"][fa]
        summary["criteria"][fa] = {
            "complete": complete,
            "P1_no_negative_transfer_each_condition": p1,
            "P1": all(p1.values()) if p1 else None,
            "P2_superiority_vs_random": pooled["vs_random_all_conditions"]["ci95"][0] > 0,
            "P3_diversity_beats_single_on_day_month": (
                pooled["day_month_vs_single"]["ci95"][0] > 0 if pooled["day_month_vs_single"] else None
            ),
        }

    (E / "H2B_summary.json").write_text(json.dumps(summary, indent=1), "utf-8")
    for fa, crit in summary["criteria"].items():
        print(f"\n## {fa}  (complete: {crit['complete']})\n")
        print("| condition | held-out acc | random | single | base | arm − random (95% CI) |")
        print("|---|---|---|---|---|---|")
        for cond in CONDITIONS:
            e = summary["conditions"][cond].get(fa)
            if not e or "vs_random" not in e:
                continue
            v = e["vs_random"]
            print(
                f"| {cond} | {e['acc']:.3f} | {e.get('acc_random', float('nan')):.3f} | "
                f"{e.get('acc_single', float('nan')):.3f} | {e.get('acc_base', float('nan')):.3f} | "
                f"{v['diff']:+.3f} ({v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f}) |"
            )
        print("\npooled:", json.dumps(summary["pooled"][fa]))
        print("criteria:", json.dumps({k: v for k, v in crit.items() if k != "complete"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
