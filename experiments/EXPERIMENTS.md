# Experiment registry

Every number here is read from the artifact files in `experiments/<id>/`. Synthetic results do not show real-world generalisation.

## EXP-0001 — pretrained ColQwen2 counterfactual sensitivity (pilot)

| Field | Value |
|---|---|
| Date | 2026-11-28 |
| Code | started from commit `35d7242` **with uncommitted generator/eval code**, which was committed unchanged in `3c45e30` |
| Dataset | FormaLens-HardNegatives 0.1.0-pilot, seed 1234, 40 source invoices (20 per template), 280 pages, 240 queries, all splits; manifest SHA-256 in `config.json` |
| Model | `vidore/colqwen2-v1.0`, bf16, no fine-tuning |
| Hardware | RTX 3050 6 GB, Windows 11, torch 2.11.0+cu128 |
| Metric | pairwise accuracy 1[S(q,p⁺) > S(q,p⁻)] over verified negatives; 95% document-group bootstrap CI (2,000 resamples) |
| Status | completed |

| Negative type (decisive change) | pairs | acc. (default tokens) | 95% CI | mean margin | acc. (256 tokens) | 95% CI | mean margin |
|---|---|---|---|---|---|---|---|
| all | 360 | **0.989** | 0.978–0.997 | — | **0.961** | 0.942–0.978 | — |
| entity (vendor name) | 120 | 1.000 | 1.000–1.000 | 4.37 | 1.000 | 1.000–1.000 | 4.73 |
| invoice ID | 40 | 1.000 | 1.000–1.000 | 1.56 | 0.975 | 0.925–1.000 | 1.38 |
| form value (payment terms) | 40 | 1.000 | 1.000–1.000 | 1.18 | 0.925 | 0.825–1.000 | 0.91 |
| numeric value (total) | 40 | 0.950 | 0.875–1.000 | 0.95 | 0.950 | 0.875–1.000 | 1.17 |
| unit (currency) | 80 | 0.988 | 0.963–1.000 | 0.84 | 0.975 | 0.938–1.000 | 0.69 |
| reporting period (issue year) | 40 | 0.975 | 0.925–1.000 | 0.75 | **0.850** | 0.725–0.950 | 0.40 |

Runtime: 396 s (default) and 179 s (256 tokens) for 280 pages + 240 queries; peak VRAM 4.60 and 4.32 GB.

**Observations (descriptive only).**
1. Accuracy is near ceiling at the default resolution, so this pilot has little power to separate attribute types.
2. Margins are largest for the entity (large-font company name) and smallest for small-text fields (date, currency), which fits H1.
3. Cutting the budget to 256 visual tokens lowers overall accuracy, and the CIs do not overlap. The reporting-period drop is largest.
   The CIs are unpaired, so the paired test is still to do (per-pair scores are now saved; see EXP-0002).

**Limitations.** n = 40 pairs per type for most types; one document type; synthetic pages from 2 templates; test and train
splits pooled (no training was involved); the default visual-token count was not recorded.

## EXP-0002 — pretrained ColQwen2 on the held-out template family (H2 baseline)

| Field | Value |
|---|---|
| Date | 2026-11-28 |
| Code | commit `6f07451` (recorded in `config.json`) |
| Dataset | FormaLens-HardNegatives 0.1.0-pilot, seed 2026, 400 source invoices; **test split only** = template family `invoice_b`, never used in training: 200 invoices, 1,400 pages, 1,200 queries |
| Model | `vidore/colqwen2-v1.0`, bf16, no fine-tuning, `max_num_visual_tokens=512` (mean 505 tokens per page) |
| Status | completed; 1,109 s, peak VRAM 4.46 GB |

| Negative type | pairs | pairwise accuracy | 95% CI | mean margin |
|---|---|---|---|---|
| all | 1,800 | **0.982** | 0.976–0.988 | — |
| entity (vendor name) | 600 | 1.000 | 1.000–1.000 | 4.39 |
| form value (payment terms) | 200 | 1.000 | 1.000–1.000 | 1.25 |
| unit (currency) | 400 | 0.998 | 0.993–1.000 | 0.83 |
| numeric value (total) | 200 | 0.990 | 0.975–1.000 | 1.09 |
| invoice ID | 200 | 0.970 | 0.940–0.990 | 1.32 |
| reporting period (issue year ±1) | 200 | **0.885** | 0.840–0.925 | 0.72 |

**Observation.** With 200 independent invoices, the reporting-period failure seen in the pilot holds up: about 1 in 9
period-shifted pages outranks the correct page. Every other attribute is ≥ 0.97. The date is drawn in
the same font, size and colour as the invoice ID (0.97) and is close in size to the total (0.99), so text size alone does
not explain it. One untested explanation: a ±1-year change alters a single digit inside a date string. Diagnosing this
needs a controlled follow-up (for example, changing the day vs. the year, and the digit position).

## EXP-0003 — ColQwen2 + QLoRA on counterfactual negatives (H2, arm 1)

| Field | Value |
|---|---|
| Date | 2026-11-28 |
| Code | commit `efe1a47` (training and eval; recorded in `config.json`) |
| Training | `training/scripts/train_colqwen_qlora.py --negatives counterfactual`: TRAIN split only (template family `invoice_a`, 948 queries); 4-bit NF4 base `vidore/colqwen2-base` + trainable LoRA initialised from `vidore/colqwen2-v1.0`; 100 optimiser steps × (micro-batch 1 × grad-accum 8) = 800 queries seen; lr 5e-5, temperature 0.02, margin 0.05, λ_h 1.0, 512 visual tokens; 7,658 s; false negatives (also-relevant and conflicting pages) masked |
| Evaluation | same protocol as EXP-0002: test split (`invoice_b`, 200 invoices, 1,800 pairs), bf16 base + adapter, 512 tokens (mean 505) |
| Leakage check | train ∩ test: 0 images and 0 document groups; template IDs differ. 239 query **strings** occur in both splits (templated queries over a small fictitious value pool), so queries are not lexically novel |
| Status | completed; eval peak VRAM 4.46 GB |

| Negative type | baseline acc. (EXP-0002) | fine-tuned acc. | paired diff | 95% CI (group bootstrap) | p (bootstrap) | mean margin base → tuned |
|---|---|---|---|---|---|---|
| all | 0.982 | **1.000** | +0.018 | +0.012 to +0.024 | < 0.001 | — |
| reporting period | 0.885 | **1.000** | +0.115 | +0.070 to +0.160 | < 0.001 | 0.72 → 5.38 |
| invoice ID | 0.970 | 1.000 | +0.030 | +0.010 to +0.055 | 0.004 | 1.32 → 4.87 |
| numeric (total) | 0.990 | 1.000 | +0.010 | 0.000 to +0.025 | 0.26 | 1.09 → 4.89 |
| unit (currency) | 0.998 | 1.000 | +0.003 | 0.000 to +0.008 | 0.75 | 0.83 → 3.72 |
| entity, form value | 1.000 | 1.000 | 0 | — | — | 4.39 → 5.19, 1.25 → 4.09 |

(p = 0.0 from 5,000 resamples is reported as < 0.001.)

**Observations.**
1. After 800 training queries from one template family, the adapter separates every counterfactual pair on the
   unseen template family, including the reporting-period pairs where the base model failed 23 of 200 times.
2. The benchmark is now **saturated**: a ceiling of 1.000 cannot rank further methods. Harder test conditions are
   needed (other document types, real scans, lower token budgets, multi-page haystacks, distractor pools larger than one pair).
3. Training loss reached ~0.001–0.003 and the hard-negative term was 0 on most late steps (micro-batch 1 gives one
   positive and one counterfactual per step), so the later steps contributed little gradient.

**This alone does not support H2.** The held-out family shares the generator, fonts, field set and query templates
with training, so the gain may come from adapting to synthetic invoices in general rather than from counterfactual
negatives. The random-negative control (EXP-0004, same budget) is the comparison that decides H2. Other caveats:
the adapter was trained against a 4-bit base and evaluated on a bf16 base; one seed; one document type; synthetic only.

## EXP-0004 — ColQwen2 + QLoRA on random negatives (H2, control arm)

| Field | Value |
|---|---|
| Date | 2026-11-28 |
| Code | commit `efe1a47` for training (same as EXP-0003); eval at `d9eabd4` (registry change only, no code change) |
| Training | identical to EXP-0003 except `--negatives random`: each query's negative is the original (unedited) page of a different TRAIN-split invoice, so it differs in many fields at once; 100 steps × 8 queries; 7,645 s; final loss 0.0007; l_hn non-zero on 13 of 100 steps |
| Evaluation | identical to EXP-0002 / EXP-0003 (test split `invoice_b`, 1,800 pairs, 512 tokens) |
| Status | completed |

| Negative type | base (EXP-0002) | random negatives (EXP-0004) | counterfactual negatives (EXP-0003) | mean margin base / random / cf |
|---|---|---|---|---|
| all | 0.982 | 0.986 (0.981–0.991) | **1.000** | — |
| reporting period | 0.885 | **0.870** (0.825–0.915) | **1.000** | 0.72 / **0.37** / 5.38 |
| invoice ID | 0.970 | 1.000 | 1.000 | 1.32 / 5.09 / 4.87 |
| numeric (total) | 0.990 | 1.000 | 1.000 | 1.09 / 4.51 / 4.89 |
| unit (currency) | 0.998 | 1.000 | 1.000 | 0.83 / 1.89 / 3.72 |
| form value (payment terms) | 1.000 | 1.000 | 1.000 | 1.25 / 2.03 / 4.09 |
| entity (vendor) | 1.000 | 1.000 | 1.000 | 4.39 / 4.59 / 5.19 |

## H2 analysis (EXP-0002 vs EXP-0003 vs EXP-0004)

Paired comparisons on the same 1,800 test pairs, 200 document groups, 5,000 group-bootstrap resamples
(`experiments/H2_comparison.json`):

| Comparison | all: diff (95% CI), p | reporting period: diff (95% CI), p |
|---|---|---|
| random − base | +0.003 (−0.004 to +0.011), p = 0.42 | −0.015 (−0.075 to +0.045), p = 0.67 |
| counterfactual − base | +0.018 (+0.012 to +0.024), p < 0.001 | +0.115 (+0.070 to +0.160), p < 0.001 |
| **counterfactual − random** | **+0.014 (+0.009 to +0.019), p < 0.001** | **+0.130 (+0.085 to +0.175), p < 0.001** |

**What the data show.**
1. Fine-tuning on synthetic invoices with *random* negatives already fixes the invoice-ID errors (0.97 → 1.00)
   and widens margins for ID, total and currency. Those gains are generic adaptation, not an effect of counterfactual negatives.
2. Random negatives do **not** fix the reporting-period failure: accuracy stays at 0.870 and the mean margin halves
   (0.72 → 0.37). Counterfactual negatives fix it (1.000, margin 5.38). The whole counterfactual-vs-random
   difference comes from this one attribute; every other type is at 1.000 in both arms.
3. So, on this synthetic benchmark, the counterfactual-negative effect is specific to the attribute the generic
   model could not separate, and it holds on an unseen template family.

**Status of H2: partially supported (synthetic, single seed).** Comparison (b), random negatives, is done.
Comparison (a), the pretrained model, is done. Still missing before H2 can be called supported:
- (c) naturally mined hard negatives as a third arm;
- the pre-registered no-regression check on real documents (ViDoRe V3 enterprise subsets, δ = 1 nDCG@5 point);
- more seeds (training seed and data seed);
- a non-saturated test set: the counterfactual arm is at ceiling, so its size of effect is a lower bound and cannot rank variants;
- the same comparison on other document types and on real or scanned pages.

**Threats to validity.** One synthetic generator: fonts, field layout and query templates are shared between training
and test families, and 239 query strings occur in both splits. One seed per arm. The adapter was trained on a 4-bit
base and evaluated on a bf16 base. Loss saturated early in both arms with micro-batch 1. The number of comparisons
(7 types × 3 contrasts) is not corrected for; the two headline contrasts (all, reporting period) were the ones named in
advance after EXP-0002.

## EXP-0005 / EXP-0006 — stress test and seed replication (IN PROGRESS, started 2026-11-28 19:11)

Code `6ac3873`, `training/scripts/run_stress_pipeline.py`. No results yet.
- EXP-0005: pretrained, counterfactual (seed 42) and random (seed 42) models on the stress sets
  (`stress_0.2.0-stress_s3030_n100_{clean,scan}`, 100 new `invoice_b` invoices, original + finer edits), at 512 and 256 tokens.
- EXP-0006: both arms retrained with training seeds 43 and 44; evaluated on the original test split and the stress sets.
- Comparisons are written to `experiments/STRESS_comparison.json` after each stage.
- Resume after an interruption by re-running the same command: finished stages are skipped and training resumes from checkpoints.
