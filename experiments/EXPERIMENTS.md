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

## EXP-0005 / EXP-0006 — stress test and seed replication

| Field | Value |
|---|---|
| Dates | 2026-11-28 19:11 to 2026-11-29 10:58 |
| Code | commit `6ac3873` (`training/scripts/run_stress_pipeline.py`); summary by `training/scripts/summarise_stress.py` |
| Stress sets | `stress_0.2.0-stress_s3030_n100_{clean,scan}`: 100 **new** invoices (data seed 3030) from the held-out family `invoice_b`, never used in training. Per invoice: the original six edits plus five finer edits **never used in training**: date day ±1, date month ±1 (same year), last invoice-ID digit, total change < 1.00, one vendor word. 1,200 pages, 600 queries, 1,600 verified pairs per condition. `scan` = the same pages with skew, paper tint, lower contrast, ~80 dpi resampling, blur, noise and JPEG q30–45 (values stay legible to a person) |
| Conditions | {clean, scan} × {512, 256} visual tokens. All adapters were trained at 512 tokens on clean pages |
| Models | pretrained; counterfactual-negative QLoRA, training seeds 42 (= EXP-0003), 43, 44; random-negative QLoRA, seeds 42 (= EXP-0004), 43, 44. Same data (seed 2026 train split) and hyper-parameters as EXP-0003 |
| Statistics | per pair, correctness averaged over the 3 seeds of an arm; paired difference bootstrapped over document groups (5,000 resamples). The per-seed range is the min–max of single-seed differences. Full numbers: `experiments/STRESS_summary.json`; single-seed contrasts: `experiments/STRESS_comparison.json` |
| Status | completed |

### Original test split (EXP-0002 protocol), 3 training seeds per arm

| Negative type | pretrained | random (seeds 42/43/44) | counterfactual (42/43/44) | cf − random (95% CI) | per-seed range |
|---|---|---|---|---|---|
| all | 0.982 | 0.991 (0.986 / 0.993 / 0.994) | 1.000 (1.000 / 1.000 / 1.000) | +0.009 (+0.006 to +0.012) | +0.006 to +0.014 |
| reporting period (year ±1) | 0.885 | 0.920 (0.870 / 0.940 / 0.950) | 1.000 (all seeds) | +0.080 (+0.052 to +0.110) | +0.050 to +0.130 |
| every other type | 0.97–1.00 | 1.000 | 1.000 | 0 | 0 |

The EXP-0003 result replicates across training seeds. The random-arm seed 42 (EXP-0004) was the weakest of three on
reporting period, so the single-seed gap (+0.130) overstated the seed-averaged one (+0.080).

### Stress sets: accuracy of the seed-averaged arms

| Edit (trained on?) | clean 512: base / rnd / cf | scan 512: base / rnd / cf | clean 256: base / rnd / cf | scan 256: base / rnd / cf |
|---|---|---|---|---|
| all | 0.925 / 0.984 / 0.985 | 0.913 / 0.971 / 0.962 | 0.917 / 0.968 / 0.946 | 0.890 / 0.936 / 0.926 |
| date, year ±1 (yes) | 0.860 / 0.873 / **1.000** | 0.650 / 0.760 / **1.000** | 0.760 / 0.803 / **0.957** | 0.700 / 0.680 / **0.953** |
| date, day ±1 (no) | 0.790 / **0.997** / 0.957 | 0.820 / **0.997** / 0.770 | 0.720 / **0.997** / 0.730 | 0.840 / **0.977** / 0.677 |
| date, month ±1 (no) | 0.880 / **0.997** / 0.963 | 0.880 / **0.993** / 0.813 | 0.900 / **0.970** / 0.710 | 0.850 / **0.890** / 0.667 |
| invoice ID, last digit (no) | 0.620 / 0.890 / 0.847 | 0.670 / 0.867 / 0.853 | 0.610 / 0.780 / 0.780 | 0.620 / 0.703 / 0.693 |
| total, change < 1.00 (no) | 0.720 / 0.987 / 0.993 | 0.740 / 0.943 / 0.963 | 0.830 / 0.967 / 0.987 | 0.680 / 0.907 / 0.873 |
| other original edits: invoice ID, total, currency, terms, vendor (yes) | 0.95–1.00 / 1.00 / 1.00 | 0.95–1.00 / 1.00 / 0.99–1.00 | 0.97–1.00 / 0.99–1.00 / 0.98–1.00 | 0.88–1.00 / 0.97–1.00 / 0.99–1.00 |
| vendor, one word (no) | 1.000 / 1.000 / 1.000 | 1.000 / 0.996 / 1.000 | 1.000 / 0.999 / 1.000 | 0.990 / 0.976 / 0.993 |

### Key paired contrasts (seed-averaged; 95% CI)

| Contrast | clean 512 | scan 512 | clean 256 | scan 256 |
|---|---|---|---|---|
| cf − random, year ±1 | +0.127 (+0.083, +0.173) | +0.240 (+0.170, +0.313) | +0.153 (+0.090, +0.217) | +0.273 (+0.193, +0.357) |
| cf − random, day ±1 | −0.040 (−0.070, −0.017) | −0.227 (−0.290, −0.163) | −0.267 (−0.343, −0.197) | −0.300 (−0.377, −0.223) |
| cf − random, month ±1 | −0.033 (−0.063, −0.007) | −0.180 (−0.250, −0.113) | −0.260 (−0.347, −0.177) | −0.223 (−0.300, −0.150) |
| cf − pretrained, day ±1 | +0.167 (+0.093, +0.250) | −0.050 (−0.150, +0.053) | +0.010 (−0.097, +0.123) | **−0.163 (−0.240, −0.083)** |
| cf − pretrained, month ±1 | +0.083 (+0.017, +0.157) | −0.067 (−0.163, +0.037) | **−0.190 (−0.280, −0.100)** | **−0.183 (−0.267, −0.100)** |
| cf − random, all | +0.001 (−0.004, +0.005) | −0.009 (−0.018, −0.000) | −0.022 (−0.031, −0.013) | −0.010 (−0.020, +0.001) |

**Findings.**
1. **The counterfactual effect is edit-specific.** Training with year-shifted negatives makes year shifts almost
   perfectly separable in every condition and seed, including scanned pages and 256 tokens, where the random arm
   stays at 0.68–0.87.
2. **It transfers negatively to other edits of the same field.** For day and month changes, which were never used
   as negatives, the counterfactual arm is below the random arm in all four conditions. Under scan or 256 tokens,
   it is even below the *pretrained* model (for example month ±1 at clean 256: 0.710 vs 0.900; day ±1 at scan 256:
   0.677 vs 0.840). Random-negative fine-tuning instead makes day and month changes almost perfectly separable.
   A plausible (untested) explanation: the only date negatives in training differ in the year digits, so the
   adapter learns to weight the year more and the rest of the date string less.
3. **Most other gains come from generic fine-tuning.** Small total changes, ID-digit changes and currency improve
   by similar amounts in both arms (for example total < 1.00 at clean 512: +0.27 for both). On these, cf − random
   is within ±0.04 and mostly not significant.
4. **Overall, counterfactual negatives do not beat random negatives on the stress sets.** The difference is about
   zero at clean 512 and negative at 256 tokens (−0.022) and on scanned pages at 512 (−0.009).
5. **Scan degradation and fewer tokens hurt every model**, but the fine-tuned models stay above the pretrained one
   overall (+0.03 to +0.06).

**Consequence for H2.** On the edit seen in training, counterfactual negatives help robustly, across 3 seeds, an
unseen template, scanned pages and fewer tokens. As a way to make a retriever sensitive to *the attribute* (the
date), single-edit counterfactuals fail: they help the trained edit and harm untrained edits of the same field,
while random negatives do not cause this harm. H2 is therefore **not supported as stated** (an attribute-level
claim) and is replaced by a narrower, supported finding plus a negative result. The obvious next test is
counterfactuals with **edit diversity** (several edit kinds per attribute, possibly mixed with random negatives),
evaluated on edit kinds held out from training.

**Threats to validity.** One synthetic generator and one document type. The finer edit kinds were designed after
EXP-0003 (but before any stress result was seen). 11 edit labels × 4 conditions × 3 contrasts are not
multiplicity-corrected; the day/month harm is consistent in direction across all four conditions, and in all
per-seed differences except one (day ±1 at clean 512, seed range −0.07 to +0.01). Training ran at 512 tokens on
clean pages only. Adapters were trained on a 4-bit base and evaluated on a bf16 base. No real documents were used.

## EXP-0007 — H2b: edit-diverse counterfactuals on held-out date edits

Pre-registered in `research/HYPOTHESES.md` (H2b) and `training/scripts/summarise_h2b.py`, both committed before any
result (e8572ce). Pipeline: `training/scripts/run_h2b_pipeline.py`. Training data: `hardnegatives_0.2.0-fine_s2026_n400`
(the EXP-0003 invoices, splits and queries plus finer-edit pages). Three folds (`training/negatives.py`): each trains
with two of the three date edits (year, month, day ±1) as counterfactual negatives and holds out the third; other
attributes use their default edit only. EXP-0003 hyper-parameters, training seed 42, one model per fold. Evaluation:
the four EXP-0005 stress conditions. Endpoint: each fold's held-out date edit, scored by that fold's model and pooled
over folds (300 pairs per condition, 1,200 pooled). References: random negatives and year-only counterfactuals
(EXP-0005/0006), seed-averaged over 3 seeds. CIs: 5,000 document-group bootstrap resamples.
Results: `experiments/EXP-0007/<fold>/`, `experiments/H2B_summary.json`.

**Held-out date edit, pooled over folds**

| condition | diverse | random | year-only | pretrained | diverse − random (95% CI) |
|---|---|---|---|---|---|
| clean 512 | 0.943 | 0.956 | 0.973 | 0.843 | −0.012 (−0.038 to +0.011) |
| scan 512 | 0.787 | 0.917 | 0.861 | 0.783 | −0.130 (−0.178 to −0.084) |
| clean 256 | 0.780 | 0.923 | 0.799 | 0.793 | −0.143 (−0.189 to −0.100) |
| scan 256 | 0.627 | 0.849 | 0.766 | 0.797 | −0.222 (−0.270 to −0.174) |

Pooled over conditions: diverse − random −0.127 (−0.151 to −0.103); diverse − year-only −0.066 (−0.090 to −0.040),
but this includes the year fold, where year-only trained on the held-out edit. Day and month folds only:
diverse − year-only +0.002 (−0.029 to +0.034).

**Pre-registered criteria: none met.**
- P1 (no negative transfer, CI lower bound ≥ −0.03 in every condition): **fails in all four conditions**.
- P2 (superiority over random, pooled): **fails**; the effect is significantly negative.
- P3 (diversity beats year-only on day/month): **fails**; no difference.

H2b is **not supported** for the counterfactual-only arm.

**Per fold, held-out edit accuracy** (clean 512 / scan 512 / clean 256 / scan 256)

| fold (held-out edit) | diverse | random | year-only | trained date edits (diverse) |
|---|---|---|---|---|
| day ±1 | 0.92 / 0.71 / 0.76 / 0.55 | 0.997 / 0.997 / 0.997 / 0.977 | 0.957 / 0.77 / 0.73 / 0.677 | 1.0 / 0.995 / 0.95 / 0.905 |
| month ±1 | 0.98 / 0.87 / 0.80 / 0.71 | 0.997 / 0.993 / 0.97 / 0.89 | 0.963 / 0.813 / 0.71 / 0.667 | 1.0 / 1.0 / 0.935 / 0.92 |
| year ±1 | 0.93 / 0.78 / 0.78 / 0.62 | 0.873 / 0.76 / 0.803 / 0.68 | 1.0 / 1.0 / 0.957 / 0.953 | 1.0 / 1.0 / 1.0 / 0.955 |

Observations (descriptive):
- Training on day *and* month did not transfer to year: the year fold is no better than random negatives
  (+0.06, +0.02, −0.02, −0.06) and far below models that trained on year.
- Adding a second date edit did not protect the third: day and month held-out accuracy is on average the same as with year-only training
  (day lower, month higher), i.e. the EXP-0005/0006 negative transfer remains.
- Trained edits stay near ceiling at clean 512 and degrade under scan and 256 tokens, but less than held-out edits.
- Overall stress accuracy (all edits) is within ±0.02 of random negatives in every fold and condition.

Interpretation: on this data, counterfactual negatives teach the specific visual change they contain. Edit
diversity among dates did not produce a general "date changed" sensitivity. Random negatives remain the best
reference for untrained date edits.

**Threats to validity.** One training seed per fold (reference arms have three). Synthetic invoices, one document
type, one held-out template family. The `holdout_month` run was interrupted twice and resumed from its step-30
checkpoint; adapter, optimiser, scheduler, Python and torch CPU RNG state and data cursor are restored, CUDA RNG is not.
`experiments/H2B_pipeline.log` (local only, git-ignored) got UTF-16 text after the restarts (Windows PowerShell 5.1
append); it was converted back to UTF-8 on 2026-12-03. Per-run logs and result files were never affected.

## EXP-0008 — H2b: mixed negatives (random with probability 0.5)

As EXP-0007 (same folds, seed 42, hyper-parameters, evaluation and pre-registered analysis), but each training
negative is a random page with probability 0.5, otherwise a counterfactual from the fold's allowed edits. No run was
interrupted. Results: `experiments/EXP-0008/<fold>/`, `experiments/H2B_summary.json`.

**Held-out date edit, pooled over folds**

| condition | mixed | random | year-only | pretrained | mixed − random (95% CI) |
|---|---|---|---|---|---|
| clean 512 | 0.883 | 0.956 | 0.973 | 0.843 | −0.072 (−0.100 to −0.044) |
| scan 512 | 0.830 | 0.917 | 0.861 | 0.783 | −0.087 (−0.134 to −0.040) |
| clean 256 | 0.817 | 0.923 | 0.799 | 0.793 | −0.107 (−0.151 to −0.069) |
| scan 256 | 0.660 | 0.849 | 0.766 | 0.797 | −0.189 (−0.238 to −0.140) |

Pooled over conditions: mixed − random −0.114 (−0.138 to −0.091). Day and month folds only: mixed − year-only
+0.063 (+0.031 to +0.096).

**Pre-registered criteria:** P1 **fails** in all four conditions; P2 **fails** (significantly negative); P3 **holds**.
H2b is **not supported** for the mixed arm either. Per the pre-registration, P3 alone means diversity plus random
negatives reduces the harm of single-edit training on day/month edits without reaching random negatives.

**Per fold, held-out edit accuracy** (clean 512 / scan 512 / clean 256 / scan 256)

| fold (held-out edit) | mixed | random | trained date edits (mixed) |
|---|---|---|---|
| day ±1 | 0.99 / 0.90 / 0.89 / 0.66 | 0.997 / 0.997 / 0.997 / 0.977 | 1.0 / 1.0 / 0.96 / 0.90 |
| month ±1 | 0.99 / 0.90 / 0.79 / 0.67 | 0.997 / 0.993 / 0.97 / 0.89 | 1.0 / 1.0 / 0.94 / 0.88 |
| year ±1 | 0.67 / 0.69 / 0.77 / 0.65 | 0.873 / 0.76 / 0.803 / 0.68 | 0.99 / 0.97 / 0.99 / 0.965 |

Observations (descriptive):
- Mixing in random negatives raised day and month held-out accuracy over EXP-0007 in 6 of 8 fold × condition
  cells (all four day cells; month fell at 256 tokens), but it stays below random negatives under scan or 256 tokens.
- The year fold got *worse* than in EXP-0007 (0.93→0.67 at clean 512) and is below random negatives in every
  condition. Half the negatives being random did not recover the random arm's year accuracy.
- Overall stress accuracy (all edits) is within −0.02 to +0.004 of random negatives.

**H2b conclusion (EXP-0007 + EXP-0008).** Neither counterfactual-only nor mixed edit-diverse training generalises to
a held-out date edit better than random negatives; both are worse, most clearly on scanned or 256-token pages.
On this synthetic data, counterfactual negatives improve the edits they contain and do not produce a general
sensitivity to date changes. The supported claim stays the narrow one from EXP-0005/0006.

**Threats to validity.** As EXP-0007: one seed per fold, synthetic data, one document type. The large year-fold
drop between EXP-0007 and EXP-0008 rests on one seed each and is not explained; treat it as unreplicated.

## EXP-0009 — real-document side condition: ViDoRe V3 finance_en and hr

Pre-registered 2026-12-03 before any ViDoRe result (research/HYPOTHESES.md, real-document side condition). Full
subset corpora (finance_en 2,942 pages, 309 English queries; hr 1,110 pages, 318 English queries), 512 visual tokens,
exact MaxSim, nDCG with linear gain. Arms: pretrained; counterfactual adapters (EXP-0003/0006, seeds 42/43/44);
random-negative adapters (EXP-0004/0006, seeds 42/43/44), seed-averaged per query. Paired query bootstrap, 5,000
resamples. Results: `experiments/EXP-0009/<arm>/vidore_<subset>_tokens*.json`, `experiments/VIDORE_summary.json`.
No run was interrupted.

| subset | metric | pretrained | counterfactual | random |
|---|---|---|---|---|
| finance_en | nDCG@5 | 0.462 | 0.469 | 0.460 |
| finance_en | nDCG@10 | 0.493 | 0.495 | 0.490 |
| finance_en | recall@5 | 0.452 | 0.457 | 0.453 |
| hr | nDCG@5 | 0.476 | 0.464 | 0.472 |
| hr | nDCG@10 | 0.505 | 0.502 | 0.504 |
| hr | recall@5 | 0.425 | 0.407 | 0.422 |

Per-seed nDCG@5 spread is ≤ 0.013 in every arm (finance_en cf 0.466–0.472, random 0.453–0.466; hr cf 0.463–0.465,
random 0.469–0.475).

**Pre-registered test (arm − pretrained nDCG@5, "no harm" if the 95% CI lower bound ≥ −0.01)**

| subset | arm | difference | 95% CI | no harm shown? |
|---|---|---|---|---|
| finance_en | counterfactual | +0.007 | −0.007 to +0.021 | **yes** |
| finance_en | random | −0.002 | −0.014 to +0.010 | no (inconclusive) |
| hr | counterfactual | −0.012 | −0.024 to −0.001 | **no** (small, significant drop) |
| hr | random | −0.003 | −0.015 to +0.007 | no (inconclusive) |

Descriptive: counterfactual − random nDCG@5 is +0.009 (+0.001 to +0.018) on finance_en and −0.009 (−0.017 to
−0.001) on hr.

**Result.** The side condition is met only for the counterfactual arm on finance_en. On hr the counterfactual
adapters lower nDCG@5 by about 1.2 points (CI excludes zero); random-negative adapters are inconclusive on both
subsets (point estimates near zero, CIs reach below −0.01). Every difference between arms is about one nDCG point,
far smaller than the cost of the 512-token budget itself: the pretrained model at its default budget scores nDCG@5
0.498 (finance_en) and 0.532 (hr), +0.036 and +0.056 over 512 tokens.

**Sanity check.** Pretrained finance_en nDCG@10 at 512 tokens is 0.493. The ViDoRe V3 paper reports roughly 0.51 for
ColQwen2 on English finance queries at full resolution (figure taken from a summary of the paper, not verified
against its table; treat as approximate). Our pretrained run at the default budget gives finance_en nDCG@10 0.530, so the
evaluation reproduces the expected scale. UNVERIFIED: exact agreement with the leaderboard protocol.

**Threats to validity.** Two subsets out of the ViDoRe V3 enterprise set, English queries only; adapters trained at
512 tokens are not tested at full resolution; the no-harm margin (−0.01) was set by us; arm differences are close
to the margin, so the verdicts for random negatives are inconclusive rather than negative.

## EXP-0010 — H2 control (c): mined hard negatives

Pre-registered 2026-12-03 before any EXP-0010 result (research/HYPOTHESES.md, control (c)). Mined arm: for each
training query, the pretrained model's top-8 pages from other document groups (same pool of 158 pages as the
random arm; 948 queries), one sampled per step; seeds 42/43/44; otherwise the EXP-0003 recipe (100 steps, 4-bit
QLoRA, 512 tokens). Seed 44 was interrupted at step 14 by a reboot and resumed from its step-10 checkpoint. Results:
`experiments/EXP-0010/mined_s*/`, `experiments/MINED_summary.json`; mined negatives:
`mined_negatives_k8_tokens512.json` in the (git-ignored) dataset folder.

**Primary (original held-out-family test, seed-averaged, document-group bootstrap)**

| pairs | pretrained | counterfactual | random | mined | cf − mined (95% CI) | verdict |
|---|---|---|---|---|---|---|
| reporting period | 0.885 | 1.000 | 0.920 | 0.947 | +0.053 (+0.033 to +0.075) | **cf beats mined** |
| all | 0.982 | 1.000 | 0.991 | 0.994 | +0.007 (+0.004 to +0.009) | **cf beats mined** |

Secondary: mined − random on reporting period +0.027 (+0.003 to +0.052); all pairs +0.002 (−0.000 to +0.005).

**Stress sets (descriptive, seed-averaged accuracy)**

| condition | all: cf / random / mined | cf − mined, all | year ±1: cf / mined | day ±1: cf / mined |
|---|---|---|---|---|
| clean 512 | 0.985 / 0.984 / 0.986 | −0.001 (−0.005 to +0.003) | 1.000 / 0.917 | 0.957 / 0.997 |
| scan 512 | 0.962 / 0.971 / 0.975 | −0.013 (−0.022 to −0.004) | 1.000 / 0.803 | 0.770 / 0.997 |
| clean 256 | 0.946 / 0.968 / 0.962 | −0.016 (−0.025 to −0.008) | 0.957 / 0.783 | 0.730 / 0.963 |
| scan 256 | 0.926 / 0.936 / 0.937 | −0.011 (−0.020 to −0.000) | 0.953 / 0.683 | 0.677 / 0.970 |

Mined negatives behave like random negatives on the stress sets (mined − random on all pairs within ±0.006 in every
condition). They inherit none of the counterfactual arm's harm on day/month edits.

**Result.** Control (c) passes for the counterfactual arm on its pre-registered primary: on the original test,
counterfactual negatives beat model-mined hard negatives on reporting-period pairs (+0.053) and overall (+0.007).
So the EXP-0003 year-shift gain is not explained by negative hardness alone. The stress sets repeat the
EXP-0005/0006 pattern with mined instead of random negatives as reference: cf is far better on the trained edit
(year ±1, +0.08 to +0.27) and far worse on untrained day/month edits (−0.04 to −0.29), and overall it is worse
than mined negatives except at clean 512.

**Mining quality.** Raw MaxSim of the positive minus the hardest mined page averages +0.26, but for 37.8 % of
training queries the hardest mined page outranks the positive, so the mined negatives are hard by the model's own
score.
They are not counterfactuals: they differ from the positive in many fields at once.

**ViDoRe (secondary, EXP-0009 protocol).** The first launch's ViDoRe stage failed (HF cache path not set after the
reboot) and was rerun on 2026-12-04. Mined adapters, seed-averaged nDCG@5 at 512 tokens (per seed in
`MINED_summary.json`):

| subset | pretrained | mined | mined − pretrained (95% CI) | cf − mined (95% CI) |
|---|---|---|---|---|
| finance_en | 0.462 | 0.456 | −0.006 (−0.018 to +0.007) | +0.013 (+0.004 to +0.023) |
| hr | 0.476 | 0.475 | −0.001 (−0.012 to +0.010) | −0.012 (−0.020 to −0.003) |

By the EXP-0009 no-harm rule (lower bound ≥ −0.01) the mined arm is inconclusive on both subsets, like the random
arm. Counterfactual adapters again sit about one point above the other arms on finance and one point below on hr.

**Threats to validity.** Synthetic invoices, one document type for training; mining used the pretrained model once
(static, not refreshed during training); 3 seeds.

## EXP-0011 — transfer of invoice-trained adapters to income statements

Pre-registered 2026-12-03 before any statement result. Test data: `statements_0.3.0-statement_s2027_n200`, test split
(held-out template family `statement_b`, 100 statements, 500 queries). Models: pretrained; H2 counterfactual and
random-negative adapters (seeds 42/43/44), trained on invoices only. 512 tokens. Results:
`experiments/EXP-0011/<arm>/statements_results_tokens*.json`, `experiments/STATEMENT_summary.json`.

| edit (pairs) | pretrained | counterfactual | random | cf − random (95% CI) |
|---|---|---|---|---|
| period, fiscal year ±1 (200) | 0.875 | 0.998 | 0.997 | +0.002 (0.000 to +0.005) |
| company (300) | 1.000 | 1.000 | 1.000 | 0 |
| revenue (100) | 1.000 | 0.997 | 1.000 | −0.003 |
| net income (100) | 1.000 | 1.000 | 1.000 | 0 |
| unit, same numbers (300) | 1.000 | 0.996 | 0.998 | −0.002 |
| all (1,000) | 0.975 | 0.998 | 0.999 | −0.001 |

**Primary: does not transfer** in the pre-registered sense (CI lower bound 0.000, not > 0). Both invoice-trained arms
lift fiscal-year discrimination on statements from 0.875 to ≈ 0.998 (cf − pretrained +0.123, CI +0.075 to +0.175;
random − pretrained +0.122, CI +0.075 to +0.175). The ceiling leaves no room for a difference between arms, so this
is a *null* contrast, not evidence that counterfactual training is worse. What does transfer is the effect of
fine-tuning itself, with either kind of negative.

Descriptive: the pretrained model at 256 tokens scores 0.930 on period pairs, higher than at 512 (0.875); not
explained, one run. The `unit` edit (identical numbers, different currency/scale) is near ceiling for every arm.

**Threats to validity.** One synthetic statement layout family at test; the year edit on statements moves every
period string on the page, which may be easier than the single date field on invoices; ceiling effect limits the
primary contrast.
