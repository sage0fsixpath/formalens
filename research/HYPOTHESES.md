# Hypotheses (revised after literature round 1, 2026-11-28)

Revision reason: region-level retrieval, layout evidence graphs, modality routing and budgeted selection are already
published (see NOVELTY_MATRIX.md). The primary hypothesis now targets the gap found: controlled counterfactual robustness.

**H1 (primary, attribute sensitivity).** Off-the-shelf late-interaction retrievers (ColQwen2) fail to separate the
correct page from a template-identical counterfactual more often when the decisive attribute is small text (numbers, units,
IDs) than when it is large text (titles, entities in headings). The effect grows as the image token budget shrinks.
*Test:* pairwise discrimination accuracy per attribute type × token budget, on FormaLens-HardNegatives test families;
document-group bootstrap CIs.

**H2 (controlled hard negatives).** QLoRA fine-tuning with verified counterfactual negatives improves pairwise discrimination
on **held-out template families** over (a) the pretrained model, (b) fine-tuning with random negatives and (c) naturally mined
negatives, while in-domain nDCG@5 on real documents (ViDoRe V3 enterprise subsets) drops by no more than 1 point (pre-registered δ).

*Status 2026-11-29: not supported as stated (EXP-0002 to EXP-0006, synthetic, 3 training seeds).* The gain is
specific to the edit used for negatives (year ±1: +0.08 to +0.27 over random negatives in every condition). On
untrained edits of the same attribute (day or month ±1) the counterfactual arm is worse than random negatives in all
four stress conditions, and worse than the pretrained model under scan or 256 tokens. Overall stress accuracy is no
better than with random negatives. Untested: (c) mined negatives, the real-document check.

*Control (c), mined negatives, test fixed 2026-12-03 before any EXP-0010 result
(`training/scripts/run_mined_pipeline.py`).* Mined arm: per training query, one of the pretrained model's top-8 pages
of other document groups (same pool as the random arm), seeds 42/43/44, otherwise the EXP-0003 recipe. Primary:
cf − mined on the original held-out-family test, reporting-period pairs and all pairs; "cf beats mined" if the 95%
CI lower bound (document-group bootstrap, seed-averaged pairs) is > 0. Secondary: mined − random, mined − base, the
same per edit on the four stress conditions, and ViDoRe nDCG@5 of the mined adapters.
**Result (EXP-0010, 2026-12-04):** cf beats mined. Reporting period +0.053 (CI +0.033 to +0.075), all pairs
+0.007 (CI +0.004 to +0.009). On stress sets mined ≈ random. ViDoRe: mined − pretrained
nDCG@5 −0.006 (finance_en), −0.001 (hr); inconclusive by the no-harm rule.

*Transfer to a second document type, test fixed 2026-12-03 before any EXP-0011 result
(`training/scripts/run_statement_pipeline.py`).* Income statements (`statements_0.3.0-statement_s2027_n200`, held-out
template family `statement_b`, 500 test queries); adapters trained on invoices only. Primary: cf − random on
fiscal-year ±1 (`period`) pairs, seed-averaged, document-group bootstrap; "transfers" if the 95% CI lower bound is
> 0. Secondary (descriptive): every edit, all pairs, versus the pretrained model; pretrained at 256 tokens.
**Result (EXP-0011, 2026-12-04):** does not transfer as defined: cf − random +0.002 (CI 0.000 to +0.005); both arms
≈ 0.998 vs pretrained 0.875, so the contrast is at ceiling.

*Real-document side condition, test fixed 2026-12-03 before any ViDoRe result (EXP-0009,
`training/scripts/run_vidore_pipeline.py`).* ViDoRe V3 `finance_en` and `hr` (CC-BY-4.0), English queries, full
subset corpus, 512 visual tokens (the training budget). Arms: pretrained; counterfactual adapters (seeds 42/43/44);
random-negative adapters (seeds 42/43/44), seed-averaged per query. Endpoint nDCG@5 with linear gain. "No harm" for an
arm on a subset if the 95% CI lower bound of arm − pretrained is ≥ −0.01 (paired bootstrap over queries, 5,000
resamples). The pretrained model at the default budget is a sanity check only. The H2 text says "ViDoRe V3
enterprise subsets"; finance_en and hr were chosen as the two smallest enterprise subsets that fit the local
compute budget.
**Result (EXP-0009, 2026-12-03):** no harm shown for counterfactual adapters on finance_en (+0.007, CI −0.007 to
+0.021); not met on hr (−0.012, CI −0.024 to −0.001). Random-negative adapters: inconclusive on both (CI lower bounds
−0.014, −0.015). See experiments/EXPERIMENTS.md#exp-0009.

**H2b (replacement).** Counterfactual negatives drawn from *several* edit kinds per attribute (for
dates: year, month, day), optionally mixed with random negatives, improve discrimination on edit kinds **held out
from training** over random negatives alone, without the negative transfer seen in EXP-0005/0006.

*Pre-registration (2026-11-30, committed before any EXP-0007/0008 result).* Design: three folds, each training with
two of the three date edits as counterfactual negatives (other attributes: default edit only), seed 42, otherwise
the EXP-0003 recipe. EXP-0007 uses counterfactual negatives only; EXP-0008 makes half of the negatives random.
Evaluation on the four EXP-0005 stress conditions. Endpoint: accuracy on each fold's **held-out** date edit, pooled
over folds (300 pairs per condition). References: random negatives and year-only counterfactuals, each averaged
over 3 seeds. Analysis code: `training/scripts/summarise_h2b.py`.
- **P1 (no negative transfer):** in every condition, diverse − random ≥ −0.03 (95% CI lower bound).
- **P2 (superiority):** pooled over conditions, diverse − random has a CI lower bound > 0.
- **P3 (diversity helps):** on the day and month folds pooled over conditions, diverse − year-only has a CI lower bound > 0.
H2b counts as supported for an arm if P1 and P2 hold. P3 alone shows that diversity reduces harm without
beating random negatives. Results are reported whatever the outcome. Expected difficulty: random negatives are
already at 0.89–1.00 on day and month edits, so P2 depends mostly on the year fold.

*Status 2026-12-01, counterfactual-only arm (EXP-0007): not supported; P1, P2 and P3 all fail.* Held-out date edit, diverse − random: −0.012 (CI −0.038 to +0.011) at clean 512, −0.13 to −0.22 under scan or 256 tokens; pooled −0.127 (−0.151 to −0.103). Day/month folds versus year-only: +0.002 (−0.029 to +0.034). 
*Status 2026-12-02, mixed arm (EXP-0008): not supported; P1 and P2 fail, P3 holds* (day/month vs year-only +0.063, CI +0.031 to +0.096). Held-out date edit, mixed − random pooled −0.114 (−0.138 to −0.091). **H2b is not supported for either arm.**

**H3 (false-negative control).** Filtering "still relevant" variants (edits that do not change the answer) before training
gives higher held-out discrimination than treating every edited page as a negative.

**H4 (secondary, replication).** Hybrid fusion (BM25 + dense text + visual) and region-level evidence improve recall on
counterfactual queries over visual-only retrieval. A null result will be reported.

Hypotheses dropped as primary claims: adaptive granularity, evidence graphs, learned modality routing, budgeted
evidence selection. They remain as modules and baselines.
