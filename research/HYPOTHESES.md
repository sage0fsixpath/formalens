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

*Status 2026-11-28: partially supported on synthetic data (EXP-0002 to EXP-0004).* Versus (a) and (b) on the held-out
invoice family: +0.018 and +0.014 overall, and +0.115 and +0.130 on reporting-period negatives, where random-negative
fine-tuning gives no gain. Not yet tested: (c) mined negatives, the real-document no-regression check, more seeds,
other document types. The counterfactual arm is at ceiling (1.000), so the benchmark must be made harder.

**H3 (false-negative control).** Filtering "still relevant" variants (edits that do not change the answer) before training
gives higher held-out discrimination than treating every edited page as a negative.

**H4 (secondary, replication).** Hybrid fusion (BM25 + dense text + visual) and region-level evidence improve recall on
counterfactual queries over visual-only retrieval. A null result will be reported.

Hypotheses dropped as primary claims: adaptive granularity, evidence graphs, learned modality routing, budgeted
evidence selection. They remain as modules and baselines.
